"""Diagnostic: is the Stage A smoke-test cosine measuring real alignment or a
shared bias/DC direction? Gate before any further Stage A/B work.

Recomputes L_hidden_final cosine centered vs uncentered for the trained
student (step 100, step 200 checkpoints), plus two baselines (random-init
student, teacher-vs-shuffled-teacher), plus student/teacher hidden L2 norm
ratio. Reuses distill.py's exact ManualTransformerBody/RoPE/data pipeline.
"""
import os
import sys
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from distill import (
    ManualTransformerBody, apply_rope_interleaved, apply_rope_rotate_half,
    load_wikitext_batches, S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM,
    S_ROPE_THETA, S_EPS, T_DIM, T_LAYERS, T_HEADS, T_HEAD_DIM, T_ROPE_THETA,
    T_EPS, WORKDIR, STUDENT_CKPT, TEACHER_CKPT, TOKENIZER, CORPUS,
)

device = "cuda:0"
torch.manual_seed(1234)


def centered(h):
    # per-batch, per-channel mean over (batch, seq) dims, broadcast-subtracted
    mean = h.mean(dim=(0, 1), keepdim=True)
    return h - mean


def cos(a, b):
    return F.cosine_similarity(a, b, dim=-1).mean().item()


def l2norm_ratio(a, b):
    return (a.norm(dim=-1).mean() / b.norm(dim=-1).mean()).item()


print("[SETUP] loading teacher (frozen, bf16, text-only)...")
teacher = ManualTransformerBody(T_DIM, T_LAYERS, T_HEADS, T_HEADS, T_HEAD_DIM,
                                 T_ROPE_THETA, T_EPS, apply_rope_interleaved).to(device)
with safe_open(TEACHER_CKPT, framework="pt") as f:
    tensors = {}
    needed_prefixes = ("transformer.layers.", "out_norm.alpha", "text_emb.weight")
    for k in f.keys():
        if k.startswith(needed_prefixes) or k == "out_norm.alpha":
            tensors[k] = f.get_tensor(k)
    teacher.load_from(tensors, torch.bfloat16, device)
    teacher_text_emb = tensors["text_emb.weight"].to(device).float()
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)

with safe_open(STUDENT_CKPT, framework="pt") as f:
    s_tensors = {k: f.get_tensor(k) for k in f.keys()}


def build_trained_student(ckpt_path):
    """Real student architecture, weights loaded from a Stage-A-smoke checkpoint."""
    student = ManualTransformerBody(S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM,
                                     S_ROPE_THETA, S_EPS, apply_rope_rotate_half).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    student.load_from(s_tensors, torch.float32, device)  # establishes param keys/shapes
    with torch.no_grad():
        for k, v in ckpt["student_body"].items():
            student.p[k].copy_(v.to(device).float())
    text_emb = ckpt["text_emb"].to(device).float()
    adapter = nn.Linear(S_DIM, T_DIM, bias=True).to(device)
    adapter.load_state_dict(ckpt["adapter"])
    adapter = adapter.to(device)
    student.eval()
    return student, text_emb, adapter


def build_random_student():
    """Same architecture, genuinely random weights — body, text_emb, adapter."""
    student = ManualTransformerBody(S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM,
                                     S_ROPE_THETA, S_EPS, apply_rope_rotate_half).to(device)
    student.load_from(s_tensors, torch.float32, device)  # get shapes/keys right
    with torch.no_grad():
        for k, v in student.p.items():
            nn.init.normal_(v, mean=0.0, std=0.02)
    text_emb = torch.empty(TEXT_CARD_PLUS1, S_DIM, device=device)
    nn.init.normal_(text_emb, mean=0.0, std=0.02)
    adapter = nn.Linear(S_DIM, T_DIM, bias=True).to(device)
    nn.init.xavier_uniform_(adapter.weight)
    nn.init.zeros_(adapter.bias)
    student.eval()
    return student, text_emb, adapter


TEXT_CARD_PLUS1 = s_tensors["text_emb.weight"].shape[0]

print("[SETUP] loading data (2 distinct batches for shuffled-teacher baseline)...")
gen = load_wikitext_batches(TOKENIZER, CORPUS, seq_len=512, batch_size=2, device=device)
batch_A = next(gen)
batch_B = next(gen)
input_A = batch_A[:, :-1]
input_B = batch_B[:, :-1]

results = {}

with torch.no_grad():
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        h_teacher_A = teacher(teacher_text_emb[input_A]).float()
        h_teacher_B = teacher(teacher_text_emb[input_B]).float()

    # baseline: teacher vs teacher on shuffled/mismatched batches
    results["teacher_vs_shuffled_teacher"] = {
        "uncentered": cos(h_teacher_A, h_teacher_B),
        "centered": cos(centered(h_teacher_A), centered(h_teacher_B)),
        "l2_ratio": l2norm_ratio(h_teacher_A, h_teacher_B),
    }

    # baseline: random-init student vs teacher (on batch A)
    r_student, r_text_emb, r_adapter = build_random_student()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        h_r = r_student(r_text_emb[input_A]).float()
    h_r_adapted = r_adapter(h_r).float()
    results["random_init_student"] = {
        "uncentered": cos(h_r_adapted, h_teacher_A),
        "centered": cos(centered(h_r_adapted), centered(h_teacher_A)),
        "l2_ratio": l2norm_ratio(h_r_adapted, h_teacher_A),
    }
    del r_student, r_text_emb, r_adapter, h_r, h_r_adapted
    torch.cuda.empty_cache()

    # trained student at step 100 and step 200
    for step in (100, 200):
        ckpt_path = f"{WORKDIR}/checkpoints/stage_a_smoke/step_{step}.pt"
        student, text_emb, adapter = build_trained_student(ckpt_path)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_s = student(text_emb[input_A]).float()
        h_s_adapted = adapter(h_s).float()
        results[f"trained_student_step{step}"] = {
            "uncentered": cos(h_s_adapted, h_teacher_A),
            "centered": cos(centered(h_s_adapted), centered(h_teacher_A)),
            "l2_ratio": l2norm_ratio(h_s_adapted, h_teacher_A),
        }
        del student, text_emb, adapter, h_s, h_s_adapted
        torch.cuda.empty_cache()

print("\n=== DIAGNOSTIC RESULTS (input batch A, seq_len=512, batch_size=2) ===")
print(f"{'case':<32} {'uncentered':>11} {'centered':>10} {'l2_ratio':>9}")
for name, r in results.items():
    print(f"{name:<32} {r['uncentered']:>11.4f} {r['centered']:>10.4f} {r['l2_ratio']:>9.4f}")
