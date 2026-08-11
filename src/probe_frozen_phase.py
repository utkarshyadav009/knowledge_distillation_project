"""Part 1 diagnostic: does real content alignment happen DURING the frozen
phase (steps 0-39, embeddings-only trainable), using the CURRENT unmodified
distill.py training mechanics? No code changes to distill.py for this probe.

Logs centered cosine (same methodology as diagnose_cosine.py: mean over
batch+seq dims, broadcast-subtracted) at every step 0..39, alongside the
uncentered cosine and L_ce already logged by distill.py's own training loop.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from distill import (
    ManualTransformerBody, apply_rope_interleaved, apply_rope_rotate_half,
    load_wikitext_batches, S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM,
    S_ROPE_THETA, S_EPS, T_DIM, T_LAYERS, T_HEADS, T_HEAD_DIM, T_ROPE_THETA,
    T_EPS, WORKDIR, STUDENT_CKPT, TEACHER_CKPT, TOKENIZER, CORPUS, TEXT_CARD,
)
from torch.nn.attention import SDPBackend, sdpa_kernel

device = "cuda:0"
torch.manual_seed(0)
import random
random.seed(0)

FREEZE_STEPS = 40  # matches distill.py's default freeze_body_steps
SEQ_LEN, BATCH_SIZE, LR, LAMBDA_CE, LAMBDA_MSE = 512, 2, 3e-4, 0.5, 0.01


def centered(h):
    mean = h.mean(dim=(0, 1), keepdim=True)
    return h - mean


def cos(a, b):
    return F.cosine_similarity(a, b, dim=-1).mean().item()


print("[SETUP] loading teacher...")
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

print("[SETUP] loading student (fresh init, matches distill.py step-0 state)...")
student = ManualTransformerBody(S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM,
                                 S_ROPE_THETA, S_EPS, apply_rope_rotate_half).to(device)
with safe_open(STUDENT_CKPT, framework="pt") as f:
    s_tensors = {k: f.get_tensor(k) for k in f.keys()}
student.load_from(s_tensors, torch.float32, device)
text_emb = nn.Parameter(s_tensors["text_emb.weight"].to(device).float())
text_linear = nn.Parameter(s_tensors["text_linear.weight"].to(device).float())
adapter = nn.Linear(S_DIM, T_DIM, bias=True).to(device)
with torch.no_grad():
    adapter.weight.copy_(s_tensors["adapter.weight"].to(device).float())
    adapter.bias.copy_(s_tensors["adapter.bias"].to(device).float())

student.set_layers_trainable(False)  # frozen phase: body frozen, embeddings trainable
params = [text_emb, text_linear] + list(adapter.parameters())
opt = torch.optim.AdamW(params, lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)  # matches distill.py default steps

data_iter = load_wikitext_batches(TOKENIZER, CORPUS, SEQ_LEN, BATCH_SIZE, device)

print(f"[PROBE] running frozen phase, steps 0..{FREEZE_STEPS - 1}, logging centered cosine every step")
print(f"{'step':>4} {'cos_sim(unc)':>12} {'cos_sim(cen)':>12} {'L_ce':>8} {'L_total':>8}")

rows = []
for step in range(FREEZE_STEPS):
    batch = next(data_iter)
    input_ids = batch[:, :-1]
    target_ids = batch[:, 1:]

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        x_t = teacher_text_emb[input_ids]
        with torch.no_grad():
            h_teacher = teacher(x_t).float()
        x_s = text_emb[input_ids]
        h_student = student(x_s)
        logits = F.linear(h_student, text_linear)
        h_adapted = adapter(h_student)

    h_teacher = h_teacher.float()
    h_adapted = h_adapted.float()
    cos_sim_unc = F.cosine_similarity(h_adapted, h_teacher, dim=-1).mean()
    cos_sim_cen = cos(centered(h_adapted), centered(h_teacher))
    cos_loss = 1.0 - cos_sim_unc
    scale = (h_teacher.norm(dim=-1, keepdim=True) / (h_adapted.norm(dim=-1, keepdim=True) + 1e-6)).detach()
    mse_loss = F.mse_loss(h_adapted * scale, h_teacher)
    hidden_loss = cos_loss + LAMBDA_MSE * mse_loss
    ce_loss = F.cross_entropy(logits.reshape(-1, TEXT_CARD).float(), target_ids.reshape(-1))
    total_loss = hidden_loss + LAMBDA_CE * ce_loss

    opt.zero_grad(set_to_none=True)
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()

    rows.append((step, cos_sim_unc.item(), cos_sim_cen, ce_loss.item(), total_loss.item()))
    print(f"{step:>4} {cos_sim_unc.item():>12.4f} {cos_sim_cen:>12.4f} {ce_loss.item():>8.4f} {total_loss.item():>8.4f}")

cen_vals = [r[2] for r in rows]
print(f"\n[SUMMARY] centered cosine: step0={cen_vals[0]:.5f}  step{FREEZE_STEPS-1}={cen_vals[-1]:.5f}  "
      f"min={min(cen_vals):.5f}  max={max(cen_vals):.5f}")

import csv
out_csv = f"{WORKDIR}/logs/probe_frozen_phase.csv"
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "cos_sim_uncentered", "cos_sim_centered", "L_ce", "L_total"])
    w.writerows(rows)
print(f"[SAVED] {out_csv}")
