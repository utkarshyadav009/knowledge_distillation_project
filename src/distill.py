"""Stage A distillation trainer (smoke test).

Realigns the student's vocab-transferred text_emb/text_linear to the Helium
body via teacher hidden-state regression, per the project brief's Stage A
spec: "Bind the new 32k embeddings to the Helium body. Teacher signal:
teacher temporal in text-only mode. Freeze the Helium body for the first
N steps, train embeddings only, then unfreeze."

Both student and teacher are implemented as standalone manual forward passes
(no dependency on Moshi's own StreamingTransformer module code), reusing the
exact same reference-forward pattern verify_transplant.py already validated
to 8.607e-05 against real HF Helium. This keeps training on only
already-proven numerics rather than dragging in untested streaming-module
surface area for a smoke test.

Student: GQA (16q/8kv), rotate-half RoPE theta=20000, RMSNorm eps=1e-8.
Teacher: plain MHA (32/32), interleaved RoPE theta=10000, RMSNorm eps=1e-8.
These two RoPE conventions are NOT interchangeable — see PROGRESS.md's GQA
entry for how this was discovered (silent wrong-attention bug, T>1 only).

"Text-only mode" for the teacher = no audio embedding contribution to the
input (skip emb.0..15 entirely); the teacher's input is purely text_emb[ids].
"""
import os
import io
import csv
import json
import math
import time
import random
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
import sentencepiece as spm
from torch.nn.attention import SDPBackend, sdpa_kernel

WORKDIR = os.path.expanduser("~/work/BMO-Project/knowledge_distillation_project")
STUDENT_CKPT = f"{WORKDIR}/checkpoints/student_init.safetensors"
TEACHER_CKPT = f"{WORKDIR}/models/moshika-rag-pytorch-bf16/model.safetensors"
TOKENIZER = f"{WORKDIR}/models/moshika-rag-tokenizer/tokenizer_spm_32k_3.model"
CORPUS = f"{WORKDIR}/models/wikitext-smoke/wikitext2_train.txt"
LOG_CSV = f"{WORKDIR}/logs/distill_stage_a_smoke.csv"
CKPT_OUT_DIR = f"{WORKDIR}/checkpoints/stage_a_smoke"

# ---- architecture constants (from configs/student_2b.yaml and the teacher's
# own measured shapes this session — not re-derived, just used) ----
S_DIM, S_LAYERS, S_HEADS, S_KV_HEADS, S_HEAD_DIM = 2048, 28, 16, 8, 128
S_ROPE_THETA, S_EPS = 20000.0, 1e-8
T_DIM, T_LAYERS, T_HEADS, T_HEAD_DIM = 4096, 32, 32, 128
T_ROPE_THETA, T_EPS = 10000.0, 1e-8
TEXT_CARD = 32000  # + 1 pad row in text_emb, matches text_card+1


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_rotate_half(q, k, position_ids, theta, head_dim):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=q.device) / head_dim))
    freqs = torch.einsum("i,j->ij", position_ids.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def apply_rope_interleaved(q, k, position_ids, theta, head_dim):
    # Moshi's native convention: rotate dimension pairs (2i, 2i+1), not (i, i+D/2).
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=q.device) / head_dim))
    freqs = torch.einsum("i,j->ij", position_ids.float(), inv_freq)  # [T, D/2]
    cos, sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    def rot(x):
        x = x.view(*x.shape[:-1], -1, 2)
        x1, x2 = x[..., 0], x[..., 1]
        xr1 = x1 * cos - x2 * sin
        xr2 = x1 * sin + x2 * cos
        return torch.stack((xr1, xr2), dim=-1).flatten(-2)

    return rot(q), rot(k)


def rms_norm(x, alpha_flat, eps):
    var = eps + x.pow(2).mean(-1, keepdim=True)
    return x * alpha_flat * torch.rsqrt(var)


class ManualTransformerBody(nn.Module):
    """Shared implementation for both student (GQA) and teacher (MHA-as-GQA
    with kv_heads==heads, repeat factor 1). All weights are nn.Parameter so
    gradients flow; caller controls requires_grad per param for freezing."""

    def __init__(self, dim, layers, heads, kv_heads, head_dim, rope_theta, eps, rope_fn):
        super().__init__()
        self.dim, self.layers, self.heads, self.kv_heads, self.head_dim = dim, layers, heads, kv_heads, head_dim
        self.rope_theta, self.eps, self.rope_fn = rope_theta, eps, rope_fn
        self.p = nn.ParameterDict()

    def load_from(self, tensors, dtype, device):
        for i in range(self.layers):
            pre = f"transformer.layers.{i}."
            for name in ["norm1.alpha", "norm2.alpha", "self_attn.out_proj.weight",
                         "gating.linear_in.weight", "gating.linear_out.weight"]:
                key = pre + name
                if key in tensors:
                    self.p[key.replace(".", "__")] = nn.Parameter(tensors[key].to(device).to(dtype).float())
            # attention in-proj: either fused (teacher) or split q/k/v (student)
            if (pre + "self_attn.in_proj_weight") in tensors:
                self.p[(pre + "self_attn.in_proj_weight").replace(".", "__")] = \
                    nn.Parameter(tensors[pre + "self_attn.in_proj_weight"].to(device).to(dtype).float())
            else:
                for name in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]:
                    key = pre + name
                    self.p[key.replace(".", "__")] = nn.Parameter(tensors[key].to(device).to(dtype).float())
        self.p["out_norm__alpha"] = nn.Parameter(tensors["out_norm.alpha"].to(device).to(dtype).float())

    def g(self, key):
        return self.p[key.replace(".", "__")]

    def set_layers_trainable(self, flag):
        for k, v in self.p.items():
            if k != "out_norm__alpha":
                v.requires_grad_(flag)

    def forward(self, x):
        B, T, _ = x.shape
        position_ids = torch.arange(T, device=x.device)
        for i in range(self.layers):
            pre = f"transformer.layers.{i}."
            norm1 = self.g(pre + "norm1.alpha").reshape(-1)
            norm2 = self.g(pre + "norm2.alpha").reshape(-1)
            wo = self.g(pre + "self_attn.out_proj.weight")
            w_gate_up = self.g(pre + "gating.linear_in.weight")
            w_down = self.g(pre + "gating.linear_out.weight")

            residual = x
            h = rms_norm(x, norm1, self.eps)
            if (pre + "self_attn.in_proj_weight").replace(".", "__") in self.p:
                w_in = self.g(pre + "self_attn.in_proj_weight")
                qkv = F.linear(h, w_in)
                qd, kvd = self.heads * self.head_dim, self.kv_heads * self.head_dim
                q, k, v = qkv[..., :qd], qkv[..., qd:qd + kvd], qkv[..., qd + kvd:]
            else:
                wq = self.g(pre + "self_attn.q_proj.weight")
                wk = self.g(pre + "self_attn.k_proj.weight")
                wv = self.g(pre + "self_attn.v_proj.weight")
                q, k, v = F.linear(h, wq), F.linear(h, wk), F.linear(h, wv)
            q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
            q, k = self.rope_fn(q, k, position_ids, self.rope_theta, self.head_dim)
            rep = self.heads // self.kv_heads
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).reshape(B, T, self.dim)
            x = residual + F.linear(attn_out, wo)

            residual = x
            h = rms_norm(x, norm2, self.eps)
            gate_up = F.linear(h, w_gate_up)
            hid = gate_up.shape[-1] // 2
            gate, up = gate_up[..., :hid], gate_up[..., hid:]
            x = residual + F.linear(F.silu(gate) * up, w_down)

        return rms_norm(x, self.g("out_norm.alpha").reshape(-1), self.eps)


def load_wikitext_batches(tok_path, corpus_path, seq_len, batch_size, device, limit_chars=None):
    sp = spm.SentencePieceProcessor()
    sp.load(tok_path)
    with open(corpus_path) as f:
        text = f.read()
    if limit_chars:
        text = text[:limit_chars]
    ids = sp.encode(text, out_type=int)
    print(f"[DATA] tokenized corpus: {len(ids)} tokens")
    n_chunks = len(ids) // seq_len
    chunks = torch.tensor(ids[: n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)
    perm = torch.randperm(n_chunks)
    chunks = chunks[perm]
    i = 0
    while True:
        if i + batch_size > n_chunks:
            i = 0
        batch = chunks[i:i + batch_size].to(device)
        i += batch_size
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--freeze_body_steps", type=int, default=40,
                     help="SMOKE-TEST override of the real Stage A spec value (1000). "
                          "Kept small so this short run can show both phases.")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4, help="Constant LR for the embeddings param group.")
    ap.add_argument("--body_lr", type=float, default=3e-5,
                     help="Target LR for the body param group, reached via linear warmup after unfreeze "
                          "(not applied instantly — see --body_lr_warmup_steps). Fixes the observed "
                          "grad-norm spike (14.9->262 in one step) from hitting freshly-unfrozen, "
                          "previously-untouched pretrained weights with a large LR immediately.")
    ap.add_argument("--body_lr_warmup_steps", type=int, default=200,
                     help="Steps after unfreeze over which body_lr ramps linearly from 0 to --body_lr. "
                          "SMOKE-TEST scaling of 'a few hundred steps' for a 300-500 step total run.")
    ap.add_argument("--lambda_h_warmup_steps", type=int, default=150,
                     help="Steps after unfreeze over which lambda_h (the hidden-loss weight) ramps "
                          "linearly from 0 to 1.0, instead of full weight immediately at unfreeze. "
                          "lambda_h stays 1.0 during the frozen phase itself (unchanged, validated by "
                          "the Part-1 frozen-phase probe) — the warmup targets specifically the "
                          "unfreeze transition, not the whole run.")
    ap.add_argument("--lambda_ce", type=float, default=0.5)
    ap.add_argument("--lambda_mse", type=float, default=0.01)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    os.makedirs(f"{WORKDIR}/logs", exist_ok=True)
    os.makedirs(CKPT_OUT_DIR, exist_ok=True)
    device = args.device
    torch.manual_seed(0)
    random.seed(0)

    print(f"[SETUP] device={device}, torch cuda mem free/total: "
          f"{torch.cuda.mem_get_info(device)[0]/1e9:.1f}/{torch.cuda.mem_get_info(device)[1]/1e9:.1f} GB")

    # ---- teacher (frozen, bf16, text-only forward: no audio embed added) ----
    print("[SETUP] loading teacher...")
    teacher = ManualTransformerBody(T_DIM, T_LAYERS, T_HEADS, T_HEADS, T_HEAD_DIM,
                                     T_ROPE_THETA, T_EPS, apply_rope_interleaved).to(device)
    with safe_open(TEACHER_CKPT, framework="pt") as f:
        tensors = {}
        keys = f.keys()
        needed_prefixes = ("transformer.layers.", "out_norm.alpha", "text_emb.weight")
        for k in keys:
            if k.startswith(needed_prefixes) or k == "out_norm.alpha":
                tensors[k] = f.get_tensor(k)
        teacher.load_from(tensors, torch.bfloat16, device)
        teacher_text_emb = tensors["text_emb.weight"].to(device).float()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[SETUP] teacher loaded, {sum(p.numel() for p in teacher.parameters())/1e6:.1f}M body params (frozen)")

    # ---- student (trainable) ----
    print("[SETUP] loading student...")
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
    print(f"[SETUP] student loaded, {sum(p.numel() for p in student.parameters())/1e6:.1f}M body params + "
          f"text_emb {text_emb.numel()/1e6:.1f}M + text_linear {text_linear.numel()/1e6:.1f}M + "
          f"adapter {sum(p.numel() for p in adapter.parameters())/1e6:.2f}M")

    def centered(h):
        mean = h.mean(dim=(0, 1), keepdim=True)
        return h - mean

    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean()

    embed_params = [text_emb, text_linear] + list(adapter.parameters())
    body_frozen = True
    student.set_layers_trainable(False)
    # Two permanent param groups from the start (body group's LR is 0 while
    # frozen, so it's a no-op numerically, but keeps the optimizer instance
    # and its param_groups structure stable across the freeze/unfreeze
    # boundary -- no optimizer rebuild, no state reset for embeddings).
    # Matches the original trainable_params()'s semantics exactly: out_norm__alpha
    # is requires_grad=True by default (set_layers_trainable() never touches it)
    # and WAS included in the optimized set once unfrozen in the original code
    # (it fell into the `[p for p in student.p.values() if p.requires_grad]`
    # branch, which only ran when body_frozen=False) -- so it belongs in
    # body_params here too, not excluded. The lr=0.0-while-frozen mechanism
    # below reproduces the original's "not in the optimizer during the frozen
    # phase" behavior without needing a separate excluded param list.
    body_params = list(student.p.values())
    opt = torch.optim.AdamW([
        {"params": embed_params, "lr": args.lr, "name": "embed"},
        {"params": body_params, "lr": 0.0, "name": "body"},
    ])

    data_iter = load_wikitext_batches(TOKENIZER, CORPUS, args.seq_len, args.batch_size, device)

    csv_f = open(LOG_CSV, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["step", "L_hidden_cos", "L_hidden_mse", "L_hidden_total", "L_ce",
                      "L_total", "cos_sim_uncentered", "cos_sim_centered", "lambda_h",
                      "lr_embed", "lr_body", "body_frozen", "tok_per_s", "step_s"])

    print(f"[TRAIN] starting: steps={args.steps}, freeze_body_steps={args.freeze_body_steps} "
          f"(SMOKE-TEST override of production 1000), seq_len={args.seq_len}, batch={args.batch_size}, "
          f"lr_embed={args.lr} (constant), body_lr_target={args.body_lr} "
          f"(linear warmup over {args.body_lr_warmup_steps} steps post-unfreeze), "
          f"lambda_h_warmup_steps={args.lambda_h_warmup_steps} (post-unfreeze)")

    t_start = time.time()
    unfreeze_step = None
    for step in range(args.steps):
        t0 = time.time()
        if body_frozen and step >= args.freeze_body_steps:
            body_frozen = False
            unfreeze_step = step
            student.set_layers_trainable(True)
            print(f"[TRAIN] step {step}: UNFREEZING student body — same optimizer instance, "
                  f"embed group's Adam state untouched, body group ramps lr 0 -> {args.body_lr} "
                  f"over {args.body_lr_warmup_steps} steps (no state reset for either group)")

        # per-group LR: embed constant, body linear warmup from unfreeze_step
        if body_frozen:
            body_lr = 0.0
        else:
            frac = min(1.0, (step - unfreeze_step) / max(1, args.body_lr_warmup_steps))
            body_lr = args.body_lr * frac
        opt.param_groups[0]["lr"] = args.lr
        opt.param_groups[1]["lr"] = body_lr

        # lambda_h warmup: 1.0 during frozen phase (validated by Part-1 probe,
        # unchanged), ramps 0->1.0 over the post-unfreeze window specifically
        # (that's the transition the grad-norm spike was observed at).
        if body_frozen:
            lambda_h = 1.0
        else:
            lambda_h = min(1.0, (step - unfreeze_step) / max(1, args.lambda_h_warmup_steps))

        batch = next(data_iter)  # [B, seq_len]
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
        cos_sim_unc = cos(h_adapted, h_teacher)
        cos_sim_cen = cos(centered(h_adapted), centered(h_teacher))
        cos_loss = 1.0 - cos_sim_unc
        scale = (h_teacher.norm(dim=-1, keepdim=True) / (h_adapted.norm(dim=-1, keepdim=True) + 1e-6)).detach()
        mse_loss = F.mse_loss(h_adapted * scale, h_teacher)
        hidden_loss = cos_loss + args.lambda_mse * mse_loss

        ce_loss = F.cross_entropy(logits.reshape(-1, TEXT_CARD).float(), target_ids.reshape(-1))

        total_loss = lambda_h * hidden_loss + args.lambda_ce * ce_loss

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(embed_params + body_params, 1.0)
        opt.step()

        step_s = time.time() - t0
        tok_per_s = args.batch_size * args.seq_len / step_s

        if step % 5 == 0 or step == args.steps - 1:
            print(f"[TRAIN] step={step:4d} frozen={body_frozen!s:5} "
                  f"L_hidden_cos={cos_loss.item():.4f} cos_unc={cos_sim_unc.item():.4f} "
                  f"cos_cen={cos_sim_cen.item():.5f} "
                  f"L_hidden_mse={mse_loss.item():.4f} L_ce={ce_loss.item():.4f} "
                  f"L_total={total_loss.item():.4f} lambda_h={lambda_h:.3f} "
                  f"lr_embed={args.lr:.1e} lr_body={body_lr:.2e} "
                  f"tok/s={tok_per_s:.0f} step_s={step_s:.3f}")
        writer.writerow([step, cos_loss.item(), mse_loss.item(), hidden_loss.item(), ce_loss.item(),
                          total_loss.item(), cos_sim_unc.item(), cos_sim_cen.item(), f"{lambda_h:.4f}",
                          args.lr, f"{body_lr:.3e}", body_frozen, f"{tok_per_s:.1f}", f"{step_s:.4f}"])
        csv_f.flush()

        if step % 100 == 0 and step > 0:
            torch.save({
                "step": step, "text_emb": text_emb.detach().cpu(),
                "text_linear": text_linear.detach().cpu(),
                "adapter": adapter.state_dict(),
                "student_body": {k: v.detach().cpu() for k, v in student.p.items()},
            }, f"{CKPT_OUT_DIR}/step_{step}.pt")

    total_time = time.time() - t_start
    print(f"\n[DONE] {args.steps} steps in {total_time:.1f}s, "
          f"{args.steps/total_time:.3f} steps/s, "
          f"{args.steps*args.batch_size*args.seq_len/total_time:.0f} tok/s avg")
    csv_f.close()


if __name__ == "__main__":
    main()
