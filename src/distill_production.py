"""Stage A distillation trainer -- PRODUCTION PATH.

Same validated loss/optimizer logic as distill.py (smoke test), but student
and teacher are the REAL vendor/moshi_gqa LMModel/StreamingTransformer
classes instead of manual forward-pass reimplementations. Proves the
production model path works, not just the loss/optimizer mechanics.

GPU 0 only (CUDA_VISIBLE_DEVICES pinned by caller). No DDP (GPU 1 busy).
"""
import os
import sys
import csv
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
sys.path.insert(0, f"{WORKDIR}/vendor/moshi_gqa")
from moshi.models.lm import LMModel  # noqa: E402

STUDENT_CKPT = f"{WORKDIR}/checkpoints/student_init.safetensors"
TEACHER_CKPT = f"{WORKDIR}/models/moshika-rag-pytorch-bf16/model.safetensors"
TOKENIZER = f"{WORKDIR}/models/moshika-rag-tokenizer/tokenizer_spm_32k_3.model"
CORPUS = f"{WORKDIR}/models/wikitext-smoke/wikitext2_train.txt"
LOG_CSV = f"{WORKDIR}/logs/distill_stage_a_production.csv"
CKPT_OUT_DIR = f"{WORKDIR}/checkpoints/stage_a_production"

TEXT_CARD = 32000


def build_student(device):
    cfg = dict(
        delays=[0] + [1] * 16,
        n_q=16, dep_q=8, card=2048, text_card=TEXT_CARD, dim=2048,
        num_layers=28,
        num_heads=16, hidden_scale=6,  # 6*2048 = 12288 = student's real MLP hidden, NOT temporal_dim_feedforward
        norm="rms_norm_f32", gating="silu", existing_text_padding_id=3, context=3000,
        causal=True,  # NOT in student_2b.yaml -- Moshi is autoregressive, must be explicit
        num_kv_heads=8, rope_convention="rotate_half",
        positional_embedding="rope", max_period=20000.0,
        depformer_dim=1024, depformer_num_heads=16, depformer_num_layers=6,
        depformer_multi_linear=True, depformer_weights_per_step=True,
        depformer_pos_emb="none",
    )
    model = LMModel(**cfg, device=device, dtype=torch.float32)
    # text_linear device/dtype bug (was: silently landed on CPU regardless of
    # device= passed to LMModel.__init__) is now fixed directly in
    # vendor/moshi_gqa/moshi/models/lm.py -- see PROGRESS.md. The redundant
    # .to(device) workaround that used to live here has been removed.
    with safe_open(STUDENT_CKPT, framework="pt") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}
    sd = {}
    n_layers = cfg_layers = 28
    for i in range(n_layers):
        pre = f"transformer.layers.{i}."
        sd[pre + "norm1.alpha"] = raw[pre + "norm1.alpha"]
        sd[pre + "norm2.alpha"] = raw[pre + "norm2.alpha"]
        sd[pre + "self_attn.in_proj_weight"] = torch.cat([
            raw[pre + "self_attn.q_proj.weight"],
            raw[pre + "self_attn.k_proj.weight"],
            raw[pre + "self_attn.v_proj.weight"],
        ], dim=0)
        sd[pre + "self_attn.out_proj.weight"] = raw[pre + "self_attn.out_proj.weight"]
        sd[pre + "gating.linear_in.weight"] = raw[pre + "gating.linear_in.weight"]
        sd[pre + "gating.linear_out.weight"] = raw[pre + "gating.linear_out.weight"]
    sd["out_norm.alpha"] = raw["out_norm.alpha"]
    sd["text_emb.weight"] = raw["text_emb.weight"]
    sd["text_linear.weight"] = raw["text_linear.weight"]
    for i in range(16):
        sd[f"emb.{i}.weight"] = raw[f"emb.{i}.weight"]
    adapter = nn.Linear(2048, 4096, bias=True).to(device)
    with torch.no_grad():
        adapter.weight.copy_(raw["adapter.weight"])
        adapter.bias.copy_(raw["adapter.bias"])

    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in missing if not (m.startswith("depformer") or m.startswith("linears"))]
    print(f"[STUDENT LOAD] missing (non-depformer)={real_missing}")
    print(f"[STUDENT LOAD] unexpected={unexpected}")
    assert not real_missing, f"real missing keys outside depformer: {real_missing}"
    assert not unexpected, f"unexpected keys: {unexpected}"
    return model, adapter


def build_teacher(device):
    cfg = dict(
        delays=[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1],  # verbatim from moshika-rag config.json (17 entries)
        n_q=16, dep_q=8, card=2048, text_card=TEXT_CARD, dim=4096,
        num_layers=32,
        num_heads=32, hidden_scale=None, temporal_dim_feedforward=None,
        norm="rms_norm_f32", gating="silu", existing_text_padding_id=3, context=3000,
        causal=True, positional_embedding="rope", max_period=10000.0,
        depformer_dim=1024, depformer_num_heads=16, depformer_num_layers=6,
        depformer_multi_linear=True, depformer_weights_per_step=True,
        depformer_pos_emb="none",
    )
    # hidden_scale must be int: 11264 = teacher's real FFN hidden.
    # (21*4096)//8 = 10752 != 11264, so hidden_scale=4 (4*4096==4*dim branch)
    # does NOT reproduce it either -- teacher's FFN dim must come from the
    # (2*dim_feedforward)//3 branch. Solve: want hidden=11264, dim_feedforward
    # != 4*dim, hidden=(2*x)//3 -> x = 11264*3/2 = 16896. Confirm 16896 != 16384(4*4096). OK.
    cfg["hidden_scale"] = 16896 / 4096  # = 4.125, matches moshika-rag config.json's own "hidden_scale": 4.125 exactly
    del cfg["temporal_dim_feedforward"]
    model = LMModel(**cfg, device=device, dtype=torch.bfloat16)
    # (text_linear device/dtype bug fixed in vendor/moshi_gqa -- no .to() workaround needed here anymore)
    needed_prefixes = ("transformer.layers.", "text_emb.weight", "out_norm.alpha")
    with safe_open(TEACHER_CKPT, framework="pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys() if k.startswith(needed_prefixes)}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in missing if m in sd or (not m.startswith("depformer") and not m.startswith("linears")
                    and not m.startswith("emb.") and m not in ("text_linear.weight",))]
    print(f"[TEACHER LOAD] loaded {len(sd)} tensors, non-target missing count={len(real_missing)}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_wikitext_batches(tok_path, corpus_path, seq_len, batch_size, device):
    sp = spm.SentencePieceProcessor()
    sp.load(tok_path)
    with open(corpus_path) as f:
        text = f.read()
    ids = sp.encode(text, out_type=int)
    n_chunks = len(ids) // seq_len
    chunks = torch.tensor(ids[: n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)
    perm = torch.randperm(n_chunks)
    chunks = chunks[perm]
    i = 0
    epoch = 0
    print(f"[DATA] corpus has {n_chunks} chunks of {seq_len} tokens at batch_size={batch_size} "
          f"-> {n_chunks // batch_size} steps/epoch before repeat")
    while True:
        if i + batch_size > n_chunks:
            i = 0
            epoch += 1
            perm = torch.randperm(n_chunks)  # reshuffle each epoch, don't replay identical batch order
            chunks = chunks[perm]
            print(f"[DATA] corpus exhausted, starting epoch {epoch} (reshuffled)")
        batch = chunks[i:i + batch_size].to(device)
        i += batch_size
        yield batch, epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--freeze_body_steps", type=int, default=40)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--body_lr", type=float, default=3e-5)
    ap.add_argument("--body_lr_warmup_steps", type=int, default=200)
    ap.add_argument("--lambda_h_warmup_steps", type=int, default=150)
    ap.add_argument("--lambda_ce", type=float, default=0.5)
    ap.add_argument("--lambda_mse", type=float, default=0.01)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--log_csv", type=str, default=LOG_CSV)
    args = ap.parse_args()

    os.makedirs(f"{WORKDIR}/logs", exist_ok=True)
    os.makedirs(CKPT_OUT_DIR, exist_ok=True)
    device = args.device
    torch.manual_seed(0)
    random.seed(0)

    print(f"[SETUP] device={device}, free/total GB: {torch.cuda.mem_get_info(device)[0]/1e9:.1f}/"
          f"{torch.cuda.mem_get_info(device)[1]/1e9:.1f}")

    print("[SETUP] building teacher (real LMModel, bf16)...")
    teacher = build_teacher(device)
    print(f"[SETUP] teacher built, {sum(p.numel() for p in teacher.parameters())/1e9:.2f}B total params")

    print("[SETUP] building student (real GQA LMModel, fp32)...")
    student, adapter = build_student(device)
    student.text_emb.requires_grad_(True)
    student.text_linear.requires_grad_(True)
    student.transformer.requires_grad_(False)
    student.out_norm.requires_grad_(False)
    for p in student.emb.parameters():
        p.requires_grad_(False)  # audio embeddings: not touched by Stage A (text-only)
    # LMModel constructs depformer submodules by default even though
    # student_init.safetensors deliberately excludes depformer weights and
    # this Stage A forward pass never touches them. Harmless under plain
    # single-GPU autograd (unused leaf params just never get .grad), but a
    # hard DDP error elsewhere (DDP requires every requires_grad=True param
    # to receive a gradient each step) -- freezing explicitly is the
    # objectively correct behavior regardless of DDP. See PROGRESS.md,
    # 2-GPU DDP validation entry.
    n_frozen_extra = 0
    for name, p in student.named_parameters():
        if name.startswith("depformer") or name.startswith("linears"):
            if p.requires_grad:
                p.requires_grad_(False)
                n_frozen_extra += 1
    print(f"[SETUP] explicitly froze {n_frozen_extra} depformer*/linears* params (unused this stage)")
    print(f"[SETUP] student built, {sum(p.numel() for p in student.parameters())/1e6:.1f}M total params")

    def centered(h):
        return h - h.mean(dim=(0, 1), keepdim=True)

    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean()

    embed_params = list(student.text_emb.parameters()) + list(student.text_linear.parameters()) + list(adapter.parameters())
    body_params = list(student.transformer.parameters()) + list(student.out_norm.parameters())
    body_frozen = True
    for p in body_params:
        p.requires_grad_(False)

    opt = torch.optim.AdamW([
        {"params": embed_params, "lr": args.lr, "name": "embed"},
        {"params": body_params, "lr": 0.0, "name": "body"},
    ])

    data_iter = load_wikitext_batches(TOKENIZER, CORPUS, args.seq_len, args.batch_size, device)

    csv_f = open(args.log_csv, "w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow(["step", "epoch", "L_hidden_cos", "L_hidden_mse", "L_ce", "L_total",
                      "cos_sim_uncentered", "cos_sim_centered", "lambda_h",
                      "lr_embed", "lr_body", "body_frozen", "tok_per_s", "step_s"])

    print(f"[TRAIN] starting: steps={args.steps} freeze_body_steps={args.freeze_body_steps} "
          f"seq_len={args.seq_len} batch={args.batch_size}")

    t_start = time.time()
    unfreeze_step = None
    for step in range(args.steps):
        torch.cuda.synchronize(device)  # clean timing boundary: don't count leftover async work from prior step
        t0 = time.time()
        if body_frozen and step >= args.freeze_body_steps:
            body_frozen = False
            unfreeze_step = step
            for p in body_params:
                p.requires_grad_(True)
            print(f"[TRAIN] step {step}: UNFREEZING student body")

        if body_frozen:
            body_lr = 0.0
        else:
            frac = min(1.0, (step - unfreeze_step) / max(1, args.body_lr_warmup_steps))
            body_lr = args.body_lr * frac
        opt.param_groups[0]["lr"] = args.lr
        opt.param_groups[1]["lr"] = body_lr

        lambda_h = 1.0 if body_frozen else min(1.0, (step - unfreeze_step) / max(1, args.lambda_h_warmup_steps))

        batch, epoch = next(data_iter)
        input_ids = batch[:, :-1]
        target_ids = batch[:, 1:]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            with torch.no_grad():
                x_t = teacher.text_emb(input_ids)
                h_teacher = teacher.transformer(x_t)
                h_teacher = teacher.out_norm(h_teacher).float()

            x_s = student.text_emb(input_ids)
            h_student = torch.utils.checkpoint.checkpoint_sequential(
                list(student.transformer.layers), 4, x_s, use_reentrant=False,
            ) if not body_frozen else student.transformer(x_s)
            h_student = student.out_norm(h_student)
            logits = student.text_linear(h_student)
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
        # sdpa_kernel must also wrap backward(): activation checkpointing
        # recomputes the forward pass (including the SDPA call) during the
        # backward pass, which happens outside the original forward-only
        # `with` block above -- without this, the recompute hits the same
        # "no valid execution plans" cuDNN error the forward-only wrap fixed.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            total_loss.backward()
        torch.nn.utils.clip_grad_norm_(embed_params + body_params, 1.0)
        opt.step()

        torch.cuda.synchronize(device)  # sync-timed: honest step_s, not CPU-races-ahead wall clock
        step_s = time.time() - t0
        tok_per_s = args.batch_size * args.seq_len / step_s

        if step % 5 == 0 or step == args.steps - 1:
            print(f"[TRAIN] step={step:4d} frozen={body_frozen!s:5} cos_unc={cos_sim_unc.item():.4f} "
                  f"cos_cen={cos_sim_cen.item():.5f} L_ce={ce_loss.item():.4f} "
                  f"L_total={total_loss.item():.4f} lambda_h={lambda_h:.3f} "
                  f"lr_body={body_lr:.2e} tok/s={tok_per_s:.0f} step_s={step_s:.3f}")
        writer.writerow([step, epoch, cos_loss.item(), mse_loss.item(), ce_loss.item(), total_loss.item(),
                          cos_sim_unc.item(), cos_sim_cen.item(), f"{lambda_h:.4f}",
                          args.lr, f"{body_lr:.3e}", body_frozen, f"{tok_per_s:.1f}", f"{step_s:.4f}"])
        csv_f.flush()

    total_time = time.time() - t_start
    print(f"\n[DONE] {args.steps} steps in {total_time:.1f}s, {args.steps/total_time:.3f} steps/s, "
          f"{args.steps*args.batch_size*args.seq_len/total_time:.0f} tok/s avg")
    csv_f.close()


if __name__ == "__main__":
    main()
