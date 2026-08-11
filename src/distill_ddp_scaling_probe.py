"""One-off DDP scaling probe -- NOT part of the trainer, throughput measurement only.

Measures steady-state unfrozen-phase (activation-checkpointing-active) tok/s
under 2-GPU DDP at identical per-GPU batch_size/seq_len to the single-GPU
baseline in distill_production.py, to validate the assumed 1.8x DDP scaling
factor used in the Stage B wall-clock projection.

Launch: torchrun --nproc_per_node=2 src/distill_ddp_scaling_probe.py --steps 60
"""
import os
import sys
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.attention import SDPBackend, sdpa_kernel

WORKDIR = os.path.expanduser("~/work/BMO-Project/knowledge_distillation_project")
sys.path.insert(0, f"{WORKDIR}/vendor/moshi_gqa")
sys.path.insert(0, f"{WORKDIR}/src")
from distill_production import build_student, build_teacher, load_wikitext_batches, TOKENIZER, CORPUS, TEXT_CARD  # noqa: E402


class StudentWrapper(nn.Module):
    """Combines student LMModel + adapter into one Module so DDP can wrap
    a single set of participating parameters (all requires_grad=True,
    unfrozen from step 0 -- this probe measures steady unfrozen throughput
    only, not the freeze/unfreeze transition itself)."""

    def __init__(self, student, adapter, n_chunks):
        super().__init__()
        self.student = student
        self.adapter = adapter
        self.n_chunks = n_chunks

    def forward(self, input_ids):
        x_s = self.student.text_emb(input_ids)
        h = torch.utils.checkpoint.checkpoint_sequential(
            list(self.student.transformer.layers), self.n_chunks, x_s, use_reentrant=False,
        )
        h = self.student.out_norm(h)
        logits = self.student.text_linear(h)
        h_adapted = self.adapter(h)
        return logits, h_adapted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=2)  # PER GPU/rank
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    def log(msg):
        if local_rank == 0:
            print(msg, flush=True)

    log(f"[SETUP] world_size={world_size} device={device}")

    torch.manual_seed(0)
    teacher = build_teacher(device)
    student, adapter = build_student(device)
    for p in student.parameters():
        p.requires_grad_(True)
    student.emb.requires_grad_(False)  # audio embeddings not touched in Stage A, consistent w/ distill_production.py
    for p in adapter.parameters():
        p.requires_grad_(True)
    # LMModel constructs depformer submodules (random-init, since Stage A's
    # checkpoint deliberately excludes depformer weights) even though this
    # forward pass never calls them. Under plain single-GPU autograd this is
    # silently fine (untouched leaf params just never get .grad populated).
    # Under DDP it is a hard error: DDP expects every requires_grad=True
    # param to receive a gradient every step unless told otherwise. Freezing
    # depformer here is not just a DDP workaround -- it's also the correct
    # thing to do regardless, since depformer must never train during
    # Stage A. Discovered empirically: a first DDP run without this crashed
    # with "Expected to have finished reduction..." naming exactly the
    # depformer-prefixed parameter indices as unused.
    depformer_param_count = 0
    for n, p in student.named_parameters():
        if n.startswith("depformer") or n.startswith("linears"):
            p.requires_grad_(False)
            depformer_param_count += 1
    log_prefix = f"[rank {os.environ.get('LOCAL_RANK', 0)}]"
    print(f"{log_prefix} froze {depformer_param_count} depformer/linears params (unused in Stage A forward)")

    wrapper = StudentWrapper(student, adapter, n_chunks=4).to(device)
    if world_size > 1:
        wrapper = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False)

    opt = torch.optim.AdamW(wrapper.parameters(), lr=3e-5)

    data_iter = load_wikitext_batches(TOKENIZER, CORPUS, args.seq_len, args.batch_size, device)

    def centered(h):
        return h - h.mean(dim=(0, 1), keepdim=True)

    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean()

    warmup_ddp_warnings = []
    step_times = []
    t_run_start = time.time()
    for step in range(args.steps):
        t0 = time.time()
        batch = next(data_iter)
        input_ids = batch[:, :-1]
        target_ids = batch[:, 1:]

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            with torch.no_grad():
                x_t = teacher.text_emb(input_ids)
                h_teacher = teacher.transformer(x_t)
                h_teacher = teacher.out_norm(h_teacher).float()
            logits, h_adapted = wrapper(input_ids)

        h_teacher = h_teacher.float()
        h_adapted = h_adapted.float()
        cos_sim_unc = cos(h_adapted, h_teacher)
        cos_loss = 1.0 - cos_sim_unc
        scale = (h_teacher.norm(dim=-1, keepdim=True) / (h_adapted.norm(dim=-1, keepdim=True) + 1e-6)).detach()
        mse_loss = F.mse_loss(h_adapted * scale, h_teacher)
        hidden_loss = cos_loss + 0.01 * mse_loss
        ce_loss = F.cross_entropy(logits.reshape(-1, TEXT_CARD).float(), target_ids.reshape(-1))
        total_loss = hidden_loss + 0.5 * ce_loss

        opt.zero_grad(set_to_none=True)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            total_loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

        torch.cuda.synchronize()
        step_s = time.time() - t0
        step_times.append(step_s)
        local_tok_per_s = args.batch_size * args.seq_len / step_s
        if step % 5 == 0 or step == args.steps - 1:
            log(f"[TRAIN] step={step:3d} L_total={total_loss.item():.4f} "
                f"step_s={step_s:.3f} local_tok/s={local_tok_per_s:.0f} "
                f"(x{world_size} ranks = aggregate {local_tok_per_s*world_size:.0f} tok/s)")

    total_time = time.time() - t_run_start
    # steady-state: drop first 10 steps (cudnn/allocator warmup + DDP bucket rebuild)
    steady = step_times[10:]
    steady_step_s = sum(steady) / len(steady)
    steady_local_tok_s = args.batch_size * args.seq_len / steady_step_s
    steady_aggregate_tok_s = steady_local_tok_s * world_size
    log(f"\n[DONE] world_size={world_size} steps={args.steps} total_time={total_time:.1f}s")
    log(f"[DONE] steady-state (steps 10-{args.steps-1}): step_s={steady_step_s:.4f} "
        f"local_tok/s={steady_local_tok_s:.0f} aggregate_tok/s={steady_aggregate_tok_s:.0f}")

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
