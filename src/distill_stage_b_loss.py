"""Stage B loss build + overhead profiling (build-and-profile only, no real training).

Reuses build_student/build_teacher from distill_production.py. Adds the frozen
depformer (loaded from checkpoints/teacher_frozen_depformer.safetensors) shared
between teacher's own forward and the student's adapter-projected forward, per
the project's core architecture (frozen depformer, never retrained).

Stream-count finding (verified against personaplex_repo/moshi/moshi/models/lm.py
this run): `Ka = self.dep_q` (line 576), `self.linears` sized `dep_q` (=8), not
`n_q` (=16) -- the depformer structurally only ever produces 8 real codebook
logit streams (Moshi's own). The other 8 (user/other-speaker) are never a model
output under dep_q=8; "dropping" them isn't a choice, there's nothing there.
L_logits therefore covers 9 real streams: text (alpha=100) + semantic k=1,2
(alpha=100) + acoustic k=3-8 (alpha=1), T=2.0.

GPU 0 only.
"""
import os
import sys
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

WORKDIR = os.path.expanduser("~/work/BMO-Project/knowledge_distillation_project")
sys.path.insert(0, f"{WORKDIR}/vendor/moshi_gqa")
sys.path.insert(0, f"{WORKDIR}/src")
from moshi.models.lm import LMModel  # noqa: E402
from distill_production import build_student, build_teacher  # noqa: E402

TEACHER_DEPFORMER_CKPT = f"{WORKDIR}/checkpoints/teacher_frozen_depformer.safetensors"
CARD = 2048
DEP_Q = 8
N_Q = 16


def load_frozen_depformer_into(model, device):
    """Load teacher_frozen_depformer.safetensors depformer.*/linears.*/depformer_in.*/
    depformer_emb.*/depformer_text_emb.* weights into an already-constructed
    LMModel's depformer submodules (which exist by default per the DDP-validation
    finding). Freezes them explicitly (also required for DDP correctness, per
    PROGRESS.md)."""
    with safe_open(TEACHER_DEPFORMER_CKPT, framework="pt") as f:
        sd = {k: f.get_tensor(k) for k in f.keys()}
    depformer_prefixes = ("depformer.", "depformer_in.", "depformer_emb.",
                           "depformer_text_emb.", "linears.")
    filtered = {k: v for k, v in sd.items() if k.startswith(depformer_prefixes)}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    real_missing = [m for m in missing if m.startswith(depformer_prefixes)]
    print(f"[DEPFORMER LOAD] loaded {len(filtered)} tensors, "
          f"missing depformer keys={len(real_missing)}, unexpected={len(unexpected)}")
    assert not real_missing, f"depformer keys not loaded: {real_missing[:10]}"
    # Explicit freeze -- required for DDP correctness (found in the DDP
    # validation task this session) and objectively correct regardless: the
    # depformer must never train during Stage A/B.
    n_frozen = 0
    for name, p in model.named_parameters():
        if name.startswith(depformer_prefixes):
            p.requires_grad_(False)
            n_frozen += 1
    print(f"[DEPFORMER LOAD] explicitly froze {n_frozen} depformer params")
    return model


def centered_cosine(a, b, eps=1e-6):
    """a, b: [..., D]. Mean-subtract over all leading dims jointly per channel,
    per the validated Stage A methodology (fixes the uncentered shared-bias
    artifact found and diagnosed earlier this session)."""
    a_c = a - a.mean(dim=tuple(range(a.dim() - 1)), keepdim=True)
    b_c = b - b.mean(dim=tuple(range(b.dim() - 1)), keepdim=True)
    a_flat = a_c.reshape(-1, a_c.shape[-1])
    b_flat = b_c.reshape(-1, b_c.shape[-1])
    cos = F.cosine_similarity(a_flat, b_flat, dim=-1, eps=eps)
    return cos.mean()


STUDENT_HOOK_LAYERS = list(range(0, 28, 4))  # [0,4,8,12,16,20,24] -- 7 terms
TEACHER_HOOK_LAYERS = [min(round(l * 32 / 28), 31) for l in STUDENT_HOOK_LAYERS]  # [0,5,9,14,18,23,27]


def hidden_intermediate_loss(student_layers, teacher_layers, adapter):
    """student_layers/teacher_layers: dicts keyed by layer index -> [B,T,D]
    tensor, populated ONLY for the indices in STUDENT_HOOK_LAYERS/
    TEACHER_HOOK_LAYERS (fix (a): previously every one of the 28/32 layers was
    hooked and retained even though only 7 of each are ever read -- on the
    student side those extra 21 entries were graph-connected, needlessly
    pinning their backward dependencies in memory for the whole step).
    g(l) = round(l*32/28). Uses the SHARED adapter (2048->4096) for all terms
    -- simplification vs the original spec's "per-layer learned projections",
    flagged in the report, not silently done."""
    total = 0.0
    terms = 0
    for l, g_l in zip(STUDENT_HOOK_LAYERS, TEACHER_HOOK_LAYERS):
        s_h = adapter(student_layers[l])
        t_h = teacher_layers[g_l]
        cos = centered_cosine(s_h, t_h)
        total = total + (1.0 - cos)
        terms += 1
    return total / max(terms, 1), terms


AUDIO_KD_ALPHAS = [100.0, 100.0] + [1.0] * 6  # k=0,1 semantic; k=2..7 acoustic


def logits_kd_loss_chunk(student_audio_logits, teacher_audio_logits, T=2.0):
    """Same math as before, applied to ONE time chunk: [B*T_chunk, Ka=8, card].
    Returns (weighted_kl_sum_over_this_chunk [Ka], n_frames_in_chunk) so the
    caller can accumulate an EXACT running sum across chunks and normalize
    once at the end -- fix (b), see logits_kd_loss_chunked below for why this
    is exact, not approximate."""
    s_logp = F.log_softmax(student_audio_logits / T, dim=-1)
    t_p = F.softmax(teacher_audio_logits / T, dim=-1)
    kl_per_stream = F.kl_div(s_logp, t_p, reduction="none").sum(dim=-1)  # [B*T_chunk, Ka]
    return kl_per_stream.sum(dim=0), kl_per_stream.shape[0]  # [Ka] sum, scalar count


def finalize_logits_kd(kl_sum, n_frames_total, T=2.0):
    alphas = torch.tensor(AUDIO_KD_ALPHAS, device=kl_sum.device)
    kl_mean_per_stream = kl_sum / n_frames_total  # exact: sum over ALL chunks / total count
    weighted = (kl_mean_per_stream * alphas).sum() / alphas.sum()
    return weighted * (T ** 2), kl_mean_per_stream.detach()


def text_kd_loss(student_text_logits, teacher_text_logits, T=2.0, alpha=100.0):
    s_logp = F.log_softmax(student_text_logits / T, dim=-1)
    t_p = F.softmax(teacher_text_logits / T, dim=-1)
    kl = F.kl_div(s_logp, t_p, reduction="batchmean")
    return kl * (T ** 2) * alpha / 100.0  # normalized so alpha=100 -> weight 1.0 in the sum, matches other terms' scale


def run_profile(steps, batch_size, seq_len, device, teacher_device=None, full_loss=True):
    """device = student's GPU (the binding memory constraint, this is what we
    report peak for). teacher_device defaults to `device` (old co-resident
    behavior) unless explicitly given a different GPU -- the real memory fix:
    teacher is frozen (no_grad, no optimizer state, no DDP participation), a
    pure function, so it gets its own card. Only its outputs (hidden states,
    logits -- ~9 streams x T x 2048 in bf16, ~100MB/step) cross the bus,
    transferred via .to(device) right where each is produced."""
    if teacher_device is None:
        teacher_device = device
    split = teacher_device != device
    print(f"\n=== profile: full_loss={full_loss} steps={steps} B={batch_size} T={seq_len} "
          f"student_device={device} teacher_device={teacher_device} split={split} ===")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    if split:
        torch.cuda.reset_peak_memory_stats(teacher_device)
    student, adapter = build_student(device)
    teacher = build_teacher(teacher_device)
    load_frozen_depformer_into(teacher, teacher_device)  # teacher's own depformer, frozen, lives with the teacher
    # Student uses the SAME frozen depformer instance (adapter-projected hidden
    # -> teacher.forward_depformer_training), per "student hidden state ->
    # adapter -> 4096 -> same frozen depformer -> audio logits". Since the
    # depformer now lives on teacher_device, the student's adapter output has
    # to cross the bus to reach it, and the resulting logits cross back --
    # gradients flow through both .to() transfers automatically (autograd
    # supports cross-device graphs natively), so the depformer being "frozen"
    # doesn't block gradient flow back to the student/adapter, only to the
    # depformer's OWN (frozen) parameters.

    # fix (a): hook ONLY the layer indices hidden_intermediate_loss actually
    # reads (7 of 28 student, 7 of 32 teacher), not all of them. On the
    # student side the un-hooked layers' outputs are graph-connected (student
    # forward is not under no_grad) -- retaining all 28 needlessly pinned
    # their backward dependencies in memory for the whole step for no reason,
    # since 21 of them were never read by any loss term.
    student_layer_outs, teacher_layer_outs = {}, {}
    student_hooks, teacher_hooks = [], []
    if full_loss:
        def mk_hook(store, idx, detach_and_move_to=None):
            def hook(module, inp, out):
                t = out if not isinstance(out, tuple) else out[0]
                if detach_and_move_to is not None:
                    # Teacher hooks: under no_grad already, so .detach() is
                    # redundant but cheap; .to(device) is the real work --
                    # cross the bus once per captured layer (7 of them),
                    # same bus-transfer story as h_teacher/teacher_text_logits
                    # above, not a new memory concern.
                    t = t.detach().to(detach_and_move_to)
                store[idx] = t
            return hook
        for idx in STUDENT_HOOK_LAYERS:
            student_hooks.append(student.transformer.layers[idx].register_forward_hook(mk_hook(student_layer_outs, idx)))
        for idx in TEACHER_HOOK_LAYERS:
            teacher_hooks.append(teacher.transformer.layers[idx].register_forward_hook(
                mk_hook(teacher_layer_outs, idx, detach_and_move_to=device if split else None)))

    embed_params = list(student.text_emb.parameters()) + list(student.text_linear.parameters()) + list(adapter.parameters())
    body_params = [p for n, p in student.named_parameters()
                    if not n.startswith(("depformer", "linears")) and p.requires_grad
                    and not any(p is q for q in embed_params)]
    for n, p in student.named_parameters():
        if n.startswith(("depformer", "linears")):
            p.requires_grad_(False)
    optimizer = torch.optim.Adam([
        {"params": embed_params, "lr": 3e-4},
        {"params": body_params, "lr": 3e-5},
    ])

    # Synthetic placeholder data -- profiling only, no meaningful loss values.
    # Index tensors (int64, tiny) are cheap to hold on both devices -- built
    # once on `device` then copied to `teacher_device` if split, not
    # recomputed per step.
    torch.manual_seed(0)
    text_ids = torch.randint(260, 32000, (batch_size, seq_len), device=device)
    audio_ids = torch.randint(0, CARD, (batch_size, N_Q, seq_len), device=device)  # [B, n_q, T]
    full_sequence = torch.cat([text_ids.unsqueeze(1), audio_ids], dim=1)  # [B, 1+n_q, T] = [B,17,T]
    if split:
        text_ids_t = text_ids.to(teacher_device)
        audio_ids_t = audio_ids.to(teacher_device)
        full_sequence_t = full_sequence.to(teacher_device)
    else:
        text_ids_t, audio_ids_t, full_sequence_t = text_ids, audio_ids, full_sequence

    step_times = []
    peak_mem_mb = None
    for step in range(steps):
        student_layer_outs.clear()
        teacher_layer_outs.clear()
        torch.cuda.synchronize(device)
        if split:
            torch.cuda.synchronize(teacher_device)
        t0 = time.time()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), \
                sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            # bf16 fix (step 1 of this task): student was previously running
            # this whole forward in plain fp32 -- distill_production.py keeps
            # weights fp32 (for optimizer stability) but wraps the forward in
            # torch.autocast(bfloat16), which is where its ~2x-smaller
            # activation memory actually comes from. This file never had the
            # autocast wrapper at all (only the teacher's WEIGHTS were bf16,
            # via build_teacher's dtype=torch.bfloat16 -- the student's
            # activations were the ones still fp32). Matched here now; the
            # manual `.to(torch.bfloat16)` casts that used to compensate for
            # this are no longer needed, autocast handles it.
            x_s = student.text_emb(text_ids)
            for k in range(N_Q):
                x_s = x_s + student.emb[k](audio_ids[:, k])
            # fix (c): activation checkpointing was NOT applied here at all --
            # confirmed by direct measurement (isolated probe): a plain
            # student.transformer forward call at B=1,T=3000 allocates ~32GB
            # of activations before backward even starts, on top of ~11.4GB
            # of fp32 weights -- by far the single largest contributor to the
            # 70-76GB peak, dwarfing fixes (a)+(b) (~700MB combined). Ported
            # the same checkpoint_sequential(..., 4 chunks) pattern already
            # used in distill_production.py, which this file never inherited
            # when it was built from that one.
            h_student = torch.utils.checkpoint.checkpoint_sequential(
                list(student.transformer.layers), 4, x_s, use_reentrant=False,
            )  # [B,T,2048]

            # Teacher forward runs entirely on teacher_device (own GPU when
            # split). Not checkpointed -- it's under no_grad, there's no
            # backward graph to trade recompute against, so checkpointing
            # would cost compute for zero memory benefit (directed choice,
            # not an oversight).
            with torch.no_grad():
                x_t = teacher.text_emb(text_ids_t)
                for k in range(N_Q):
                    x_t = x_t + teacher.emb[k](audio_ids_t[:, k])
                h_teacher_td = teacher.transformer(x_t)  # [B,T,4096] on teacher_device -- kept for the depformer calls below, which run where the depformer lives
                teacher_text_logits = teacher.text_linear(h_teacher_td)
            if split:
                # Cross the bus here: only h_teacher + teacher_text_logits,
                # ~9 streams x T x 2048 in bf16 order of magnitude -- the
                # ~100MB/step transfer this was designed around. Detached
                # (no_grad already ensures no graph), moved to student_device
                # so the loss ops below run as a single-device autograd graph
                # on the student's card.
                h_teacher = h_teacher_td.detach().to(device)
                teacher_text_logits = teacher_text_logits.detach().to(device)
            else:
                h_teacher = h_teacher_td

            h_adapted = adapter(h_student)  # [B,T,4096]
            student_text_logits = student.text_linear(h_student)

            l_hidden_final = 1.0 - centered_cosine(h_adapted, h_teacher)
            l_ce = F.cross_entropy(student_text_logits[:, :-1].reshape(-1, student_text_logits.shape[-1]),
                                    text_ids[:, 1:].reshape(-1))
            l_text_kd = text_kd_loss(student_text_logits, teacher_text_logits.float())

            loss = l_hidden_final + 0.5 * l_ce + l_text_kd

            if full_loss:
                l_hidden_inter, n_terms = hidden_intermediate_loss(student_layer_outs, teacher_layer_outs, adapter)

                # fix (b): chunk the ENTIRE audio-logit computation (depformer
                # forward AND the KL) over the time axis, not just the final
                # reduction on already-materialized full-T tensors -- the
                # depformer forward itself is what produces the large
                # [B*T, Ka=8, card] logit tensors (T=3000, card=2048, x2 for
                # teacher+student), and depformer is frame-independent (each
                # frame's 8-substep computation only conditions on that
                # frame's own hidden state, no cross-frame recurrence), so
                # slicing full_sequence/h_teacher/h_adapted along T and
                # running forward_depformer_training per chunk is EXACT, not
                # an approximation of the un-chunked result. The loss is a
                # mean over frames -> accumulate an exact running sum + count,
                # normalize once at the end.
                # The frozen depformer lives on teacher_device now (loaded
                # there via load_frozen_depformer_into(teacher, teacher_device)
                # above), so BOTH the teacher's own depformer call and the
                # student's adapter-projected one run there -- full_sequence_t
                # and h_teacher_td (the un-transferred, teacher_device copy)
                # are used for indexing/conditioning; h_adapted crosses the
                # bus per-chunk WITHOUT detaching (gradient must flow back to
                # the student/adapter through this transfer); the resulting
                # student-path logits cross back to `device` before the KL,
                # so the loss reduction itself stays single-device.
                CHUNK = 256
                T_total = full_sequence.shape[-1]
                kl_sum = None
                n_frames_seen = 0
                for c0 in range(0, T_total, CHUNK):
                    c1 = min(c0 + CHUNK, T_total)
                    seq_chunk_t = full_sequence_t[:, :, c0:c1]
                    # forward_depformer_training returns [B, Ka, T_chunk, card]
                    # (confirmed from source). The PREVIOUS (unchunked) version
                    # of this code indexed [:, :, 0] here, which selects T=0
                    # ONLY -- a real correctness bug, found while implementing
                    # this fix: the loss was silently computed over a single
                    # frame despite running the full-T depformer forward.
                    # Fixed: permute to [B, T_chunk, Ka, card] then flatten
                    # B and T together, covering every frame in the chunk.
                    with torch.no_grad():
                        t_logits_c = teacher.forward_depformer_training(seq_chunk_t, h_teacher_td[:, c0:c1].detach())
                        t_logits_c = t_logits_c.permute(0, 2, 1, 3).reshape(-1, DEP_Q, CARD).float()
                        if split:
                            t_logits_c = t_logits_c.to(device)
                    h_adapted_chunk_td = h_adapted[:, c0:c1].to(teacher_device) if split else h_adapted[:, c0:c1]
                    s_logits_c = teacher.forward_depformer_training(seq_chunk_t, h_adapted_chunk_td.to(torch.bfloat16))
                    s_logits_c = s_logits_c.permute(0, 2, 1, 3).reshape(-1, DEP_Q, CARD).float()
                    if split:
                        s_logits_c = s_logits_c.to(device)  # gradient-carrying transfer, NOT detached
                    kl_c_sum, n_c = logits_kd_loss_chunk(s_logits_c, t_logits_c)
                    kl_sum = kl_c_sum if kl_sum is None else kl_sum + kl_c_sum
                    n_frames_seen += n_c
                    del t_logits_c, s_logits_c  # don't hold this chunk's logits into the next iteration
                l_logits, kl_per_stream = finalize_logits_kd(kl_sum, n_frames_seen)

                loss = loss + l_hidden_inter + l_logits
                # L_attn_out: DEFERRED. Needs post-o_proj hidden states specifically
                # (not full layer output), which requires hooking inside
                # StreamingMultiheadAttention.forward at the out_proj call, not just
                # the layer boundary -- more plumbing than fits this profiling task.
                # Not silently dropped: flagged here and in the report.

        optimizer.zero_grad()
        # sdpa_kernel must also wrap backward(): checkpointing recomputes the
        # forward pass (including SDPA) during backward, outside the
        # forward-only `with` block above -- same fix already documented in
        # distill_production.py, ported here now that checkpointing is used.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            loss.backward()
        torch.nn.utils.clip_grad_norm_(embed_params + body_params, 1.0)
        optimizer.step()

        torch.cuda.synchronize(device)
        if split:
            torch.cuda.synchronize(teacher_device)
        step_times.append(time.time() - t0)
        if step == steps - 1:
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
            peak_mem_teacher_mb = torch.cuda.max_memory_allocated(teacher_device) / 1e6 if split else None
        print(f"step={step} time={step_times[-1]:.4f}s loss={loss.item():.4f}"
              + (f" l_hidden_inter={l_hidden_inter.item():.4f} l_logits={l_logits.item():.4f}" if full_loss else ""))

    for h in student_hooks + teacher_hooks:
        h.remove()
    steady = step_times[2:] if len(step_times) > 2 else step_times
    avg = sum(steady) / len(steady)
    if split:
        print(f"[MEM] student_device({device}) peak={peak_mem_mb:.1f}MB  teacher_device({teacher_device}) peak={peak_mem_teacher_mb:.1f}MB")
    return avg, peak_mem_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=3000)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--teacher_device", type=str, default=None,
                     help="If set and different from --device, the frozen teacher (and shared depformer) "
                          "run on this GPU instead, reclaiming its resident+transient footprint from the "
                          "student's card. Forgoes 2-GPU DDP in exchange for ~2x memory headroom.")
    args = ap.parse_args()
    args.device = torch.device(args.device)
    args.teacher_device = torch.device(args.teacher_device) if args.teacher_device else None

    avg_full, mem_full = run_profile(args.steps, args.batch_size, args.seq_len, args.device,
                                      teacher_device=args.teacher_device, full_loss=True)

    torch.cuda.empty_cache()
    if args.teacher_device is not None:
        torch.cuda.empty_cache()  # both devices' caches, harmless to call twice
    avg_stageA, mem_stageA = run_profile(args.steps, args.batch_size, args.seq_len, args.device,
                                          teacher_device=args.teacher_device, full_loss=False)

    print(f"\n=== RESULT ===")
    print(f"Stage-A-only (hidden+CE+text_kd), T={args.seq_len}: {avg_stageA:.4f}s/step, peak_mem={mem_stageA:.1f}MB")
    print(f"Full Stage B loss, T={args.seq_len}: {avg_full:.4f}s/step, peak_mem={mem_full:.1f}MB")
    print(f"REAL OVERHEAD MULTIPLIER: {avg_full/avg_stageA:.3f}x")


if __name__ == "__main__":
    main()
