# KD Project Progress

> ## ⚠️ SECOND HIGHEST-VALUE FINDING — silent frame-0-only KL bug
> **Every `L_logits` value computed before 2026-08-11's memory-profiling task
> was silently measured over frame 0 only, not the full T=3000 sequence.**
> The original (unchunked) `logits_kd` implementation indexed
> `teacher_audio_logits[:, :, 0]` on a `[B, Ka, T, card]` tensor — that's
> index 0 along the **time** axis, i.e. one frame out of three thousand — not
> the intended full-sequence loss. The depformer forward itself still ran at
> full T (so the *compute-cost* measurement behind the 1.512x overhead
> multiplier was still roughly right), but the KL loss value itself was
> computed over 1/3000th of the sequence the entire time this term existed.
> Found and fixed while implementing the time-chunked KL for the memory
> profiling task (`permute(0,2,1,3).reshape(...)`, now covers every frame).
>
> **Nothing derived from any earlier `L_logits`/audio-logit-KD number in this
> project is trustworthy** — treat every such value from before this fix as
> void, not just "slightly off." This is the **fourth** bug in this project
> that ran silently, with no crash, no NaN, no error — just a plausible-looking
> wrong number — joining the RoPE convention mismatch, the KV-cache
> `num_heads`-vs-`num_kv_heads` sizing bug, and the four-and-counting
> `torch.nn.Linear` device/dtype omissions. All four share the same shape:
> code that looks correct from its signature/call site, and is wrong at
> exactly the one spot nothing had exercised yet.



## 2026-08-11 — Stage B memory profiled and partially fixed (a)+(b)+(c), GPU 1

Directive: diagnose the 70.4-76.0GB peak (batch=1, T=3000) found in the prior
Stage B profiling session, in strict order (a) teacher no_grad/detach check,
(b) chunk the KL over time, (c) confirm/fix activation checkpointing — report
peak after (a)+(b) before touching (c). No context chunking (forbidden — the
project needs Stage B to learn streaming-state continuity, not lose it to a
speed/memory hack).

**Part 1 (carry-forward fixes) — already done by a sibling task, confirmed
not re-needed.** Both `distill_production.py` and `distill_stage_b_loss.py`
already explicitly freeze `depformer*`/`linears*` params and already use
`torch.cuda.synchronize()` for honest step timing — a prior fork in this
session's chain (the Stage A 3k-step continuation) carried both forward
already. No stale "1.8x" DDP-factor references found in either file. Nothing
to change here.

**(a) — teacher path is clean; the real (a)-class issue was on the student
side.** Teacher's own forward, its hidden states, its text logits, and its
depformer call are ALL correctly wrapped in `torch.no_grad()` (confirmed by
reading every call site) — `h_teacher.detach()` is even applied redundantly
on top for the depformer call. **But**: `hidden_intermediate_loss` only ever
reads 7 of 28 student layers and 7 of 32 teacher layers (`g(l)=round(l*32/28)`
stride-4 sampling), while the forward hooks were capturing and retaining ALL
28/32 — on the student side those extra 21 unused entries were
graph-connected (student forward isn't under no_grad), needlessly pinning
their backward dependencies for the whole step. Fixed: hooks now only attach
to the actually-needed layer indices (`STUDENT_HOOK_LAYERS`/
`TEACHER_HOOK_LAYERS`, stored in an index-keyed dict, not an append-all list).

**(b) — chunked the ENTIRE depformer-forward-and-KL computation over time,
not just the final reduction**, since the memory cost lives in materializing
`[B*T, 8, 2048]` logit tensors (T=3000) for both teacher and student
simultaneously — chunking only the loss reduction on already-materialized
full-T tensors would have saved nothing. Confirmed EXACT (not approximate)
from source: `forward_depformer_training` (`vendor/moshi_gqa/moshi/models/
lm.py:588`) reshapes to `view(B*T, Ka, -1)` and runs the depformer with zero
cross-frame coupling — frame-independent, so slicing along T and processing
256-frame chunks is bit-identical to one big call. Implemented via an exact
running-sum/count accumulator (`logits_kd_loss_chunk`/`finalize_logits_kd`),
never holding more than one chunk's logits at a time.

**Real correctness bug found and fixed while implementing (b), not just a
memory issue**: the previous (unchunked) code indexed `teacher_audio_logits[:,
:, 0]` on a `[B, Ka, T, card]` tensor — that's index 0 along the T axis, i.e.
**frame 0 only**, not all T frames. The KL loss was silently being computed
over a single frame despite running the depformer forward over the full
T=3000 sequence. Fixed: `permute(0, 2, 1, 3).reshape(-1, Ka, card)`, covering
every frame. This means the *previously reported* 1.512x overhead multiplier
and the L_logits values from the prior session were measuring something
subtly different from the intended full-sequence loss — the depformer
forward's own compute cost (which dominates the multiplier) was still
measured correctly at full T, so 1.512x is probably still roughly right, but
flagging this since it's a real prior-session correctness gap, not just
today's memory work.

**Peak memory after (a)+(b) only** (before touching (c), as directed),
10-step steady-state profile, B=1, T=3000:
```
Stage-A-only (hidden+CE+text_kd):  peak=70,403.1 MB   (unchanged -- (a)/(b) only touch the full_loss path)
Full Stage B loss:                 peak=75,309.2 MB   (was 75,999 MB -- only ~690 MB recovered, ~0.9%)
```
(a)+(b) recovered far less than expected — this ruled OUT the hook-retention
and un-chunked-KL-tensor hypotheses as the dominant driver and pointed
directly at (c).

**Isolated diagnostic probe** (separate from the main script, run to find the
real driver before touching (c)): built student (fp32, 1.97B) + teacher
(bf16, 7.7B) — 11,419.7 MB + 15,376.0 MB = 26.8GB of weights, as expected.
**A single, plain `student.transformer` forward call at B=1,T=3000 — forward
only, no backward yet — allocated ~32GB on its own** (11,419.7 -> 43,341.4
MB), before the teacher forward even ran (which added only +50MB under
no_grad, as expected). This is because `distill_stage_b_loss.py` never
applied activation checkpointing to the student's 28-layer body at all —
confirmed by direct code inspection, this file was built by copying loss
logic from `distill_production.py` but didn't carry over that file's
`checkpoint_sequential` pattern. By far the single largest contributor to
the 70-76GB peak, dwarfing (a)+(b)'s combined ~700MB.

**(c) fix**: ported the same `checkpoint_sequential(list(student.transformer.
layers), 4, x_s, use_reentrant=False)` pattern already used in
`distill_production.py`. Also had to extend the `sdpa_kernel(...)` context
to wrap `.backward()` as well as the forward call — checkpointing recomputes
the forward pass (including the SDPA call) during backward, which happens
outside the original forward-only `with` block; the same fix was already
documented for `distill_production.py`, just hadn't been needed here until
checkpointing was added. (Also noted, not fixed within this directive's
scope: this file never wraps the student in `torch.autocast(bfloat16)`
either, unlike `distill_production.py` — student runs plain fp32 throughout,
which independently roughly doubles activation memory vs. bf16. Flagging as
a further, not-yet-taken opportunity.)

**Peak memory after ALL THREE fixes**, same 10-step profile:
```
Stage-A-only (hidden+CE+text_kd):  peak=58,526.2 MB   (was 70,403.1 -- real 11.9GB / 16.9% recovered)
Full Stage B loss:                 peak=67,045.3 MB   (was 75,309.2 -- real 8.3GB / 11.0% recovered)
REAL OVERHEAD MULTIPLIER: 1.378x   (was 1.462x after (a)+(b), 1.512x originally)
```

**Net result: a real, meaningful reduction (75,999 -> 67,045 MB, ~11.9GB /
15.7% off the original peak), but still 67GB of 80GB (84%) at batch=1.**
Checkpointing recovered less than the isolated 32GB student-forward-alone
measurement might suggest — the likely remaining driver, NOT addressed by
this directive's scope (checkpointing was specified for the student's 28
layers only): the teacher's own forward pass (7.7B params, bf16, 32 layers,
T=3000, un-checkpointed) still needs substantial transient peak memory to
compute its activations even though `no_grad` means none of them are
retained for backward — a compute-time peak, not a backward-graph-retention
one, and a structurally different problem from what (a)/(b)/(c) targeted.

**Batch=4 is very likely still infeasible on a single 80GB GPU at this
context length even after these fixes** (67GB leaves only ~13GB headroom,
nowhere near enough to scale batch 1->4 even with sub-linear scaling). This
should stay an open blocker for the Stage B wall-clock projection's batch
assumption, not treated as resolved by today's ~16% recovery.

Per the directive's explicit scope: no context/sequence chunking attempted
(forbidden), no further mitigation beyond (a)/(b)/(c), no real training run.
Project owner to decide next steps (teacher-side memory work, multi-GPU
model-parallel sharding of the teacher, or accepting batch=1/gradient
accumulation for Stage B).

Files: `src/distill_stage_b_loss.py` (modified in place — this is the
project's own Stage B loss file, not a vendored dependency).

## 2026-08-11 — Stage A extended to 3000 steps (GPU 1): slope accelerates, not flattens

Extended `distill_production.py`'s run to 3000 steps on the wikitext-smoke
corpus (same config: `freeze_body_steps=40`, `embed` lr constant 3e-4, `body`
lr ramping 0->3e-5 over 200 steps post-unfreeze, `lambda_h` ramping 0->1.0
over 150 steps post-unfreeze), sync-timed throughout. Completed cleanly:
3000/3000 steps, 786.9s, **3904 tok/s avg (sync-timed)** — consistent with
the isolated DDP-scaling-probe's single-GPU 3948 tok/s figure from a sibling
task, a useful cross-check that both measurements are trustworthy.

**Centered cosine, windowed means (200-step blocks):**
```
steps    0-199:  0.0091      steps 1600-1799: 0.1459
steps  400-599:  0.0419      steps 2000-2199: 0.1949
steps  800-999:  0.0710      steps 2400-2599: 0.1967
steps 1200-1399: 0.1113      steps 2800-2999: 0.2420
```
Monotonic climb over the full run, ~0.009 -> ~0.242 — an order of magnitude
past the earlier 500-step run's final window (0.036). Regression slopes
positive across almost every 500-step window (7-14e-5/step through most of
the run); **verdict: accelerating, not flattening** — of the three
hypothesized outcomes (hold/accelerate/flatten), this is a clean accelerate.

**Real caveat, not glossed over**: the wikitext corpus (14,313 paragraphs)
was exhausted and reshuffled at step 2608 (`epoch 0->1`). `L_ce` shows a
sharp discontinuity exactly there — steady decline 3.79->2.84 through step
2599, then a sudden drop to 1.85 by step 2800, consistent with partial
memorization of now-repeated data rather than continued real learning.
Centered cosine's climb shows no comparable kink through the same boundary
(0.197 -> 0.217 -> 0.242, smooth), suggesting geometric alignment is less
sensitive to the repeat than next-token CE — but the last ~400 steps can't be
fully trusted as confound-free. The trend through ~step 2600 (still climbing
to ~0.20, still accelerating, before the corpus repeat) is the clean,
trustworthy part of this result.

Files: `logs/distill_stage_a_production_3k.csv`,
`logs/distill_stage_a_3k_stdout.txt`.


## 2026-08-11 — Stage B loss built and profiled (GPU 0); divergence tracker now 5 entries

**Part A — stream-count question resolved from source, not assumption.**
Verified in `personaplex_repo/moshi/moshi/models/lm.py`: `forward_depformer_training`
uses `Ka = self.dep_q` (line 576/~581), `self.linears` is sized `dep_q` (=8),
not `n_q` (=16). The depformer **structurally only ever produces 8 real
codebook logit streams** (Moshi's own). The other 8 (user/other-speaker
codebooks) are never a model output under `dep_q=8` — confirmed consistent
with the earlier session finding that the depformer's cache-write loop bound
is `dep_q`. "Dropping the user-side acoustic streams" isn't a choice to make;
there's structurally nothing there to keep. `L_logits` therefore covers 9 real
streams: text (α=100) + semantic k=1,2 (α=100) + acoustic k=3-8 (α=1), T=2.0.
The requested 9-stream-vs-17-stream memory comparison isn't meaningful to run
for the same reason — there is no code path that produces a 16-audio-stream
logit tensor to compare against; only 8 exist.

**Two MORE instances of the device-placement bug found and fixed** (now the
3rd and 4th, on top of `text_linear` — see the earlier "divergence tracker"
entry, which should be read as tracking 5 total now, not 3):
`depformer_in` (`lm.py`, two `torch.nn.ModuleList` branches, ~line 405-410)
and `linears` (~line 431) were both missing `device=`/`dtype=` kwargs on
their `torch.nn.Linear` constructors — same silent-CPU-placement failure
mode, this time surfaced immediately (not silently) because `mat2 is on cpu`
fires the instant `forward_depformer_training` is called, which nothing in
this project had exercised until this task. Fixed identically to
`text_linear`'s fix. `depformer_emb`/`depformer_text_emb` were already correct
(they use the pre-existing `EmbeddingFactory` partial, which already threads
`device=`/`dtype=`).

**Part B — implementation summary.** New `src/distill_stage_b_loss.py`,
Stage A's file (`distill_production.py`) untouched. Implemented:
`L_hidden_final` (reused, validated), `L_hidden_intermediate` (every 4th
student layer via forward hooks, `g(l)=round(l*32/28)`, centered cosine,
**using the single shared adapter for all 7 terms rather than separate
per-layer learned projections** — a real simplification vs. the original
spec, flagged not silently done), `L_logits` (9-stream KL as above, via
`forward_depformer_training` run twice — once on the teacher's own hidden
state, once on the student's adapter-projected hidden state, both through the
SAME frozen depformer weights), `L_CE` (reused), text-stream KL (α=100).
**`L_attn_out` DEFERRED** — needs post-`o_proj` hidden states specifically,
which requires hooking inside `StreamingMultiheadAttention.forward` at the
`out_proj` call, not just the layer boundary; more plumbing than fit this
task's scope. Not silently dropped.

**Part C — real overhead multiplier, measured at Stage B's actual context
(seq_len=3000, batch=1), 10 steps, steady-state (first 2 steps excluded as
cuDNN-algorithm-search warmup)**:
```
Stage-A-only (hidden+CE+text_kd):  1.5794 s/step   peak_mem= 70,400 MB
Full Stage B loss (+ hidden_inter + depformer x2 + logits_kd): 2.3880 s/step   peak_mem= 75,999 MB
REAL OVERHEAD MULTIPLIER: 1.512x
```
Close to the earlier 1.3-1.5x guess (slightly above the top of the range, not
dramatically higher) — the depformer-forward cost itself turned out cheaper
relative to the temporal transformer's own cost than the "expensive, 8
substeps x 6 layers" framing implied, **because `forward_depformer_training`
batches all T frames into the depformer's own batch dimension** rather than
looping sequentially per frame — this is a training-time function, distinct
from the sequential `depformer_step` used for streaming generation, and it's
what makes the measured overhead this low.

**MUCH more consequential finding: peak memory at batch=1, T=3000 is already
70.4-76.0 GB — 88-95% of a single H100's 80GB.** This directly threatens the
Stage B wall-clock projection's batch~4 assumption: at this per-sample memory
cost, batch=4 on a single GPU is very likely to OOM without further memory
work (more aggressive activation checkpointing granularity, lower precision
for the frozen-depformer forward specifically, or sequence/context chunking).
**This should be treated as an open blocker for the batch-size assumption in
any Stage B wall-clock projection, not a footnote** — the projection's
"×~2x for batch 4 vs 2" term needs to be re-examined against real memory
headroom, not just assumed to scale for free.

Files: `src/distill_stage_b_loss.py` (new). No real Stage B training run —
build-and-profile only, as directed.

## 2026-08-11 — divergence tracker: ProjectedTransformer's Linear now counted too

Adding `transformer.py`'s `ProjectedTransformer.input_proj`/`output_projs`
(the `nn.Linear` with no `device=`/`dtype=` at all, found during the "Stage B
loss built" audit but left unfixed since it's off the active code path) to
the same tally as `text_linear`/`depformer_in`/`linears` below — **that's
four instances of one pattern now. Assume every `Linear` in this vendored
tree is guilty until checked**, not just the ones that happened to crash
first because something finally called them.

## 2026-08-11 — vendor/moshi_gqa/moshi/models/lm.py divergence tracker

`vendor/moshi_gqa` is a copy of `personaplex_repo/moshi`, never edited in
place there. As of today it deliberately diverges from that upstream in
**five places** (updated from three — two more instances of entry #3's exact
bug pattern were found while building the Stage B loss, see below), all in
`moshi/models/lm.py` and `moshi/modules/transformer.py`/`rope.py`. Tracked
here so future work knows exactly what changed and why, rather than
rediscovering it:

1. **GQA support** (`transformer.py`): asymmetric `in_proj` split
   (`embed_dim + 2*kv_dim` instead of `3*embed_dim`), K/V cached at
   `num_kv_heads` and `repeat_interleave`d to `num_heads` immediately before
   attention, `RingKVCache` sized on `num_kv_heads` (was incorrectly sized on
   `num_heads`, which would have run correctly and delivered zero memory
   benefit). Why: Helium-1-2b is natively 16 query / 8 KV heads; Moshi's
   original attention module has no GQA concept at all. `num_kv_heads`
   defaults to `None` -> `num_heads` (plain MHA, byte-identical to the
   original code path) so every existing non-GQA checkpoint is unaffected.
2. **RoPE convention** (`rope.py`): added `apply_rope_rotate_half` and a
   `RotaryEmbedding.convention` param (`"interleaved"` default, unchanged for
   everyone; `"rotate_half"` opt-in). Why: Moshi's native RoPE rotates
   dimension pairs `(2i, 2i+1)`; Helium was trained under Llama's `(i,
   i+D/2)` convention. Same frequency schedule, different pairing —
   mathematically inequivalent for any sequence longer than 1 token, and
   INVISIBLE at seqlen=1 (both conventions reduce to identity at position 0).
   This is the highest-value catch of the whole project so far: it would have
   shipped a model that loads cleanly, runs without error, passes any
   single-token sanity check, and silently produces wrong attention on every
   real multi-token inference. See the "GQA support added" entry below for
   the full isolation/gate account.
3. **`text_linear` device/dtype placement** (`lm.py`): `self.text_linear =
   torch.nn.Linear(dim, text_card+extra_text, bias=bias_proj, device=device,
   dtype=dtype)` — added the missing `device=`/`dtype=` kwargs. Why: without
   them this one `Linear` silently landed on CPU regardless of what `device=`
   was passed to `LMModel.__init__` (every other constructor in this file
   threads `device=`/`dtype=` correctly — `text_emb` via `EmbeddingFactory`,
   the transformer submodules, etc. — this was the one that didn't). Same
   class of bug as #2: looks parameterized and correct from the signature,
   silently wrong at one specific submodule. On the hot path for every text
   logit in Stages A-D. Found while wiring the real production trainer
   (`src/distill_production.py`), worked around at the call site first
   (`.to(device)`), then patched here properly — the workaround has since
   been removed from the call site.
4. **`depformer_in` device/dtype placement** (`lm.py`, two `torch.nn.ModuleList`
   branches, ~line 405-410): same missing `device=`/`dtype=` kwargs as #3.
   Found while building the Stage B loss (`src/distill_stage_b_loss.py`) —
   the first thing in this whole project to actually call
   `forward_depformer_training`, which is why this one and #5 went unnoticed
   until now despite existing since the GQA work landed. Fixed identically to
   #3.
5. **`linears` (depformer output heads) device/dtype placement** (`lm.py`,
   ~line 431): same bug again, same fix. `depformer_emb`/`depformer_text_emb`
   were already correct — they use the pre-existing `EmbeddingFactory`
   partial, which already threads `device=`/`dtype=` for every embedding
   table in this file.

Four of five divergences (#3, #4, #5) are the identical bug — a `torch.nn.Linear`
constructed without forwarding `device=`/`dtype=` — recurring at every
`Linear` in `lm.py` that isn't built through `EmbeddingFactory` or an
already-device-aware submodule constructor.

**Followed up on this immediately**: grepped every `nn.Linear(`/`torch.nn.Linear(`
call across `lm.py`, `transformer.py`, `gating.py`. Result: all 5 in `lm.py`
now correctly thread `device=`/`dtype=` (confirmed, no remaining un-audited
instances there). `gating.py` and most of `transformer.py` route through a
`factory_kwargs = {"device": device, "dtype": dtype}` dict spread via
`**factory_kwargs` — confirmed correct, not another instance of the bug.
**One more instance found, NOT fixed (out of scope, not on our active code
path)**: `transformer.py`'s `ProjectedTransformer` class (~lines 844, 852,
`self.input_proj`/`self.output_projs`) builds `nn.Linear` with no
`device=`/`dtype=` at all. Our student/teacher configs use plain
`StreamingTransformer` directly (`temporal_inner_dim=None` → the `else`
branch in `LMModel.__init__`, see the `hidden_scale`-vs-`temporal_dim_feedforward`
finding in the "Production path wired" entry below), so this class is never
instantiated by anything in this project today — flagged here so it doesn't
become a silent trap if `TemporalProjectedTransformer`/`ProjectedTransformer`
ever gets used later.

The frozen depformer is explicitly protected from divergences #1 and #2
(`lm.py`, `kwargs_dep["num_kv_heads"] = None`, `rope_convention` forced back
to `"interleaved"` for `kwargs_dep`) — it never sees GQA or rotate-half RoPE,
regardless of what the temporal transformer is configured with.

## 2026-08-11 — Production path (real LMModel/StreamingTransformer) wired, Stage A reproduces on GPU 0

Wired the real GQA-extended `vendor/moshi_gqa` `LMModel` (not manual forward
passes) into a new `src/distill_production.py`, pinned to GPU 0 while it was
genuinely idle (`nvidia-smi`: 0% util). Ported the smoke test's validated
loss/optimizer logic (centered-cosine `L_hidden_final`, two-permanent-param-
-group optimizer, body LR warmup 0->3e-5 over 200 steps, lambda_h warmup
0->1.0 over 150 steps, both starting at unfreeze) unchanged onto real model
forward calls, plus activation checkpointing (`checkpoint_sequential`, 4
chunks) across the 28 layers once unfrozen.

**Training-call pattern**: `StreamingTransformer.forward(x)` called directly
(no `.streaming()` context) processes the full `[B,T,C]` sequence in one
causal-masked pass — confirmed from source (`state = self._streaming_state`
is `None` outside a streaming context, `offset` stays 0, single loop over all
layers). No streaming/incremental state machinery needed or used for
training.

**Two bugs hit and fixed at the call site (not in vendor/moshi_gqa itself)**:
1. `student_2b.yaml`'s `temporal_dim_feedforward: 12288` is a DEAD config key
   for the plain (non-projected) transformer path — `LMModel.__init__` only
   routes `temporal_dim_feedforward` through `TemporalProjectedTransformer`,
   which requires `temporal_inner_dim` to also be set (it isn't). The actual
   plain-`StreamingTransformer` branch always computes `dim_feedforward =
   int(hidden_scale * dim)`. Fixed by passing `hidden_scale=6` directly
   (2048*6=12288 exactly) instead of trying to use the yaml's
   `temporal_dim_feedforward` key at all. Same root pattern for the teacher:
   `hidden_scale=4.125` (11264*... solved backward from the teacher's real
   FFN hidden dim 11264, matches moshika-rag's own `config.json` value
   exactly) — teacher's `hidden_scale` must NOT be 4 (`==4*dim` branch, wrong
   formula) despite dim_feedforward looking unused-outside-projected-path;
   worth fixing `student_2b.yaml` itself in a follow-up so this isn't
   rediscovered from scratch.
2. **New bug found in `vendor/moshi_gqa/moshi/models/lm.py`** (flagged per
   directive, not patched in the vendored source): `self.text_linear =
   torch.nn.Linear(dim, text_card+extra_text, bias=bias_proj)` is constructed
   with no `device=`/`dtype=` kwargs, so it silently lands on CPU regardless
   of what `device=` is passed to `LMModel.__init__`. Surfaced as `mat2 is on
   cpu` at the first `text_linear(...)` call. Worked around with an explicit
   `model.to(device)` after construction, not patched in `lm.py`. Same class
   of "looks parameterized, silently wrong at one specific submodule" bug as
   the RoPE and KV-cache-sizing issues already logged above — worth an actual
   fix in `vendor/moshi_gqa` before this becomes a footgun for someone else.
3. The known cuDNN SDPA "no valid execution plans" issue (same one hit in the
   smoke-test build) reproduced here too, and needed the `sdpa_kernel(...)`
   context to wrap BOTH the forward call AND `.backward()` — activation
   checkpointing recomputes the forward pass (including the SDPA call) during
   backward, which happens outside a forward-only context wrap. Missing this
   second wrap crashed the first `.backward()` call, right at the unfreeze
   step, in exactly the same error signature as the forward-only case.

**Result: the centered-cosine trend reproduces the smoke test's validated
curve closely, on the real production path.**

| window | smoke (manual fwd) | production (real LMModel) |
|---|---:|---:|
| frozen (0-39) | 0.0133 | 0.0104 |
| 40-89 | 0.0093 | 0.0077 |
| 90-189 | 0.0082 | 0.0081 |
| 190-289 | 0.0164 | 0.0163 |
| 290-389 | 0.0263 | 0.0249 |
| 390-499 (final) | 0.0363 | 0.0300 |
| full-run slope | 6.98e-5/step | 6.05e-5/step |
| post-warmup slope | 9.63e-5/step | 7.11e-5/step |

Same dip-then-accelerate shape, same order of magnitude, both slopes positive
and accelerating post-warmup. The manual-forward validation transfers to the
real model path — this was a real, open risk going in, not a formality.

**Clean (uncontended, GPU 0 genuinely idle) throughput**: frozen-phase steady
median **11,229 tok/s**, unfrozen (with activation checkpointing) steady
median **5,872 tok/s**. First step of the run took 2.944s (one-time cuDNN
algorithm search / warmup, not representative) — exclude it from any
steady-state throughput reasoning; the naive 500-step average (3,821 tok/s)
is pulled down by this single outlier and by the frozen->unfrozen transition
step, not by anything structural. GPU 1 finished its other workload and was
also idle by the end of this run — a two-GPU DDP validation is newly
possible but was out of scope for this task.

Files: `src/distill_production.py` (new), `logs/distill_stage_a_production.csv`.
Prior smoke-test files (`src/distill.py`, `logs/distill_stage_a_smoke.csv`)
left untouched for reference.

## 2026-08-11 — Stage A cosine artifact chased down and fixed; trend now real

Sequence of diagnostics on the Stage A smoke test's apparent cosine success
(uncentered cosine crossing 0.9 by step 89, reported previously as a clean
pass): the project owner correctly suspected this was too fast to be real
content alignment.

1. **Mean-centered cosine collapsed to ~0.0** at both step 100 and step 200
   (uncentered was 0.887 at both). Decisive baseline: `teacher vs shuffled
   teacher` (completely unrelated batches) already gave uncentered cosine
   0.811 — the trained student was statistically indistinguishable from
   comparing the teacher against random unrelated text once the shared
   bias/DC component was removed. Random-init floor (-0.02/-0.005) confirmed
   the measurement methodology itself was sound.
2. **Four-part pipeline diagnostic ruled out data corruption**: teacher run
   through the trainer's pipeline vs. an independently reimplemented path
   gave cosine=1.0 (no tokenization/pipeline bug); token IDs are the literal
   same tensor on both sides (no separate path to diverge); position indices
   identical by construction. The hypothesized stale-optimizer bug (param
   groups captured at construction time, never updated) was checked directly
   and is ABSENT — `add_param_group` correctly adds all 224/224 body params
   at unfreeze, confirmed via real before/after parameter-value deltas.
   Instead found: the freeze/unfreeze transition (step 40) causes violent
   optimization instability — grad norm 14.9→262.4 in one step, uncentered
   cosine oscillating between +0.84 and -0.65 step to step, `L_ce` spiking
   4→11.6 — from cold Adam state + full 3e-4 LR hitting freshly-unfrozen,
   previously pretrained/transplanted body weights immediately.
3. **Frozen-phase-only centered cosine** (steps 0-39, unmodified code,
   measured before any fix as a free/decisive check): noisy band -0.02 to
   +0.04, ending at 0.0182 — weak but plausibly real, several points 2-4x
   above the established noise floor. Not dead-flat-zero, not a clean 0.1-0.2
   either — genuinely ambiguous on its own, consistent with only
   embeddings/adapter being trainable during this phase (the body, which
   carries almost all the capacity to reshape hidden states, is untouched
   until unfreeze).
4. **Fix**: NOT Adam-state carry-over (considered, then dropped — carrying
   embeddings-only momentum into fresh body params isn't clearly better than
   cold state, and wasn't the actual cause of the spike). Instead: permanent
   two-param-group optimizer from step 0 (`embed` constant 3e-4, `body`
   ramping 0→3e-5 LR linearly over 200 steps starting at unfreeze — inert at
   0.0 while frozen, never resetting embed's Adam state by rebuilding the
   optimizer), `lambda_h` (the hidden-loss weight) ramping 0→1.0 over 150
   steps starting at unfreeze, grad clipping at 1.0 confirmed already
   present.

**Result after the fix, 500-step rerun, centered cosine logged every step**:
unfreeze transition now clean (no spike, `L_ce` stays in a normal 4-5 band
instead of spiking to 11.6). Windowed-mean centered cosine: 0.0133 (frozen)
→ 0.0093 → 0.0082 → 0.0164 → 0.0263 → **0.0363** (final window, steps
390-499). Regression slope small but positive and ACCELERATING (6.98e-5/step
full-run → 9.63e-5/step post-warmup-only) — crosses the project owner's
stated 0.03 trend-pass bar, corroborated independently by `L_ce` stabilizing
at a lower plateau (~3.1-3.2) instead of staying chaotic. **Verdict: PASS**,
judged on trend/slope as specified, not a single-point threshold (two
isolated post-hoc measurements at steps 100/200 had already been shown to be
uninformative about direction).

Files: `src/distill.py` (fixed in place — this is the designated Stage A
trainer, not a vendored dependency), `src/probe_frozen_phase.py` (new,
frozen-phase-only diagnostic), `logs/probe_frozen_phase.csv`,
`logs/distill_stage_a_smoke.csv` (overwritten with the fixed rerun),
`logs/distill_stage_a_fixed_stdout.txt`.

**Still open**: this all happened on the smoke harness's manual forward
passes, not the real `LMModel`/`StreamingTransformer` production path (no
streaming state, no activation checkpointing, no DDP) — that wiring, and a
Stage A rerun through it to confirm the curve reproduces, is still pending a
clean (uncontended) GPU window on LineBreaker, per explicit instruction not
to start expensive runs on a contended box.

> ## ⚠️ HIGHEST-VALUE FINDING OF THE PROJECT SO FAR — RoPE convention mismatch
> **Moshi's native RoPE (`interleaved`: rotates dimension pairs `(2i, 2i+1)`) is
> NOT the same convention Helium-1-2b was trained under (`rotate_half`: rotates
> `(i, i+D/2)`)** — same frequency schedule, different pairing under rotation,
> mathematically inequivalent for any sequence longer than 1 token.
>
> **Failure signature: INVISIBLE at seqlen=1, corrupts every real multi-token
> forward.** Both conventions reduce to the identity rotation at position 0, so
> any single-token / position-0-only smoke test (exactly the kind used
> elsewhere in this project, and exactly what the first-pass GQA "Gate 1"
> MHA-no-op check used) passes cleanly with this bug present. It was only
> caught here because Gate 2 explicitly required a real forward-pass
> comparison against a trusted multi-token reference (HF Helium via
> `verify_transplant.py`'s already-validated pattern) — a value-level check on
> individually-correct transplanted weights would never have found it, since
> every Q/K weight value was numerically exactly right; only their *use* under
> the wrong rotation convention was wrong. Isolated by testing T=1 specifically
> (diff dropped from ~13.7 to 7.6e-06), confirming the bug was 100% RoPE, not a
> weight-transplant error.
>
> **This is exactly the class of bug that survives to production**: it would
> have shipped a model that loads cleanly, runs without error, passes any
> single-token sanity check, and produces silently wrong attention on every
> real (multi-token) inference — no crash, no NaN, just wrong. Fixed via an
> opt-in `rotate_half` convention added to `vendor/moshi_gqa/moshi/modules/rope.py`
> (default stays `"interleaved"`, zero effect on any other checkpoint). See the
> "GQA support added to Moshi attention" entry below for the full gate results.

## 2026-08-10 — Student build (Task 3) and verify_transplant

Built the 2B student from Helium-1-2b's NATIVE architecture (2048d/28L/16q-8kv
GQA/8192mlp/RoPE theta=20000), retargeted from the original wrong 2560/24L
spec after config.json correction. Gating formula verified: dim_feedforward=
12288 (not 8192 directly) correctly triggers the `(2*dim_feedforward)//3`
branch to yield hidden=8192, matching Helium's intermediate_size exactly.

**BLOCKER FOUND (not fixed here): Moshi's StreamingMultiheadAttention has no
GQA support.** `personaplex_repo/moshi/moshi/modules/transformer.py` hardcodes
`out_dim = 3*embed_dim` and splits q/k/v with an EQUAL head count for all
three (grepped whole package for num_kv_heads/GQA: zero hits). Helium's real
8-kv-head/16-q-head weights cannot be loaded into this class as-is. Stored
student_init.safetensors with SEPARATE q_proj/k_proj/v_proj/o_proj tensors per
layer (true GQA shapes: q/o [2048,2048], k/v [1024,2048]) rather than a single
concatenated in_proj_weight. Moshi's attention module needs a small GQA-aware
extension before Stage A training can run against this checkpoint. Flagged
for project owner decision; personaplex_repo left untouched per project rules.

Also found: teacher's (moshika-rag) depformer_in.* is dep_q-indexed (8
entries, 0-7) and depformer_emb.* is (dep_q-1)-indexed (7 entries, 0-6) — NOT
n_q=16-indexed as assumed in the build directive. Only emb.* (temporal-side
audio input embeddings) is n_q=16-indexed. Extraction here is prefix-based
(grabs all matching keys regardless of count) so this didn't block the build,
but the earlier export_bmo_gguf.py range(dep_q)/range(n_q) fix should be
re-checked against this real checkpoint's depformer_emb count of 7, not 8.

**Results:**
- verify_transplant.py: PASS. Max abs logit diff across 32 prompts = 8.607e-05
  (gate: <1e-3, 11.6x margin). Manual Llama-style reference forward (RMSNorm +
  GQA-SDPA with rotate-half RoPE + SwiGLU), NOT Moshi's own module code (see
  GQA blocker above), driven by the transplanted tensors, vs HF
  LlamaForCausalLM(helium-1-2b) directly, both using Helium's own
  tokenizer/embed_tokens/lm_head (isolates body-transplant correctness from
  vocab-transfer correctness, per directive).
- Vocabulary transfer coverage: 31740/31740 = 100.00% (ids 260-31999). Caveat:
  SentencePiece byte-fallback guarantees some Helium-tokenizer match for any
  string, so 100% doesn't distinguish clean semantic matches from degenerate
  byte-level decomposition fallbacks — worth a manual spot-check before
  trusting this blindly for rare/unusual Moshi pieces.
- Ids 0-259 (4 specials + 256 byte-fallback): direct copy, Helium id 106+k ->
  Moshi id 4+k confirmed byte-value-matched (sp.is_byte(106)==True,
  id_to_piece(106)=='<0x00>' ... id_to_piece(361)=='<0xFF>').
- Final student param count: 1,968,332,800 (~1.97B), matches expectation
  exactly. Breakdown: temporal body (28L+out_norm) 1,761,724,416; text_emb+
  text_linear (vocab-transferred) 131,074,048; output adapter (2048->4096,
  Xavier-init) 8,392,704; new audio input embeddings (16 tables, random-init)
  67,141,632.
- Frozen depformer extraction: 144 tensors -> teacher_frozen_depformer.
  safetensors, byte-exact verified (144/144 match source on reload). Teacher
  checkpoint SHA-256: d584e4476b4feff1a0b0b452e9fe14696dd1319b09663997db4ebd4288933058

Files: src/build_student.py, src/verify_transplant.py, configs/student_2b.yaml,
checkpoints/student_init.safetensors, checkpoints/teacher_frozen_depformer.safetensors,
logs/build_student.log, logs/verify_transplant.log

## 2026-08-10 — export_bmo_gguf.py dep_q hardcoding fix, corrected

The Task-5-adjacent fix (KD workspace copy of export_bmo_gguf.py, five
`range(16)` loops originally hardcoding the depformer substep count) had a bug
in its first pass: it bucketed `depformer_in.*` and `depformer_emb.*` under
`n_q` (16) on the assumption that everything except `linears.*` and the
gating/self_attn per-substep tensors scaled with n_q. **Wrong — verified
directly against the real moshika-rag checkpoint:**

```
emb            count = 16   (n_q  — temporal's own per-codebook audio input embeddings, all streams)
linears        count =  8   (dep_q — depformer output heads, one per generated codebook)
depformer_in   count =  8   (dep_q — NOT n_q, despite indexing all input streams' condition path)
depformer_emb  count =  7   (dep_q - 1 — an off-by-one, do not assume this holds for other checkpoints)
```

**Four independent counts. None is derivable from n_q or dep_q by a fixed
formula — each is now detected directly from the checkpoint's own tensor keys**
(`depformer_in_count`, `depformer_emb_count`, `linears_count`, plus the
existing `n_q`/`dep_q` detection). A self-consistency assertion was added
after the export loops: it re-counts each family's actual keys in `state_dict`
post-export and raises `RuntimeError` loudly if the detected count and the
actual count ever disagree, or if a tensor exists just past the detected
boundary (catching exactly the class of silent-truncation bug this fix itself
had in its first pass). File: `vendor/export_bmo_gguf.py`.

## 2026-08-10 — GQA support added to Moshi attention (vendor/moshi_gqa), all 3 gates PASS

Copied `personaplex_repo/moshi/` -> `vendor/moshi_gqa/` (never edited in place).
Minimal approach as directed: asymmetric in_proj split (`embed_dim + 2*kv_dim`
instead of `3*embed_dim`), K/V cached at `num_kv_heads`, `repeat_interleave`d
up to `num_heads` immediately before `F.scaled_dot_product_attention` — no
fused GQA kernel, pure PyTorch broadcast. `num_kv_heads` defaults to `None`
(-> `num_heads`, i.e. plain MHA, byte-identical old code path) so every
existing checkpoint is unaffected unless it opts in.

**KV cache sizing check (the critical item flagged before starting):**
`RingKVCache` was being instantiated with `self.num_heads` in
`_init_streaming_state` (`transformer.py`, was line ~386-389) — confirmed
this WOULD have run correctly and delivered ZERO memory benefit from GQA if
left unfixed (repeat_interleave patches the head-count mismatch at attention
time regardless of how big the cache is). Fixed to size on `self.num_kv_heads`.

**Second bug found only by actually running Gate 2, not by inspection:**
Moshi's native RoPE (`rope.py`, `apply_rope`) uses an INTERLEAVED pairing
convention — rotates dimension pairs `(2i, 2i+1)`. Helium (Llama-family) was
trained under the `rotate_half` convention — rotates `(i, i+D/2)`. Same
frequency schedule, different dimension pairing under rotation — NOT
numerically equivalent for any sequence longer than 1 token (both reduce to
identity at position 0, which is exactly why this wasn't caught by the
original single-token-adjacent smoke testing pattern used elsewhere in this
project — diagnosed here by explicitly testing T=1, where diff dropped from
~13.7 to 7.6e-06, isolating the bug to RoPE before writing any fix). Directly
loading the transplanted Q/K weights into Moshi's attention with its native
RoPE would have silently produced wrong attention for every real multi-token
prompt, despite every individual weight value being numerically correct and
despite Gate 1 (MHA no-op) passing cleanly — this is a shape/gate-level bug
that only a real forward-pass comparison against a trusted reference could
catch, not a value-level one. **Fixed by adding an opt-in `rotate_half`
convention to `rope.py`** (`apply_rope_rotate_half`, new `RotaryEmbedding
convention` param, threaded through `StreamingTransformer` as
`rope_convention`, default `"interleaved"` — unchanged for everyone else).
The frozen depformer is explicitly protected from both `num_kv_heads` and
`rope_convention` overrides in `lm.py` (`kwargs_dep["num_kv_heads"] = None`,
`kwargs_dep["rope_convention"] = "interleaved"`, set unconditionally right
after `kwargs_dep = main_kwargs.copy()`) so it can never inherit either
student-specific setting through the shared kwargs plumbing.

**Gate results:**
- Gate 1 (num_kv_heads==num_heads must be a bit-identical no-op vs original
  unmodified `StreamingMultiheadAttention`): max abs diff = **0.0** (exact).
  PASS (threshold 1e-6).
- Gate 2 (real GQA-extended `StreamingTransformer`, loaded with the actual
  transplanted `student_init.safetensors` body tensors, vs the SAME manual
  reference `verify_transplant.py` already validated to 8.607e-05 against
  real HF Helium): max abs diff = **6.008e-05** across the same 32 prompts.
  PASS (threshold 1e-4). Before the RoPE fix this was 1.37e+01 (FAIL) — the
  fix is what took it from off-by-orders-of-magnitude to gate-passing.
- Gate 3 (actual allocated KV cache bytes, ctx=3000, num_kv_heads=8, BF16):
  measured **344.06 MB** (`2*28*3000*8*128*2` bytes), exact formula match.
  For comparison, the wrongly-sized (num_heads=16) version would have been
  688.13 MB — confirms the cache-sizing fix is what actually delivers the
  saving, not just a config value that looks right on paper.

**All three gates PASS. Stage A is unblocked on the GQA/attention side.**

Files: `vendor/moshi_gqa/` (full copy of `moshi/`, modified:
`moshi/modules/transformer.py`, `moshi/modules/rope.py`, `moshi/models/lm.py`).

## 2026-08-10 — Stage A distillation trainer built, wikitext smoke test run

Built `src/distill.py`. Deliberately implemented as standalone manual forward
passes for BOTH student and teacher (not via `vendor/moshi_gqa`'s
`LMModel`/`StreamingTransformer` classes directly), reusing the exact
reference-forward pattern `verify_transplant.py` already validated to
8.607e-05 against real HF Helium. This keeps the smoke test on only
already-proven numerics. **This is a real gap vs. a production trainer**:
no streaming state, no activation checkpointing, no DDP — those still need
to be wired up against the real `LMModel` before a genuine multi-GPU Stage
B run, this only proves the loss/data/optimizer mechanics and the direction
of the signal.

Corpus: wikitext-2-raw-v1 (10.5MB, 14313 paragraphs) — explicit stand-in,
`~/work/data/` had no Wikipedia/OpenHermes/LibriSpeech as the original brief
assumed (only msrvtt/vatex video-caption sets + a 776GB feature_cache,
deleted this session on explicit instruction).

Two real bugs hit and fixed before the run worked: (1) `nn.Parameter`s built
inside `load_from()` need `.to(device)` applied to the source tensor before
wrapping — the module-level `.to(device)` call happens before parameters
exist and doesn't retroactively catch them. (2) cuDNN's SDPA backend threw
"No valid execution plans built" for this shape/dtype combination under bf16
autocast — forced `FLASH_ATTENTION`/`EFFICIENT_ATTENTION`/`MATH` backends via
`torch.nn.attention.sdpa_kernel`, resolved cleanly.

**Result (300 steps, freeze_body_steps=40 smoke-test override of the real
1000, seq_len=512, batch=2, GPU0 pinned amid heavy external contention):**

| step | phase | L_hidden_cos | cos_sim | L_hidden_mse | L_ce |
|---|---|---:|---:|---:|---:|
| 0 | frozen | 0.994 | 0.006 | 4.273 | 7.694 |
| 9 | frozen | 0.202 | 0.798 | 0.883 | 6.212 |
| 39 | frozen (last) | 0.167 | 0.833 | 0.728 | 4.428 |
| 49 | unfrozen | 0.136 | 0.864 | 0.589 | 6.794 (jump on unfreeze) |
| 89 | unfrozen | 0.098 | 0.902 | 0.421 | 7.029 |
| 165 | unfrozen | 0.076 | 0.924 | 0.329 | 7.063 |
| 299 (last) | unfrozen | 0.097 | 0.903 | 0.422 | 5.948 |

cos_sim crossed the brief's own 0.9 gate ("if not above 0.9 within a few
thousand steps, something is structurally wrong") by **step 89** — under
100 steps, not thousands. Real, fast, correctly-directed signal — the
strongest evidence yet that the transplant + GQA extension + adapter are all
numerically sound together, not just individually gated.

L_ce shows an interesting, worth-watching dynamic: it improves steadily
during the frozen phase (7.69→4.43) then **jumps back up on unfreeze**
(4.43→6.79) and stays noisy in the 5.5-7.0 band for the rest of the smoke
run, not resuming a clean monotonic decline (though this run's LR anneals to
~0 by step 300 via the cosine schedule sized for only 300 steps total, which
would suppress further improvement regardless). Plausible cause: once the
body unfreezes, the hidden-alignment gradient starts pulling body weights in
a direction that's good for cosine similarity but transiently disruptive to
next-token prediction, compounded by resetting optimizer (Adam moment)
state at the freeze/unfreeze transition — a documented smoke-test
simplification, not something a real Stage A run should do (real run should
carry optimizer state across the transition, or use per-group state that
already existed pre-transition).

**Throughput**: frozen phase ~4200-5100 tok/s (step ~0.20-0.24s), unfrozen
~3200-4000 tok/s (step ~0.25-0.32s, more trainable params to backprop
through). Blended average across the full run: 1.896 steps/s, 1942 tok/s.
Both GPUs on this box showed heavy external contention throughout (97-100%
util from other users' processes) — these numbers include that contention,
not a clean/idle-box measurement.

**Stage B wall-clock projection** (order-of-magnitude, explicit assumptions
shown, NOT a confident number): brief's "a few thousand hours" of audio ≈
3000hr × 3600s/hr × 12.5fps ≈ 135M frames; at context=3000 that's 45,000
sequences/epoch; at a conservative batch=4 (longer sequences than this
smoke test's B=2/T=512), ≈11,250 steps for one pass over the data. Per-step
cost scaling from this smoke test's 0.29s (unfrozen, B=2×T=512=1024 tok):
context ratio 3000/512=5.86x if linear-in-T dominates, up to 34.3x if
attention-quadratic-in-T dominates at this length; ×~2x for batch=4 vs 2;
×~1.3-1.5x for the added depformer-forward + 17-stream logit-KD compute
Stage B needs that this smoke test doesn't do at all; ÷~1.8x for 2-GPU DDP
(not a clean 2x, real communication overhead). Combined: **≈2.6s/step
(linear-T case) to ≈15.5s/step (quadratic-T case)** → **one epoch over "a
few thousand hours" ≈ 8-48 hours of wall-clock**, i.e. low-single-digit to
low-double-digit days, not weeks — meaningfully cheaper than the
GPU-weeks fear the original brief opened with, IF this projection holds.
Huge uncertainty: none of Stage B's actual depformer-forward, 17-stream
logit-KD, or audio data-loading code has been built or measured yet — this
is a first-principles estimate from Stage A's text-only numbers, not a
measurement of Stage B itself.

Files: `src/distill.py`, `logs/distill_stage_a_smoke.csv`,
`logs/distill_stage_a_smoke_stdout.txt`, `checkpoints/stage_a_smoke/step_{100,200}.pt`.
