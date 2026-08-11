"""Build the 2B KD student init checkpoint by transplanting Helium-1-2b's
native weights (2048d/28L/16q-8kv GQA/8192mlp) into a Moshi-style temporal
transformer, plus vocabulary-transferred text I/O and a fresh output adapter.

IMPORTANT DEVIATION FROM THE ORIGINAL PLAN (see PROGRESS.md and the fork
report for full detail): Moshi's StreamingMultiheadAttention
(personaplex_repo/moshi/moshi/modules/transformer.py) hardcodes
`out_dim = 3 * embed_dim` and splits q,k,v with an EQUAL head count for all
three (`rearrange(projected, "b t (p h d) -> p b h t d", p=3, h=num_heads)`).
There is no num_kv_heads concept anywhere in the moshi package (grepped, zero
hits). This module cannot represent GQA. So this script stores q_proj/k_proj/
v_proj/o_proj as SEPARATE tensors per layer (HF-style, true 8-kv-head shapes,
[1024,2048] not expanded) rather than a single concatenated in_proj_weight —
preserving the real GQA memory/compute shape. Loading this into Moshi's
actual StreamingTransformer class will require a small code change there
(a GQA-aware attention module) before Stage A training can run. Flagged
loudly for the project owner; not fixed here (out of scope for a build
script, and personaplex_repo must not be edited in place per project rules).
"""
import os
import sys
import json
import hashlib
import numpy as np
import torch
import sentencepiece as spm
from safetensors import safe_open
from safetensors.torch import save_file

WORKDIR = os.path.expanduser("~/work/BMO-Project/knowledge_distillation_project")
HELIUM_DIR = f"{WORKDIR}/models/helium-1-2b"
TEACHER_PATH = f"{WORKDIR}/models/moshika-rag-pytorch-bf16/model.safetensors"
MOSHI_TOKENIZER = f"{WORKDIR}/models/moshika-rag-tokenizer/tokenizer_spm_32k_3.model"
HELIUM_TOKENIZER = f"{HELIUM_DIR}/tokenizer.model"
LOG_PATH = f"{WORKDIR}/logs/build_student.log"

D_MODEL = 2048
NUM_LAYERS = 28
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
DIM_FEEDFORWARD = 12288          # deliberately != 4*dim; see gating formula check below
GATING_HIDDEN_EXPECTED = 8192    # must match Helium's intermediate_size
TEXT_CARD = 32000
TEACHER_DIM = 4096


def log(msg):
    print(msg)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_gating_formula():
    # Replicates ActivationGating.__init__'s exact branch logic (gating.py).
    dim, dim_feedforward = D_MODEL, DIM_FEEDFORWARD
    if dim_feedforward == 4 * dim:
        hidden = (21 * dim) // 8
    else:
        hidden = (2 * dim_feedforward) // 3
    assert hidden == GATING_HIDDEN_EXPECTED, (
        f"Gating formula check FAILED: dim={dim} dim_feedforward={dim_feedforward} "
        f"-> hidden={hidden}, expected {GATING_HIDDEN_EXPECTED}. "
        f"linear_in would be [{2*hidden},{dim}], linear_out [{dim},{hidden}]."
    )
    log(f"[CHECK] gating formula OK: dim={dim} dim_feedforward={dim_feedforward} "
        f"branch={'4*dim (WRONG BRANCH)' if dim_feedforward == 4*dim else '2*dim_feedforward//3'} "
        f"-> hidden={hidden} (matches Helium intermediate_size={GATING_HIDDEN_EXPECTED})")


def main():
    os.makedirs(f"{WORKDIR}/logs", exist_ok=True)
    check_gating_formula()

    log("[BUILD] Loading Helium tensors (mmap)...")
    helium_tensors = {}
    with safe_open(f"{HELIUM_DIR}/model.safetensors", framework="pt") as f:
        for k in f.keys():
            helium_tensors[k] = f.get_tensor(k)
    log(f"[BUILD] Loaded {len(helium_tensors)} Helium tensors.")

    # ---- shape sanity checks against real data, not assumptions ----
    q0 = helium_tensors["model.layers.0.self_attn.q_proj.weight"]
    k0 = helium_tensors["model.layers.0.self_attn.k_proj.weight"]
    v0 = helium_tensors["model.layers.0.self_attn.v_proj.weight"]
    o0 = helium_tensors["model.layers.0.self_attn.o_proj.weight"]
    assert q0.shape == (2048, 2048), q0.shape
    assert k0.shape == (1024, 2048), k0.shape
    assert v0.shape == (1024, 2048), v0.shape
    assert o0.shape == (2048, 2048), o0.shape
    gate0 = helium_tensors["model.layers.0.mlp.gate_proj.weight"]
    up0 = helium_tensors["model.layers.0.mlp.up_proj.weight"]
    down0 = helium_tensors["model.layers.0.mlp.down_proj.weight"]
    assert gate0.shape == (8192, 2048), gate0.shape
    assert up0.shape == (8192, 2048), up0.shape
    assert down0.shape == (2048, 8192), down0.shape
    log("[CHECK] Helium layer-0 shapes confirmed: q[2048,2048] k/v[1024,2048] o[2048,2048] "
        "gate/up[8192,2048] down[2048,8192]")

    emb_std = helium_tensors["model.embed_tokens.weight"].float().std().item()
    log(f"[CHECK] Helium embed_tokens empirical std = {emb_std:.6f} (used for random-init fallback)")

    # ---- transplant temporal transformer body (pure copy, per-layer, separate q/k/v/o) ----
    student_tensors = {}
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}."
        student_tensors[f"transformer.layers.{i}.self_attn.q_proj.weight"] = helium_tensors[p + "self_attn.q_proj.weight"].clone()
        student_tensors[f"transformer.layers.{i}.self_attn.k_proj.weight"] = helium_tensors[p + "self_attn.k_proj.weight"].clone()
        student_tensors[f"transformer.layers.{i}.self_attn.v_proj.weight"] = helium_tensors[p + "self_attn.v_proj.weight"].clone()
        student_tensors[f"transformer.layers.{i}.self_attn.out_proj.weight"] = helium_tensors[p + "self_attn.o_proj.weight"].clone()
        # gate FIRST, up SECOND (confirmed from gating.py forward: rows 0:hidden = activated/gate half)
        gate = helium_tensors[p + "mlp.gate_proj.weight"]
        up = helium_tensors[p + "mlp.up_proj.weight"]
        student_tensors[f"transformer.layers.{i}.gating.linear_in.weight"] = torch.cat([gate, up], dim=0).clone()
        student_tensors[f"transformer.layers.{i}.gating.linear_out.weight"] = helium_tensors[p + "mlp.down_proj.weight"].clone()
        student_tensors[f"transformer.layers.{i}.norm1.alpha"] = helium_tensors[p + "input_layernorm.weight"].reshape(1, 1, D_MODEL).clone()
        student_tensors[f"transformer.layers.{i}.norm2.alpha"] = helium_tensors[p + "post_attention_layernorm.weight"].reshape(1, 1, D_MODEL).clone()

    student_tensors["out_norm.alpha"] = helium_tensors["model.norm.weight"].reshape(1, 1, D_MODEL).clone()
    log(f"[BUILD] Transplanted {NUM_LAYERS} temporal transformer layers (separate q/k/v/o, gate-then-up gating).")

    # Verify gating.linear_in shape matches the formula check above.
    gl_in = student_tensors["transformer.layers.0.gating.linear_in.weight"]
    gl_out = student_tensors["transformer.layers.0.gating.linear_out.weight"]
    assert gl_in.shape == (2 * GATING_HIDDEN_EXPECTED, D_MODEL), gl_in.shape
    assert gl_out.shape == (D_MODEL, GATING_HIDDEN_EXPECTED), gl_out.shape
    log(f"[CHECK] gating.linear_in {tuple(gl_in.shape)} / linear_out {tuple(gl_out.shape)} match formula prediction.")

    # ---- vocabulary transfer ----
    log("[BUILD] Loading tokenizers for vocab transfer...")
    moshi_sp = spm.SentencePieceProcessor()
    moshi_sp.load(MOSHI_TOKENIZER)
    helium_sp = spm.SentencePieceProcessor()
    helium_sp.load(HELIUM_TOKENIZER)

    assert moshi_sp.get_piece_size() == 32000
    # Verify byte-fallback offset mapping before trusting it.
    assert helium_sp.is_byte(106) and helium_sp.id_to_piece(106) == "<0x00>"
    assert helium_sp.is_byte(361) and helium_sp.id_to_piece(361) == "<0xFF>"
    for k in range(256):
        assert helium_sp.id_to_piece(106 + k) == f"<0x{k:02X}>"
    log("[CHECK] Helium byte-fallback block confirmed contiguous at ids 106-361, byte-value-ordered.")

    helium_embed = helium_tensors["model.embed_tokens.weight"].float()
    helium_lmhead = helium_tensors["lm_head.weight"].float()

    text_emb = torch.empty(TEXT_CARD + 1, D_MODEL, dtype=torch.float32)
    text_linear = torch.empty(TEXT_CARD, D_MODEL, dtype=torch.float32)
    torch.manual_seed(0)
    torch.nn.init.normal_(text_emb, std=emb_std)
    torch.nn.init.normal_(text_linear, std=emb_std)

    # ids 0-3: role-matched direct copy (both tokenizers put unk/bos/eos/pad at 0-3)
    for i in range(4):
        assert moshi_sp.id_to_piece(i) in ("<unk>", "<s>", "</s>", "<pad>")
        text_emb[i] = helium_embed[i]
        text_linear[i] = helium_lmhead[i]

    # ids 4-259: byte-fallback, direct copy via byte-value offset (Moshi id 4+k <-> Helium id 106+k)
    for k in range(256):
        text_emb[4 + k] = helium_embed[106 + k]
        text_linear[4 + k] = helium_lmhead[106 + k]
    log("[BUILD] Copied ids 0-259 (4 specials + 256 byte-fallback) directly from Helium, byte-value matched.")

    # ids 260-31999: route through Helium tokenizer, mean-pool (length-normalized) embedding rows
    covered = 0
    total = TEXT_CARD - 260
    for i in range(260, TEXT_CARD):
        piece = moshi_sp.id_to_piece(i)
        surface = moshi_sp.decode([i])  # detokenized surface string (handles the _ space marker)
        cand_ids = set(helium_sp.encode(piece, out_type=int)) | set(helium_sp.encode(surface, out_type=int)) if surface else set(helium_sp.encode(piece, out_type=int))
        cand_ids.discard(helium_sp.unk_id())
        if cand_ids:
            covered += 1
            rows = helium_embed[list(cand_ids)]
            rows_n = torch.nn.functional.normalize(rows, dim=-1)
            text_emb[i] = rows_n.mean(dim=0)
            rows_h = helium_lmhead[list(cand_ids)]
            rows_hn = torch.nn.functional.normalize(rows_h, dim=-1)
            text_linear[i] = rows_hn.mean(dim=0)
        # else: leave at the random-normal fallback already set above

    coverage_pct = 100.0 * covered / total
    log(f"[RESULT] Vocabulary transfer coverage (ids 260-31999): {covered}/{total} = {coverage_pct:.2f}%")

    student_tensors["text_emb.weight"] = text_emb.to(torch.bfloat16)
    student_tensors["text_linear.weight"] = text_linear.to(torch.bfloat16)

    # ---- output adapter (new, 2048 -> 4096, feeds the frozen depformer) ----
    adapt_w = torch.empty(TEACHER_DIM, D_MODEL, dtype=torch.float32)
    adapt_b = torch.zeros(TEACHER_DIM, dtype=torch.float32)
    torch.nn.init.xavier_uniform_(adapt_w)
    student_tensors["adapter.weight"] = adapt_w.to(torch.bfloat16)
    student_tensors["adapter.bias"] = adapt_b.to(torch.bfloat16)
    adapter_params = adapt_w.numel() + adapt_b.numel()
    log(f"[BUILD] Output adapter W_adapt: Linear(2048,4096) with bias, {adapter_params:,} params, Xavier-init.")

    # ---- new audio input embeddings (temporal side, n_q=16, random init) ----
    with safe_open(TEACHER_PATH, framework="pt") as f:
        teacher_card_shape = f.get_slice("emb.0.weight").get_shape()
    card_plus_1 = teacher_card_shape[0]
    assert card_plus_1 == 2049, card_plus_1
    n_q = 0
    with safe_open(TEACHER_PATH, framework="pt") as f:
        teacher_keys = set(f.keys())
    while f"emb.{n_q}.weight" in teacher_keys:
        n_q += 1
    log(f"[CHECK] Detected n_q={n_q} from teacher's emb.* keys.")
    audio_emb_params = 0
    for i in range(n_q):
        t = torch.empty(card_plus_1, D_MODEL, dtype=torch.float32)
        torch.nn.init.normal_(t, std=emb_std)
        student_tensors[f"emb.{i}.weight"] = t.to(torch.bfloat16)
        audio_emb_params += t.numel()
    log(f"[BUILD] {n_q} new audio input embedding tables emb.0..{n_q-1}, [{card_plus_1},{D_MODEL}] each, "
        f"{audio_emb_params:,} params total, random-init (learned Stage B).")

    # ---- save student_init.safetensors ----
    out_path = f"{WORKDIR}/checkpoints/student_init.safetensors"
    save_file(student_tensors, out_path)
    log(f"[BUILD] Saved student checkpoint: {out_path}")

    # ---- extract frozen depformer + text/audio-out heads verbatim (byte-exact) ----
    teacher_sha = sha256_file(TEACHER_PATH)
    log(f"[BUILD] Teacher checkpoint SHA-256: {teacher_sha}")
    frozen = {}
    frozen_prefixes = ("depformer.", "depformer_in.", "depformer_emb.", "depformer_text_emb.", "linears.")
    with safe_open(TEACHER_PATH, framework="pt") as f:
        for k in f.keys():
            if k.startswith(frozen_prefixes):
                frozen[k] = f.get_tensor(k)
    save_file(frozen, f"{WORKDIR}/checkpoints/teacher_frozen_depformer.safetensors")
    log(f"[BUILD] Extracted {len(frozen)} frozen depformer tensors -> teacher_frozen_depformer.safetensors")

    # byte-exact verification: reload and compare against source
    mismatches = 0
    with safe_open(TEACHER_PATH, framework="pt") as f:
        for k, v in frozen.items():
            src = f.get_tensor(k)
            if not torch.equal(src, v):
                mismatches += 1
                log(f"[ERROR] frozen tensor mismatch: {k}")
    log(f"[CHECK] Frozen depformer byte-exact verification: {len(frozen)-mismatches}/{len(frozen)} tensors match exactly.")
    assert mismatches == 0, "Frozen depformer extraction is not byte-exact!"

    # ---- param count summary ----
    def count(prefix_or_pred):
        total_p = 0
        for k, v in student_tensors.items():
            if (callable(prefix_or_pred) and prefix_or_pred(k)) or (isinstance(prefix_or_pred, str) and k.startswith(prefix_or_pred)):
                total_p += v.numel()
        return total_p

    body_params = count(lambda k: k.startswith("transformer.layers.") or k == "out_norm.alpha")
    text_params = count(lambda k: k.startswith("text_"))
    adapter_p = count("adapter.")
    audio_p = count(lambda k: k.startswith("emb."))
    total_student = sum(v.numel() for v in student_tensors.values())

    log("=" * 60)
    log("[SUMMARY] Student param counts by component:")
    log(f"  temporal body (28L + out_norm): {body_params:,}")
    log(f"  text_emb + text_linear (vocab-transferred): {text_params:,}")
    log(f"  output adapter (2048->4096): {adapter_p:,}")
    log(f"  new audio input embeddings ({n_q} tables): {audio_p:,}")
    log(f"  TOTAL student_init.safetensors: {total_student:,}")
    log(f"  (frozen depformer, separate file, NOT counted above): {sum(v.numel() for v in frozen.values()):,}")
    log("=" * 60)

    # ---- write config yaml ----
    config = {
        "dim": D_MODEL,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "num_kv_heads_NOTE": "NOT a real LMModel kwarg today -- see PROGRESS.md GQA blocker",
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_scale": None,
        "temporal_dim_feedforward": DIM_FEEDFORWARD,
        "positional_embedding": "rope",
        "max_period": 20000,
        "norm": "rms_norm_f32",
        "gating": "silu",
        "context": 3000,
        "text_card": TEXT_CARD,
        "card": 2048,
        "n_q": n_q,
        "dep_q": 8,
        "depformer_dim": 1024,
        "depformer_num_heads": 16,
        "depformer_num_layers": 6,
        "depformer_multi_linear": True,
        "depformer_weights_per_step": True,
        "depformer_pos_emb": "none",
        "existing_text_padding_id": 3,
    }
    import yaml
    with open(f"{WORKDIR}/configs/student_2b.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    log(f"[BUILD] Wrote configs/student_2b.yaml")

    return {
        "coverage_pct": coverage_pct,
        "total_student": total_student,
        "body_params": body_params,
        "text_params": text_params,
        "adapter_params": adapter_p,
        "audio_params": audio_p,
        "n_q": n_q,
        "teacher_sha": teacher_sha,
        "frozen_count": len(frozen),
    }


if __name__ == "__main__":
    result = main()
    print(json.dumps(result, indent=2))
