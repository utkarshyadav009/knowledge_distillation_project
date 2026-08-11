"""Verify the temporal-body weight transplant (build_student.py) is correct.

Cannot bolt the transplanted weights into Moshi's own StreamingTransformer /
StreamingMultiheadAttention, because that class structurally has no GQA
support (see build_student.py's module docstring). Instead this implements a
minimal, standard Llama-style reference forward (RMSNorm -> GQA attention
with rotate-half RoPE -> SwiGLU MLP, pre-norm residual, both norms) driven
directly by the SAME transplanted tensors saved in student_init.safetensors,
and compares its output logits against HF's own LlamaForCausalLM(helium-1-2b)
forward pass on identical input. This isolates "did the raw weight values
get transplanted correctly" (what we can and must verify now) from "does
Moshi's own module code produce identical numerics" (moot until Moshi grows
GQA support).

Uses Helium's OWN tokenizer/embed_tokens/lm_head for both sides (not the
vocab-transferred text_emb/text_linear) to isolate body-transplant
correctness from vocab-transfer correctness, per the build directive.
"""
import os
import json
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

WORKDIR = os.path.expanduser("~/work/BMO-Project/knowledge_distillation_project")
HELIUM_DIR = f"{WORKDIR}/models/helium-1-2b"
STUDENT_CKPT = f"{WORKDIR}/checkpoints/student_init.safetensors"

D_MODEL = 2048
NUM_LAYERS = 28
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
ROPE_THETA = 20000.0
RMS_EPS = 1e-8

PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In 2026, artificial intelligence continued to reshape industries worldwide.",
    "Paris is the capital of France, known for its art and culture.",
    "def fibonacci(n):\n    if n <= 1:\n        return n",
    "The stock market experienced significant volatility this quarter.",
    "Water boils at 100 degrees Celsius at sea level.",
    "She walked slowly through the quiet, moonlit garden.",
    "The committee will reconvene next Tuesday to finalize the budget.",
    "Quantum computing promises to revolutionize cryptography.",
    "He picked up the phone and dialed the number twice.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Historians continue to debate the causes of the empire's decline.",
    "The mountain trail was steep but rewarded hikers with a stunning view.",
    "Our quarterly earnings exceeded analyst expectations by a wide margin.",
    "The orchestra performed a moving rendition of the symphony.",
    "Machine learning models require large amounts of training data.",
    "The old lighthouse has stood on that cliff for over a century.",
    "Please submit your application before the end of the month.",
    "The chemical reaction released a burst of blue light.",
    "Children laughed and played in the park all afternoon.",
    "The negotiations lasted well into the night without resolution.",
    "A gentle breeze carried the scent of pine through the forest.",
    "The new policy will take effect starting next fiscal year.",
    "Scientists discovered a new species of beetle in the rainforest.",
    "The train departed the station exactly on schedule.",
    "Her novel explores themes of identity and belonging.",
    "The engineers tested the bridge's structural integrity twice.",
    "A sudden storm forced the sailors to return to port.",
    "The museum's new exhibit features Renaissance-era paintings.",
    "Local farmers reported a strong harvest this autumn.",
    "The debate over renewable energy policy intensified this year.",
    "He solved the puzzle in under three minutes, a new record.",
]
assert len(PROMPTS) == 32


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, position_ids, theta=ROPE_THETA, head_dim=HEAD_DIM):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.einsum("i,j->ij", position_ids.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out, k_out


def rms_norm(x, alpha_flat, eps=RMS_EPS):
    var = eps + x.pow(2).mean(-1, keepdim=True)
    return x * alpha_flat * torch.rsqrt(var)


def reference_forward(tensors, input_ids, helium_embed, helium_lmhead):
    B, T = input_ids.shape
    x = helium_embed[input_ids].float()  # [B,T,D]
    position_ids = torch.arange(T)

    for i in range(NUM_LAYERS):
        p = f"transformer.layers.{i}."
        norm1 = tensors[p + "norm1.alpha"].float().reshape(-1)
        norm2 = tensors[p + "norm2.alpha"].float().reshape(-1)
        wq = tensors[p + "self_attn.q_proj.weight"].float()
        wk = tensors[p + "self_attn.k_proj.weight"].float()
        wv = tensors[p + "self_attn.v_proj.weight"].float()
        wo = tensors[p + "self_attn.out_proj.weight"].float()
        w_gate_up = tensors[p + "gating.linear_in.weight"].float()
        w_down = tensors[p + "gating.linear_out.weight"].float()

        residual = x
        h = rms_norm(x, norm1)
        q = F.linear(h, wq).view(B, T, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        k = F.linear(h, wk).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = F.linear(h, wv).view(B, T, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
        q, k = apply_rope(q, k, position_ids)
        # GQA: repeat each of the 8 kv heads 2x to match 16 query heads
        rep = NUM_HEADS // NUM_KV_HEADS
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D_MODEL)
        attn_out = F.linear(attn_out, wo)
        x = residual + attn_out

        residual = x
        h = rms_norm(x, norm2)
        gate_up = F.linear(h, w_gate_up)
        hidden = gate_up.shape[-1] // 2
        gate, up = gate_up[..., :hidden], gate_up[..., hidden:]
        mlp_out = F.linear(F.silu(gate) * up, w_down)
        x = residual + mlp_out

    out_norm = tensors["out_norm.alpha"].float().reshape(-1)
    x = rms_norm(x, out_norm)
    logits = F.linear(x, helium_lmhead.float())
    return logits


def main():
    tensors = {}
    with safe_open(STUDENT_CKPT, framework="pt") as f:
        for k in f.keys():
            if k.startswith("transformer.layers.") or k == "out_norm.alpha":
                tensors[k] = f.get_tensor(k)
    print(f"[VERIFY] Loaded {len(tensors)} transplanted body tensors.")

    tok = AutoTokenizer.from_pretrained(HELIUM_DIR)
    hf_model = AutoModelForCausalLM.from_pretrained(HELIUM_DIR, torch_dtype=torch.float32)
    hf_model.eval()

    helium_embed = hf_model.model.embed_tokens.weight.detach()
    helium_lmhead = hf_model.lm_head.weight.detach()

    max_diffs = []
    per_prompt = []
    with torch.no_grad():
        for prompt in PROMPTS:
            ids = tok(prompt, return_tensors="pt").input_ids
            hf_out = hf_model(ids).logits.float()
            ref_out = reference_forward(tensors, ids, helium_embed, helium_lmhead)
            diff = (hf_out - ref_out).abs().max().item()
            max_diffs.append(diff)
            per_prompt.append((prompt[:40], diff))
            print(f"[VERIFY] max_abs_diff={diff:.3e}  prompt={prompt[:50]!r}")

    overall_max = max(max_diffs)
    print(f"\n[RESULT] Overall max abs logit diff across 32 prompts: {overall_max:.6e}")
    passed = overall_max < 1e-3
    print(f"[RESULT] Gate (<1e-3): {'PASS' if passed else 'FAIL'}")

    if not passed:
        worst = sorted(per_prompt, key=lambda x: -x[1])[:5]
        print("[RESULT] Worst 5 prompts:")
        for p, d in worst:
            print(f"  {d:.3e}  {p!r}")

    with open(f"{WORKDIR}/logs/verify_transplant.log", "w") as f:
        json.dump({"overall_max_diff": overall_max, "passed": passed, "per_prompt": per_prompt}, f, indent=2)

    return overall_max, passed


if __name__ == "__main__":
    main()
