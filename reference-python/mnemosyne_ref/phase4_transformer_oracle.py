"""Phase 4 deterministic PyTorch reference oracle for Llama and Qwen2 tiny Transformers.

Generates and verifies `tests/fixtures/phase4_tiny_transformer_oracle.json` covering:
- `llama_tiny`: 2 layers, hidden=64, intermediate=176, 4 Q heads, 2 KV heads, head_dim=16,
  vocab=128, tie_word_embeddings=True, attention_bias=False, rope_theta=100000.0
- `qwen2_tiny`: 2 layers, hidden=64, intermediate=176, 4 Q heads, 2 KV heads, head_dim=16,
  vocab=128, tie_word_embeddings=False, attention_bias=True, rope_theta=1000000.0
Records embed_out, layer_0_out, layer_1_out, final_norm_out, prefill logits [1, 5, 128],
and 4 greedy autoregressive decode step logits [128] + token IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "phase4_tiny_transformer_oracle.json"


def rmsnorm_torch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * w


def apply_rope_split_half(x: torch.Tensor, past_len: int, theta: float) -> torch.Tensor:
    b, h, s, d = x.shape
    half = d // 2
    j = torch.arange(half, dtype=torch.float64)
    inv_freq = float(theta) ** (-2.0 * j / float(d))
    pos = torch.arange(past_len, past_len + s, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles).to(torch.float32).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(angles).to(torch.float32).unsqueeze(0).unsqueeze(0)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def make_causal_mask(q_len: int, kv_len: int, past_len: int) -> torch.Tensor:
    rows = []
    for q in range(q_len):
        allowed = past_len + q
        rows.append([0.0 if k <= allowed else float("-inf") for k in range(kv_len)])
    return torch.tensor(rows, dtype=torch.float32).reshape(1, 1, q_len, kv_len)


def round_list(t: torch.Tensor) -> list[float]:
    return [float(x) for x in t.contiguous().reshape(-1).tolist()]


def gen_weight(shape: tuple[int, ...], std: float = 0.08) -> torch.Tensor:
    w = torch.randn(shape, dtype=torch.float32) * std
    return torch.tensor([round(float(x), 5) for x in w.reshape(-1).tolist()], dtype=torch.float32).reshape(shape)


def gen_norm_weight(dim: int) -> torch.Tensor:
    w = 1.0 + torch.randn(dim, dtype=torch.float32) * 0.05
    return torch.tensor([round(float(x), 5) for x in w.tolist()], dtype=torch.float32)


def run_model_case(
    name: str,
    arch: str,
    tie_word_embeddings: bool,
    attention_bias: bool,
    rms_norm_eps: float,
    rope_theta: float,
) -> dict[str, Any]:
    vocab_size = 128
    hidden_size = 64
    intermediate_size = 176
    num_layers = 2
    n_heads = 4
    n_kv_heads = 2
    head_dim = 16

    embed_w = gen_weight((vocab_size, hidden_size), 0.1)
    norm_w = gen_norm_weight(hidden_size)
    lm_head_w = embed_w if tie_word_embeddings else gen_weight((vocab_size, hidden_size), 0.1)

    layers_w = []
    for _ in range(num_layers):
        layer_dict: dict[str, Any] = {
            "input_layernorm": gen_norm_weight(hidden_size),
            "post_attention_layernorm": gen_norm_weight(hidden_size),
            "q_proj_w": gen_weight((n_heads * head_dim, hidden_size)),
            "k_proj_w": gen_weight((n_kv_heads * head_dim, hidden_size)),
            "v_proj_w": gen_weight((n_kv_heads * head_dim, hidden_size)),
            "o_proj_w": gen_weight((hidden_size, n_heads * head_dim)),
            "gate_proj_w": gen_weight((intermediate_size, hidden_size)),
            "up_proj_w": gen_weight((intermediate_size, hidden_size)),
            "down_proj_w": gen_weight((hidden_size, intermediate_size)),
        }
        if attention_bias:
            layer_dict["q_proj_b"] = gen_weight((n_heads * head_dim,), 0.05)
            layer_dict["k_proj_b"] = gen_weight((n_kv_heads * head_dim,), 0.05)
            layer_dict["v_proj_b"] = gen_weight((n_kv_heads * head_dim,), 0.05)
        else:
            layer_dict["q_proj_b"] = None
            layer_dict["k_proj_b"] = None
            layer_dict["v_proj_b"] = None
        layers_w.append(layer_dict)

    def forward_pass(tokens: list[int], kv_state: list[tuple[torch.Tensor | None, torch.Tensor | None]], record: bool):
        ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
        x = F.embedding(ids, embed_w)
        embed_out = round_list(x) if record else None
        layer_outs = []
        s = len(tokens)

        for idx, lw in enumerate(layers_w):
            h_norm = rmsnorm_torch(x, lw["input_layernorm"], rms_norm_eps)
            q = F.linear(h_norm, lw["q_proj_w"], lw["q_proj_b"]).reshape(1, s, n_heads, head_dim).transpose(1, 2)
            k = F.linear(h_norm, lw["k_proj_w"], lw["k_proj_b"]).reshape(1, s, n_kv_heads, head_dim).transpose(1, 2)
            v = F.linear(h_norm, lw["v_proj_w"], lw["v_proj_b"]).reshape(1, s, n_kv_heads, head_dim).transpose(1, 2)

            k_prev, v_prev = kv_state[idx]
            past_len = 0 if k_prev is None else k_prev.shape[2]
            q = apply_rope_split_half(q, past_len, rope_theta)
            k = apply_rope_split_half(k, past_len, rope_theta)

            if k_prev is not None:
                k_all = torch.cat([k_prev, k], dim=2)
                v_all = torch.cat([v_prev, v], dim=2)
            else:
                k_all, v_all = k, v
            kv_state[idx] = (k_all, v_all)

            mask = make_causal_mask(s, k_all.shape[2], past_len)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, enable_gqa=True)
            attn_flat = attn.transpose(1, 2).contiguous().reshape(1, s, n_heads * head_dim)
            x = x + F.linear(attn_flat, lw["o_proj_w"])

            h_post = rmsnorm_torch(x, lw["post_attention_layernorm"], rms_norm_eps)
            mlp = F.linear(F.silu(F.linear(h_post, lw["gate_proj_w"])) * F.linear(h_post, lw["up_proj_w"]), lw["down_proj_w"])
            x = x + mlp
            if record:
                layer_outs.append(round_list(x))

        final_norm = rmsnorm_torch(x, norm_w, rms_norm_eps)
        logits = F.linear(final_norm, lm_head_w)
        return logits, embed_out, layer_outs, (round_list(final_norm) if record else None)

    prompt = [5, 17, 42, 99, 12]
    kv_state: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None) for _ in range(num_layers)]
    prefill_logits, embed_out, layer_outs, final_norm_out = forward_pass(prompt, kv_state, record=True)

    decode_steps = []
    next_tok = int(torch.argmax(prefill_logits[0, -1]).item())
    for _ in range(4):
        step_logits, _, _, _ = forward_pass([next_tok], kv_state, record=False)
        next_tok = int(torch.argmax(step_logits[0, -1]).item())
        decode_steps.append(
            {
                "input_token": int(decode_steps[-1]["next_token"] if decode_steps else torch.argmax(prefill_logits[0, -1]).item()),
                "logits": round_list(step_logits[0, -1]),
                "next_token": next_tok,
            }
        )

    serialized_layers = []
    for lw in layers_w:
        serialized_layers.append(
            {
                k: (round_list(v) if v is not None else None)
                for k, v in lw.items()
            }
        )

    return {
        "name": name,
        "config": {
            "architecture": arch,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": rms_norm_eps,
            "rope_theta": rope_theta,
            "max_position_embeddings": 64,
            "tie_word_embeddings": tie_word_embeddings,
            "attention_bias": attention_bias,
        },
        "weights": {
            "embed_tokens": round_list(embed_w),
            "norm": round_list(norm_w),
            "lm_head": None if tie_word_embeddings else round_list(lm_head_w),
            "layers": serialized_layers,
        },
        "prompt": prompt,
        "trace": {
            "embed_out": embed_out,
            "layer_outputs": layer_outs,
            "final_norm_out": final_norm_out,
        },
        "prefill_logits": round_list(prefill_logits),
        "decode_steps": decode_steps,
    }


def generate_fixture() -> dict[str, Any]:
    torch.manual_seed(20261211)
    torch.use_deterministic_algorithms(True)
    return {
        "schema_version": "0.1.0",
        "phase": "Phase 4",
        "pytorch_version": torch.__version__,
        "models": [
            run_model_case("llama_tiny", "llama", True, False, 1e-5, 100_000.0),
            run_model_case("qwen2_tiny", "qwen2", False, True, 1e-6, 1_000_000.0),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    generated = generate_fixture()
    if args.write:
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        args.fixture.write_text(json.dumps(generated, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(generated['models'])} tiny Transformer cases to {args.fixture}")
    if args.check or not args.write:
        existing = json.loads(args.fixture.read_text(encoding="utf-8"))
        if existing != generated:
            raise SystemExit(f"Fixture mismatch for {args.fixture}; re-run with --write")
        print(
            f"PASS: PyTorch {torch.__version__} verified all {len(generated['models'])} tiny Transformer cases in {args.fixture.name}."
        )


if __name__ == "__main__":
    main()
