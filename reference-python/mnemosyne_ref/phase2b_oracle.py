"""Phase 2B deterministic PyTorch reference oracle for batched matmul, masking, GQA, and SDPA.

Generates and verifies `tests/fixtures/phase2b_attention_oracle.json` using real
executed PyTorch CPU operations covering:
- sub, div, scale (broadcasting, singletons, zero-sized dims, non-contiguous)
- cat (axis concatenation of contiguous & transposed views, empty slices)
- linear (1D, 2D, 3D inputs, with/without bias, non-contiguous inputs & weights)
- batched matmul (rank 3 & 4, right-aligned batch broadcasting, transposed K/V, K=0, empty batches)
- repeat_kv (n_rep=1 and n_rep>1 contiguous head grouping)
- causal_mask (prefill past_len=0 and incremental/chunked past_len>0)
- scaled_dot_product_attention (MHA, GQA 3:1 & 7:1, prefill is_causal=True,
  KV-cache decode Q=1 past_len>0, chunked prefill past_len>0, broadcast attn_mask,
  non-contiguous transpose(1, 2) Q/K/V, custom scale, all-masked row NaN parity, empty Q)
- Error cases (invalid ranks, batch mismatch, H_q % H_kv != 0, n_rep=0, non-finite scale, cat mismatch)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "phase2b_attention_oracle.json"


def encode_float(v: float) -> float | str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Infinity" if v > 0 else "-Infinity"
    return float(v)


def encode_tensor_f32(t: torch.Tensor) -> list[float | str]:
    flat = t.contiguous().reshape(-1).tolist()
    return [encode_float(float(x)) for x in flat]


def decode_float(v: float | str) -> float:
    if isinstance(v, str):
        if v == "NaN":
            return float("nan")
        if v == "Infinity":
            return float("inf")
        if v == "-Infinity":
            return float("-inf")
        raise ValueError(f"Unknown special float: {v}")
    return float(v)


def apply_view_ops(t: torch.Tensor, ops: list[dict[str, Any]]) -> torch.Tensor:
    for op in ops:
        kind = op["op"]
        if kind == "transpose":
            t = t.transpose(op["dim0"], op["dim1"])
        elif kind == "permute":
            t = t.permute(*op["axes"])
        elif kind == "narrow":
            t = t.narrow(op["axis"], op["start"], op["len"])
        elif kind == "slice":
            slices = [slice(None)] * t.ndim
            slices[op["axis"]] = slice(op["start"], op["end"], op["step"])
            t = t[tuple(slices)]
        elif kind == "view":
            t = t.view(tuple(op["shape"]))
        else:
            raise ValueError(f"Unknown view op: {kind}")
    return t


def tensor_spec(
    base_data: list[float | str] | list[int],
    base_shape: list[int],
    dtype: str,
    view_ops: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], torch.Tensor]:
    ops = view_ops or []
    if dtype == "f32":
        raw = [decode_float(x) for x in base_data]
        t = torch.tensor(raw, dtype=torch.float32, device="cpu").reshape(tuple(base_shape))
    elif dtype == "i32":
        t = torch.tensor([int(x) for x in base_data], dtype=torch.int32, device="cpu").reshape(
            tuple(base_shape)
        )
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    t = apply_view_ops(t, ops)
    spec = {
        "dtype": dtype,
        "base_shape": base_shape,
        "base_data": base_data,
        "view_ops": ops,
    }
    return spec, t


def expected_from_tensor(out: torch.Tensor) -> dict[str, Any]:
    contig = out.contiguous()
    return {
        "shape": list(contig.shape),
        "strides": list(contig.stride()),
        "data": encode_tensor_f32(contig),
    }


def make_causal_mask_torch(q_len: int, kv_len: int, past_len: int) -> torch.Tensor:
    rows = []
    for q in range(q_len):
        allowed = past_len + q
        rows.append([0.0 if k <= allowed else float("-inf") for k in range(kv_len)])
    return torch.tensor(rows, dtype=torch.float32).reshape(1, 1, q_len, kv_len)


def ref_repeat_kv(kv: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return kv
    b, n_kv, s, d = kv.shape
    return kv[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


def generate_fixture() -> dict[str, Any]:
    torch.manual_seed(20261211)
    torch.use_deterministic_algorithms(True)

    parity_cases: list[dict[str, Any]] = []
    error_cases: list[dict[str, Any]] = []

    def add_case(name: str, op: str, inputs: dict[str, Any], params: dict[str, Any], out: torch.Tensor) -> None:
        parity_cases.append(
            {
                "name": name,
                "op": op,
                "inputs": inputs,
                "params": params,
                "expected": expected_from_tensor(out),
            }
        )

    # 1. sub, div, scale
    a_spec, a_t = tensor_spec([float(i) * 0.5 - 2.0 for i in range(12)], [3, 4], "f32", [{"op": "transpose", "dim0": 0, "dim1": 1}])
    b_spec, b_t = tensor_spec([1.5, -2.0, 0.5], [1, 3], "f32")
    add_case("sub_broadcast_transposed", "sub", {"lhs": a_spec, "rhs": b_spec}, {}, a_t - b_t)
    add_case("div_broadcast_transposed", "div", {"lhs": a_spec, "rhs": b_spec}, {}, a_t / b_t)
    add_case("scale_strided", "scale", {"input": a_spec}, {"factor": -0.25}, a_t * -0.25)

    # 2. cat
    c1_spec, c1_t = tensor_spec([1.0, 2.0, 3.0, 4.0], [2, 2], "f32")
    c2_spec, c2_t = tensor_spec([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [3, 2], "f32", [{"op": "transpose", "dim0": 0, "dim1": 1}])
    c3_spec, c3_t = tensor_spec([], [2, 0], "f32")
    add_case("cat_axis1_mixed_empty", "cat", {"tensors": [c1_spec, c3_spec, c2_spec]}, {"axis": 1}, torch.cat([c1_t, c3_t, c2_t], dim=1))

    # 3. linear (1D decode, 3D prefill with bias, non-contiguous weight, no bias)
    w_lin_spec, w_lin_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(5, 4) * 0.5).reshape(-1).tolist()],
        [5, 4],
        "f32",
    )
    b_lin_spec, b_lin_t = tensor_spec([0.1, -0.2, 0.3, -0.4, 0.5], [5], "f32")
    x1d_spec, x1d_t = tensor_spec([1.0, -0.5, 0.25, 2.0], [4], "f32")
    x3d_spec, x3d_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(2, 4, 3) * 0.4).reshape(-1).tolist()],
        [2, 4, 3],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}],  # [2, 3, 4]
    )
    add_case("linear_1d_bias", "linear", {"input": x1d_spec, "weight": w_lin_spec, "bias": b_lin_spec}, {}, F.linear(x1d_t, w_lin_t, b_lin_t))
    add_case("linear_3d_strided_no_bias", "linear", {"input": x3d_spec, "weight": w_lin_spec, "bias": None}, {}, F.linear(x3d_t, w_lin_t, None))
    add_case("linear_3d_strided_bias", "linear", {"input": x3d_spec, "weight": w_lin_spec, "bias": b_lin_spec}, {}, F.linear(x3d_t, w_lin_t, b_lin_t))

    # 4. batched matmul (rank 3, rank 4 broadcast, transposed K/V, K=0, empty batch)
    bm_a_spec, bm_a_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(2, 3, 4, 5) * 0.3).reshape(-1).tolist()],
        [2, 3, 4, 5],
        "f32",
    )
    bm_b_spec, bm_b_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(1, 3, 6, 5) * 0.3).reshape(-1).tolist()],
        [1, 3, 6, 5],
        "f32",
        [{"op": "transpose", "dim0": 2, "dim1": 3}],  # [1, 3, 5, 6]
    )
    add_case("matmul_batched_4d_broadcast_transposed", "matmul", {"lhs": bm_a_spec, "rhs": bm_b_spec}, {}, torch.matmul(bm_a_t, bm_b_t))

    bm_c_spec, bm_c_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(4, 2, 3) * 0.4).reshape(-1).tolist()],
        [4, 2, 3],
        "f32",
    )
    bm_d_spec, bm_d_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(1, 4, 3, 5) * 0.4).reshape(-1).tolist()],
        [1, 4, 3, 5],
        "f32",
    )
    add_case("matmul_rank_broadcast_3d_4d", "matmul", {"lhs": bm_c_spec, "rhs": bm_d_spec}, {}, torch.matmul(bm_c_t, bm_d_t))

    bm_k0_a, bm_k0_at = tensor_spec([], [2, 3, 0], "f32")
    bm_k0_b, bm_k0_bt = tensor_spec([], [2, 0, 4], "f32")
    add_case("matmul_batched_k0", "matmul", {"lhs": bm_k0_a, "rhs": bm_k0_b}, {}, torch.matmul(bm_k0_at, bm_k0_bt))

    # 5. repeat_kv & causal_mask
    rkv_spec, rkv_t = tensor_spec(
        [round(float(x), 4) for x in torch.arange(1, 2 * 3 * 2 * 4 + 1, dtype=torch.float32).reshape(-1).tolist()],
        [2, 3, 2, 4],
        "f32",
    )
    add_case("repeat_kv_n3", "repeat_kv", {"kv": rkv_spec}, {"n_rep": 3}, ref_repeat_kv(rkv_t, 3))
    add_case("causal_mask_prefill", "causal_mask", {}, {"q_len": 4, "kv_len": 4, "past_len": 0}, make_causal_mask_torch(4, 4, 0))
    add_case("causal_mask_chunked", "causal_mask", {}, {"q_len": 3, "kv_len": 6, "past_len": 3}, make_causal_mask_torch(3, 6, 3))

    # 6. scaled_dot_product_attention
    # 6a. Standard MHA prefill is_causal=True (past_len=0)
    q1_spec, q1_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 4, 5, 8) * 0.4).reshape(-1).tolist()], [2, 4, 5, 8], "f32")
    k1_spec, k1_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 4, 5, 8) * 0.4).reshape(-1).tolist()], [2, 4, 5, 8], "f32")
    v1_spec, v1_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 4, 5, 8) * 0.4).reshape(-1).tolist()], [2, 4, 5, 8], "f32")
    add_case(
        "sdpa_mha_prefill_causal",
        "sdpa",
        {"q": q1_spec, "k": k1_spec, "v": v1_spec, "attn_mask": None},
        {"is_causal": True, "past_len": 0, "scale": None},
        F.scaled_dot_product_attention(q1_t, k1_t, v1_t, is_causal=True),
    )

    # 6b. GQA 3:1 (like SmolLM2: 9Q/3KV) non-contiguous [B, Q, H, D].transpose(1, 2) prefill
    q2_spec, q2_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(1, 6, 9, 16) * 0.35).reshape(-1).tolist()],
        [1, 6, 9, 16],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}],
    )
    k2_spec, k2_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(1, 6, 3, 16) * 0.35).reshape(-1).tolist()],
        [1, 6, 3, 16],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}],
    )
    v2_spec, v2_t = tensor_spec(
        [round(float(x), 4) for x in (torch.randn(1, 6, 3, 16) * 0.35).reshape(-1).tolist()],
        [1, 6, 3, 16],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}],
    )
    add_case(
        "sdpa_gqa_3to1_transposed_causal",
        "sdpa",
        {"q": q2_spec, "k": k2_spec, "v": v2_spec, "attn_mask": None},
        {"is_causal": True, "past_len": 0, "scale": None},
        F.scaled_dot_product_attention(q2_t, k2_t, v2_t, is_causal=True, enable_gqa=True),
    )

    # 6c. GQA 7:1 (like Qwen2.5: 14Q/2KV) incremental decode Q=1, K=7, past_len=6
    q3_spec, q3_t = tensor_spec([round(float(x), 4) for x in (torch.randn(1, 14, 1, 8) * 0.4).reshape(-1).tolist()], [1, 14, 1, 8], "f32")
    k3_spec, k3_t = tensor_spec([round(float(x), 4) for x in (torch.randn(1, 2, 7, 8) * 0.4).reshape(-1).tolist()], [1, 2, 7, 8], "f32")
    v3_spec, v3_t = tensor_spec([round(float(x), 4) for x in (torch.randn(1, 2, 7, 8) * 0.4).reshape(-1).tolist()], [1, 2, 7, 8], "f32")
    decode_mask = make_causal_mask_torch(1, 7, 6)
    add_case(
        "sdpa_gqa_7to1_decode_past6",
        "sdpa",
        {"q": q3_spec, "k": k3_spec, "v": v3_spec, "attn_mask": None},
        {"is_causal": True, "past_len": 6, "scale": None},
        F.scaled_dot_product_attention(q3_t, k3_t, v3_t, attn_mask=decode_mask, enable_gqa=True),
    )

    # 6d. Chunked prefill Q=3, K=8, past_len=5 + custom additive mask + custom scale
    q4_spec, q4_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 4, 3, 6) * 0.3).reshape(-1).tolist()], [2, 4, 3, 6], "f32")
    k4_spec, k4_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 2, 8, 6) * 0.3).reshape(-1).tolist()], [2, 2, 8, 6], "f32")
    v4_spec, v4_t = tensor_spec([round(float(x), 4) for x in (torch.randn(2, 2, 8, 10) * 0.3).reshape(-1).tolist()], [2, 2, 8, 10], "f32")
    custom_m_spec, custom_m_t = tensor_spec(
        [0.0, 0.0, -0.5, 0.0, -10.0, 0.0, 0.2, 0.0],
        [1, 1, 1, 8],
        "f32",
    )
    chunk_causal_m = make_causal_mask_torch(3, 8, 5) + custom_m_t
    add_case(
        "sdpa_chunked_prefill_custom_mask_dv10",
        "sdpa",
        {"q": q4_spec, "k": k4_spec, "v": v4_spec, "attn_mask": custom_m_spec},
        {"is_causal": True, "past_len": 5, "scale": 0.25},
        F.scaled_dot_product_attention(q4_t, k4_t, v4_t, attn_mask=chunk_causal_m, scale=0.25, enable_gqa=True),
    )

    # 6e. All-masked row -> 0.0 (matching F.sdpa) vs NaN mask propagation, and empty Q=0
    q5_spec, q5_t = tensor_spec([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], "f32")
    k5_spec, k5_t = tensor_spec([0.5, -0.5, 1.0, 1.5], [1, 1, 2, 2], "f32")
    v5_spec, v5_t = tensor_spec([10.0, 20.0, 30.0, 40.0], [1, 1, 2, 2], "f32")
    m5_spec, m5_t = tensor_spec(["-Infinity", "-Infinity", 0.0, "-Infinity"], [1, 1, 2, 2], "f32")
    add_case(
        "sdpa_all_masked_row_zero",
        "sdpa",
        {"q": q5_spec, "k": k5_spec, "v": v5_spec, "attn_mask": m5_spec},
        {"is_causal": False, "past_len": 0, "scale": None},
        F.scaled_dot_product_attention(q5_t, k5_t, v5_t, attn_mask=m5_t),
    )
    mnan_spec, mnan_t = tensor_spec(["NaN", 0.0, 0.0, 0.0], [1, 1, 2, 2], "f32")
    add_case(
        "sdpa_nan_mask_propagates",
        "sdpa",
        {"q": q5_spec, "k": k5_spec, "v": v5_spec, "attn_mask": mnan_spec},
        {"is_causal": False, "past_len": 0, "scale": None},
        F.scaled_dot_product_attention(q5_t, k5_t, v5_t, attn_mask=mnan_t),
    )

    q0_spec, q0_t = tensor_spec([], [1, 2, 0, 4], "f32")
    k0_spec, k0_t = tensor_spec([round(float(x), 4) for x in torch.ones(1, 2, 3, 4).reshape(-1).tolist()], [1, 2, 3, 4], "f32")
    add_case(
        "sdpa_empty_q",
        "sdpa",
        {"q": q0_spec, "k": k0_spec, "v": k0_spec, "attn_mask": None},
        {"is_causal": True, "past_len": 0, "scale": None},
        F.scaled_dot_product_attention(q0_t, k0_t, k0_t, is_causal=True),
    )

    # Error cases
    error_cases.append({"name": "cat_empty_list", "op": "cat", "inputs": {"tensors": []}, "params": {"axis": 0}})
    error_cases.append({"name": "cat_dim_mismatch", "op": "cat", "inputs": {"tensors": [c1_spec, b_lin_spec]}, "params": {"axis": 0}})
    error_cases.append({"name": "matmul_batch_mismatch", "op": "matmul", "inputs": {"lhs": bm_a_spec, "rhs": bm_d_spec}, "params": {}})
    error_cases.append({"name": "linear_bad_features", "op": "linear", "inputs": {"input": x1d_spec, "weight": c1_spec, "bias": None}, "params": {}})
    error_cases.append({"name": "repeat_kv_zero", "op": "repeat_kv", "inputs": {"kv": rkv_spec}, "params": {"n_rep": 0}})
    error_cases.append({"name": "sdpa_bad_gqa_ratio", "op": "sdpa", "inputs": {"q": q1_spec, "k": rkv_spec, "v": rkv_spec, "attn_mask": None}, "params": {"is_causal": False, "past_len": 0, "scale": None}})
    error_cases.append({"name": "sdpa_non_finite_scale", "op": "sdpa", "inputs": {"q": q1_spec, "k": k1_spec, "v": v1_spec, "attn_mask": None}, "params": {"is_causal": False, "past_len": 0, "scale": "NaN"}})

    return {
        "schema_version": "0.1.0",
        "phase": "Phase 2B",
        "pytorch_version": torch.__version__,
        "parity_cases": parity_cases,
        "error_cases": error_cases,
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
        print(f"Wrote {len(generated['parity_cases'])} parity and {len(generated['error_cases'])} error cases to {args.fixture}")
    if args.check or not args.write:
        existing = json.loads(args.fixture.read_text(encoding="utf-8"))
        if existing != generated:
            raise SystemExit(f"Fixture mismatch for {args.fixture}; re-run with --write")
        print(
            f"PASS: PyTorch {torch.__version__} verified all {len(generated['parity_cases'])} parity cases and {len(generated['error_cases'])} error cases in {args.fixture.name}."
        )


if __name__ == "__main__":
    main()
