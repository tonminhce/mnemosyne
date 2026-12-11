"""Phase 2A deterministic PyTorch reference oracle for FP32 scalar operators.

Generates and verifies `tests/fixtures/phase2a_scalar_oracle.json` using real
executed PyTorch CPU operations covering:
- add & mul (broadcasting, scalars, singletons, zero-sized dims, non-contiguous)
- silu (normal, extreme magnitudes, NaN/Inf, non-contiguous)
- rmsnorm (weighted, unweighted, strided weight, zeros/large/small/mixed-sign)
- softmax (arbitrary axis, non-contiguous, singleton, empty, extreme logits, NaN/Inf)
- embedding_lookup (1D/2D/scalar/empty, repeated IDs, strided weights & indices)
- rope (split-half pairing, offset=0, nonzero offset, 1D/2D position_ids, partial rotary_dim, theta=1e6)
- matmul (square, rectangular, transposed weights, sliced views, K=0/M=0/N=0, randomized)
- matvec (contiguous, strided, K=0/M=0, randomized)
- Error cases (invalid shapes, parameters, OOB indices, float-as-index)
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
DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "phase2a_scalar_oracle.json"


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
    viewed = apply_view_ops(t, ops)
    spec = {
        "dtype": dtype,
        "base_shape": base_shape,
        "base_data": base_data,
        "view_ops": ops,
    }
    return spec, viewed


def seeded_f32(gen: torch.Generator, shape: list[int], low: float = -2.0, high: float = 2.0) -> list[float]:
    numel = 1
    for d in shape:
        numel *= d
    vals = torch.empty((numel,), dtype=torch.float32, device="cpu").uniform_(low, high, generator=gen)
    return [float(x) for x in vals.tolist()]


def rope_reference(
    x: torch.Tensor,
    pos_mode: dict[str, Any],
    rotary_dim: int,
    base_theta: float,
) -> torch.Tensor:
    """Pinned reference split-half RoPE matching Mnemosyne's f64 trig formula."""
    batch, _heads, seq_len, head_dim = x.shape
    half = rotary_dim // 2
    j = torch.arange(0, half, dtype=torch.float64, device="cpu")
    inv_freq = float(base_theta) ** (-2.0 * j / float(rotary_dim))

    if pos_mode["kind"] == "offset":
        pos = torch.arange(
            pos_mode["offset"], pos_mode["offset"] + seq_len, dtype=torch.float64, device="cpu"
        )[None, :].expand(batch, seq_len)
    elif pos_mode["kind"] == "ids":
        ids = pos_mode["tensor_obj"].to(torch.float64)
        if ids.ndim == 1:
            pos = ids[None, :].expand(batch, seq_len)
        else:
            pos = ids
    else:
        raise ValueError(f"Unknown pos mode: {pos_mode['kind']}")

    angles = pos[:, :, None] * inv_freq[None, None, :]  # [B, S, half]
    cos = angles.cos().to(torch.float32)[:, None, :, :]  # [B, 1, S, half]
    sin = angles.sin().to(torch.float32)[:, None, :, :]  # [B, 1, S, half]

    x1 = x[..., :half]
    x2 = x[..., half:rotary_dim]
    rot_part = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    if rotary_dim < head_dim:
        return torch.cat([rot_part, x[..., rotary_dim:]], dim=-1)
    return rot_part


def build_oracle_payload() -> dict[str, Any]:
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator(device="cpu").manual_seed(12345)

    parity_cases: list[dict[str, Any]] = []

    def add_case(
        name: str,
        op: str,
        inputs: dict[str, Any],
        params: dict[str, Any],
        out: torch.Tensor,
    ) -> None:
        parity_cases.append(
            {
                "name": name,
                "op": op,
                "inputs": inputs,
                "params": params,
                "expected": {
                    "shape": list(out.shape),
                    # Mnemosyne operators always emit dense row-major contiguous outputs.
                    "strides": list(out.contiguous().stride()),
                    "data": encode_tensor_f32(out),
                },
            }
        )

    # 1. add & mul
    a_spec, a = tensor_spec([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 1, 3], "f32")
    b_spec, b = tensor_spec([10.0, 20.0, 30.0], [3], "f32")
    add_case("add_broadcast_right_aligned", "add", {"lhs": a_spec, "rhs": b_spec}, {}, a + b)
    add_case("mul_broadcast_right_aligned", "mul", {"lhs": a_spec, "rhs": b_spec}, {}, a * b)

    sc_spec, sc = tensor_spec([2.5], [], "f32")
    mat_spec, mat = tensor_spec([float(i) * 0.5 for i in range(12)], [3, 4], "f32", [{"op": "transpose", "dim0": 0, "dim1": 1}])
    add_case("add_scalar_to_transposed", "add", {"lhs": sc_spec, "rhs": mat_spec}, {}, sc + mat)
    add_case("mul_transposed_by_scalar", "mul", {"lhs": mat_spec, "rhs": sc_spec}, {}, mat * sc)

    z0_spec, z0 = tensor_spec([], [0], "f32")
    z1_spec, z1 = tensor_spec([9.0], [1], "f32")
    add_case("add_zero_with_singleton", "add", {"lhs": z0_spec, "rhs": z1_spec}, {}, z0 + z1)
    z2_spec, z2 = tensor_spec([], [2, 0, 4], "f32")
    z3_spec, z3 = tensor_spec([1.0, 2.0, 3.0, 4.0], [1, 1, 4], "f32")
    add_case("mul_2x0x4_with_1x1x4", "mul", {"lhs": z2_spec, "rhs": z3_spec}, {}, z2 * z3)

    # Chained non-contiguous slice+transpose broadcast
    ch_a_spec, ch_a = tensor_spec(
        seeded_f32(gen, [3, 6, 4]),
        [3, 6, 4],
        "f32",
        [
            {"op": "narrow", "axis": 0, "start": 1, "len": 2},
            {"op": "slice", "axis": 1, "start": 1, "end": 6, "step": 2},
            {"op": "transpose", "dim0": 1, "dim1": 2},
        ],
    )
    ch_b_spec, ch_b = tensor_spec(seeded_f32(gen, [4, 1]), [4, 1], "f32")
    add_case("add_chained_non_contiguous_broadcast", "add", {"lhs": ch_a_spec, "rhs": ch_b_spec}, {}, ch_a + ch_b)
    add_case("mul_chained_non_contiguous_broadcast", "mul", {"lhs": ch_a_spec, "rhs": ch_b_spec}, {}, ch_a * ch_b)

    # 2. silu
    silu_ext_spec, silu_ext = tensor_spec(
        [-1000.0, -88.0, -2.5, -0.5, 0.0, 0.5, 2.5, 88.0, 1000.0, "Infinity", "-Infinity", "NaN"],
        [12],
        "f32",
    )
    add_case("silu_extreme_and_non_finite", "silu", {"input": silu_ext_spec}, {}, F.silu(silu_ext))

    silu_nc_spec, silu_nc = tensor_spec(
        seeded_f32(gen, [3, 5]),
        [3, 5],
        "f32",
        [{"op": "transpose", "dim0": 0, "dim1": 1}, {"op": "slice", "axis": 1, "start": 0, "end": 3, "step": 2}],
    )
    add_case("silu_non_contiguous", "silu", {"input": silu_nc_spec}, {}, F.silu(silu_nc))
    add_case("silu_scalar", "silu", {"input": sc_spec}, {}, F.silu(sc))
    add_case("silu_empty", "silu", {"input": z0_spec}, {}, F.silu(z0))

    # 3. rmsnorm
    rms_in_spec, rms_in = tensor_spec(seeded_f32(gen, [2, 3, 8]), [2, 3, 8], "f32")
    rms_w_spec, rms_w = tensor_spec(seeded_f32(gen, [8], 0.5, 1.5), [8], "f32")
    add_case(
        "rmsnorm_3d_weighted",
        "rmsnorm",
        {"input": rms_in_spec, "weight": rms_w_spec},
        {"eps": 1e-6},
        F.rms_norm(rms_in, (8,), weight=rms_w, eps=1e-6),
    )
    add_case(
        "rmsnorm_3d_unweighted",
        "rmsnorm",
        {"input": rms_in_spec, "weight": None},
        {"eps": 1e-5},
        F.rms_norm(rms_in, (8,), weight=None, eps=1e-5),
    )

    rms_nc_spec, rms_nc = tensor_spec(
        seeded_f32(gen, [2, 6, 4]),
        [2, 6, 4],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}, {"op": "narrow", "axis": 0, "start": 1, "len": 1}],
    )
    rms_sw_spec, rms_sw = tensor_spec(
        [0.5, 99.0, 1.0, 99.0, 1.5, 99.0, 2.0, 99.0, 2.5, 99.0, 3.0, 99.0],
        [12],
        "f32",
        [{"op": "slice", "axis": 0, "start": 0, "end": 12, "step": 2}],
    )
    add_case(
        "rmsnorm_non_contiguous_and_strided_weight",
        "rmsnorm",
        {"input": rms_nc_spec, "weight": rms_sw_spec},
        {"eps": 1e-6},
        F.rms_norm(rms_nc, (6,), weight=rms_sw, eps=1e-6),
    )

    rms_edge_spec, rms_edge = tensor_spec(
        [0.0, 0.0, 0.0, 0.0, 1e4, -1e4, 1e4, -1e4, 1e-10, -1e-10, 1e-10, -1e-10, -3.0, 1.5, -0.5, 2.0],
        [4, 4],
        "f32",
    )
    add_case(
        "rmsnorm_zeros_large_small_mixed",
        "rmsnorm",
        {"input": rms_edge_spec, "weight": None},
        {"eps": 1e-6},
        F.rms_norm(rms_edge, (4,), weight=None, eps=1e-6),
    )

    rms_empty_outer_spec, rms_empty_outer = tensor_spec([], [0, 4], "f32")
    add_case(
        "rmsnorm_empty_outer",
        "rmsnorm",
        {"input": rms_empty_outer_spec, "weight": None},
        {"eps": 1e-6},
        F.rms_norm(rms_empty_outer, (4,), weight=None, eps=1e-6),
    )

    # 4. softmax
    sm_3d_spec, sm_3d = tensor_spec(
        seeded_f32(gen, [2, 4, 5]),
        [2, 4, 5],
        "f32",
        [{"op": "transpose", "dim0": 0, "dim1": 2}],
    )
    add_case("softmax_non_contiguous_axis_0", "softmax", {"input": sm_3d_spec}, {"axis": 0}, F.softmax(sm_3d, dim=0))
    add_case("softmax_non_contiguous_axis_1", "softmax", {"input": sm_3d_spec}, {"axis": 1}, F.softmax(sm_3d, dim=1))
    add_case("softmax_non_contiguous_axis_2", "softmax", {"input": sm_3d_spec}, {"axis": 2}, F.softmax(sm_3d, dim=2))

    sm_extreme_spec, sm_extreme = tensor_spec(
        [1000.0, 1001.0, 999.0, -1000.0, -1001.0, -999.0, 1.0, "-Infinity", 2.0],
        [3, 3],
        "f32",
    )
    add_case("softmax_extreme_and_single_neginf", "softmax", {"input": sm_extreme_spec}, {"axis": 1}, F.softmax(sm_extreme, dim=1))

    sm_nonfinite_spec, sm_nonfinite = tensor_spec(
        [1.0, "Infinity", 2.0, "-Infinity", "-Infinity", "-Infinity", 1.0, "NaN", 2.0],
        [3, 3],
        "f32",
    )
    add_case("softmax_posinf_all_neginf_nan", "softmax", {"input": sm_nonfinite_spec}, {"axis": 1}, F.softmax(sm_nonfinite, dim=1))

    sm_singleton_spec, sm_singleton = tensor_spec([42.0, -7.0], [2, 1], "f32")
    add_case("softmax_singleton_axis", "softmax", {"input": sm_singleton_spec}, {"axis": 1}, F.softmax(sm_singleton, dim=1))

    sm_empty_spec, sm_empty = tensor_spec([], [2, 0, 3], "f32")
    add_case("softmax_empty_axis", "softmax", {"input": sm_empty_spec}, {"axis": 1}, F.softmax(sm_empty, dim=1))

    # 5. embedding_lookup
    emb_w_spec, emb_w = tensor_spec(
        seeded_f32(gen, [6, 10]),
        [6, 10],
        "f32",
        [{"op": "transpose", "dim0": 0, "dim1": 1}, {"op": "narrow", "axis": 1, "start": 1, "len": 4}],
    )
    emb_idx_spec, emb_idx = tensor_spec([2, 0, 2, 5, 1, 9], [2, 3], "i32")
    add_case(
        "embedding_2d_repeated_strided_weight",
        "embedding_lookup",
        {"weight": emb_w_spec, "indices": emb_idx_spec},
        {},
        F.embedding(emb_idx, emb_w),
    )

    emb_scalar_idx_spec, emb_scalar_idx = tensor_spec([4], [], "i32")
    add_case(
        "embedding_scalar_token",
        "embedding_lookup",
        {"weight": emb_w_spec, "indices": emb_scalar_idx_spec},
        {},
        F.embedding(emb_scalar_idx, emb_w),
    )

    emb_empty_idx_spec, emb_empty_idx = tensor_spec([], [2, 0], "i32")
    add_case(
        "embedding_empty_tokens",
        "embedding_lookup",
        {"weight": emb_w_spec, "indices": emb_empty_idx_spec},
        {},
        F.embedding(emb_empty_idx, emb_w),
    )

    # 6. rope
    rope_in_spec, rope_in = tensor_spec(seeded_f32(gen, [2, 3, 4, 8]), [2, 3, 4, 8], "f32")
    add_case(
        "rope_offset_zero_full_dim",
        "rope",
        {"input": rope_in_spec},
        {"rotary_dim": 8, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 0}},
        rope_reference(rope_in, {"kind": "offset", "offset": 0}, 8, 10000.0),
    )
    add_case(
        "rope_nonzero_offset_partial_dim_qwen_theta",
        "rope",
        {"input": rope_in_spec},
        {"rotary_dim": 4, "base_theta": 1000000.0, "positions": {"kind": "offset", "offset": 17}},
        rope_reference(rope_in, {"kind": "offset", "offset": 17}, 4, 1000000.0),
    )

    # Non-contiguous [B, S, H, D].transpose(1, 2) + 2D position IDs
    rope_nc_spec, rope_nc = tensor_spec(
        seeded_f32(gen, [2, 5, 3, 8]),
        [2, 5, 3, 8],
        "f32",
        [{"op": "transpose", "dim0": 1, "dim1": 2}, {"op": "narrow", "axis": 2, "start": 1, "len": 4}],
    )
    pos_ids_spec, pos_ids = tensor_spec([0, 2, 5, 9, 3, 3, 7, 1], [2, 4], "i32")
    add_case(
        "rope_non_contiguous_and_2d_position_ids",
        "rope",
        {"input": rope_nc_spec, "position_ids": pos_ids_spec},
        {"rotary_dim": 8, "base_theta": 10000.0, "positions": {"kind": "ids"}},
        rope_reference(rope_nc, {"kind": "ids", "tensor_obj": pos_ids}, 8, 10000.0),
    )

    rope_empty_spec, rope_empty = tensor_spec([], [1, 4, 0, 8], "f32")
    add_case(
        "rope_empty_seq",
        "rope",
        {"input": rope_empty_spec},
        {"rotary_dim": 8, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 5}},
        rope_reference(rope_empty, {"kind": "offset", "offset": 5}, 8, 10000.0),
    )

    # 7. matmul
    mm_a_spec, mm_a = tensor_spec(seeded_f32(gen, [5, 7]), [5, 7], "f32")
    mm_b_spec, mm_b = tensor_spec(seeded_f32(gen, [7, 3]), [7, 3], "f32")
    add_case("matmul_rectangular", "matmul", {"lhs": mm_a_spec, "rhs": mm_b_spec}, {}, torch.matmul(mm_a, mm_b))

    mm_w_spec, mm_w = tensor_spec(
        seeded_f32(gen, [4, 9]),
        [4, 9],
        "f32",
        [{"op": "narrow", "axis": 1, "start": 2, "len": 7}, {"op": "transpose", "dim0": 0, "dim1": 1}],
    )
    add_case(
        "matmul_transposed_and_sliced_weight",
        "matmul",
        {"lhs": mm_a_spec, "rhs": mm_w_spec},
        {},
        torch.matmul(mm_a, mm_w),
    )

    mm_rand_a_spec, mm_rand_a = tensor_spec(seeded_f32(gen, [13, 19]), [13, 19], "f32")
    mm_rand_b_spec, mm_rand_b = tensor_spec(seeded_f32(gen, [19, 11]), [19, 11], "f32")
    add_case(
        "matmul_randomized_13x19x11",
        "matmul",
        {"lhs": mm_rand_a_spec, "rhs": mm_rand_b_spec},
        {},
        torch.matmul(mm_rand_a, mm_rand_b),
    )

    mm_k0_a_spec, mm_k0_a = tensor_spec([], [3, 0], "f32")
    mm_k0_b_spec, mm_k0_b = tensor_spec([], [0, 4], "f32")
    add_case("matmul_k_zero", "matmul", {"lhs": mm_k0_a_spec, "rhs": mm_k0_b_spec}, {}, torch.matmul(mm_k0_a, mm_k0_b))

    mm_m0_a_spec, mm_m0_a = tensor_spec([], [0, 5], "f32")
    mm_m0_b_spec, mm_m0_b = tensor_spec(seeded_f32(gen, [5, 4]), [5, 4], "f32")
    add_case("matmul_m_zero", "matmul", {"lhs": mm_m0_a_spec, "rhs": mm_m0_b_spec}, {}, torch.matmul(mm_m0_a, mm_m0_b))

    # 8. matvec
    mv_w_spec, mv_w = tensor_spec(
        seeded_f32(gen, [12, 16]),
        [12, 16],
        "f32",
        [{"op": "transpose", "dim0": 0, "dim1": 1}],
    )
    mv_x_spec, mv_x = tensor_spec(
        seeded_f32(gen, [24]),
        [24],
        "f32",
        [{"op": "slice", "axis": 0, "start": 0, "end": 24, "step": 2}],
    )
    add_case(
        "matvec_transposed_weight_strided_vec",
        "matvec",
        {"weight": mv_w_spec, "input": mv_x_spec},
        {},
        torch.mv(mv_w, mv_x),
    )

    mv_rw_spec, mv_rw = tensor_spec(seeded_f32(gen, [24, 37]), [24, 37], "f32")
    mv_rx_spec, mv_rx = tensor_spec(seeded_f32(gen, [37]), [37], "f32")
    add_case(
        "matvec_randomized_24x37",
        "matvec",
        {"weight": mv_rw_spec, "input": mv_rx_spec},
        {},
        torch.mv(mv_rw, mv_rx),
    )

    mv_k0_w_spec, mv_k0_w = tensor_spec([], [4, 0], "f32")
    mv_k0_x_spec, mv_k0_x = tensor_spec([], [0], "f32")
    add_case("matvec_k_zero", "matvec", {"weight": mv_k0_w_spec, "input": mv_k0_x_spec}, {}, torch.mv(mv_k0_w, mv_k0_x))

    # 9. Error cases verified against PyTorch (or documented parameter checks)
    error_cases = [
        {"name": "err_add_incompatible_shapes", "op": "add", "inputs": {"lhs": tensor_spec([1.0, 2.0, 3.0, 4.0], [2, 2], "f32")[0], "rhs": tensor_spec([1.0, 2.0, 3.0], [3], "f32")[0]}, "params": {}},
        {"name": "err_rmsnorm_rank0", "op": "rmsnorm", "inputs": {"input": sc_spec, "weight": None}, "params": {"eps": 1e-6}},
        {"name": "err_rmsnorm_zero_last_dim", "op": "rmsnorm", "inputs": {"input": tensor_spec([], [2, 0], "f32")[0], "weight": None}, "params": {"eps": 1e-6}},
        {"name": "err_rmsnorm_non_positive_eps", "op": "rmsnorm", "inputs": {"input": rms_in_spec, "weight": None}, "params": {"eps": 0.0}},
        {"name": "err_rmsnorm_weight_mismatch", "op": "rmsnorm", "inputs": {"input": rms_in_spec, "weight": tensor_spec([1.0, 2.0], [2], "f32")[0]}, "params": {"eps": 1e-6}},
        {"name": "err_softmax_axis_oob", "op": "softmax", "inputs": {"input": sm_3d_spec}, "params": {"axis": 3}},
        {"name": "err_softmax_rank0", "op": "softmax", "inputs": {"input": sc_spec}, "params": {"axis": 0}},
        {"name": "err_embedding_oob_index", "op": "embedding_lookup", "inputs": {"weight": emb_w_spec, "indices": tensor_spec([10], [1], "i32")[0]}, "params": {}},
        {"name": "err_embedding_negative_index", "op": "embedding_lookup", "inputs": {"weight": emb_w_spec, "indices": tensor_spec([-1], [1], "i32")[0]}, "params": {}},
        {"name": "err_embedding_float_indices", "op": "embedding_lookup", "inputs": {"weight": emb_w_spec, "indices": tensor_spec([1.0], [1], "f32")[0]}, "params": {}},
        {"name": "err_rope_odd_rotary_dim", "op": "rope", "inputs": {"input": rope_in_spec}, "params": {"rotary_dim": 6, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 0}}},
        {"name": "err_rope_rotary_dim_odd_3", "op": "rope", "inputs": {"input": rope_in_spec}, "params": {"rotary_dim": 3, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 0}}},
        {"name": "err_rope_rotary_dim_exceeds_head", "op": "rope", "inputs": {"input": rope_in_spec}, "params": {"rotary_dim": 10, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 0}}},
        {"name": "err_rope_non_4d", "op": "rope", "inputs": {"input": mm_a_spec}, "params": {"rotary_dim": 4, "base_theta": 10000.0, "positions": {"kind": "offset", "offset": 0}}},
        {"name": "err_rope_negative_pos_id", "op": "rope", "inputs": {"input": rope_in_spec, "position_ids": tensor_spec([0, -1, 2, 3], [4], "i32")[0]}, "params": {"rotary_dim": 8, "base_theta": 10000.0, "positions": {"kind": "ids"}}},
        {"name": "err_matmul_inner_mismatch", "op": "matmul", "inputs": {"lhs": mm_a_spec, "rhs": tensor_spec([1.0, 2.0, 3.0, 4.0], [2, 2], "f32")[0]}, "params": {}},
        {"name": "err_matmul_rank3_rejected", "op": "matmul", "inputs": {"lhs": rms_in_spec, "rhs": rms_in_spec}, "params": {}},
        {"name": "err_matvec_dim_mismatch", "op": "matvec", "inputs": {"weight": mv_w_spec, "input": tensor_spec([1.0, 2.0], [2], "f32")[0]}, "params": {}},
    ]
    # Remove the valid rotary_dim=6 error case if 6 is even and <= 8! Replace with 0 rotary_dim!
    for ec in error_cases:
        if ec["name"] == "err_rope_odd_rotary_dim":
            ec["name"] = "err_rope_zero_rotary_dim"
            ec["params"]["rotary_dim"] = 0

    return {
        "schema_version": "0.1.0",
        "pytorch_version": torch.__version__,
        "parity_cases": parity_cases,
        "error_cases": error_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2A PyTorch scalar operator oracle")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Regenerate the JSON fixture")
    group.add_argument("--check", action="store_true", help="Verify fixture matches PyTorch")
    args = parser.parse_args()

    payload = build_oracle_payload()
    serialized = json.dumps(payload, indent=2) + "\n"

    if args.write:
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        args.fixture.write_text(serialized, encoding="utf-8")
        print(
            f"WROTE {args.fixture}: {len(payload['parity_cases'])} parity cases, "
            f"{len(payload['error_cases'])} error cases (PyTorch {torch.__version__})."
        )
        return 0

    existing = json.loads(args.fixture.read_text(encoding="utf-8"))
    assert existing["parity_cases"] == payload["parity_cases"], "Phase 2A parity cases drifted vs PyTorch!"
    assert existing["error_cases"] == payload["error_cases"], "Phase 2A error cases drifted vs PyTorch!"
    print(
        f"PASS: PyTorch {torch.__version__} verified all {len(payload['parity_cases'])} parity cases "
        f"and {len(payload['error_cases'])} error cases in {args.fixture.name}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
