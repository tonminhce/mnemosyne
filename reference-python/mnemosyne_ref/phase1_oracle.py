"""Phase 1 deterministic PyTorch reference oracle for tensor storage and views.

Generates and verifies `tests/fixtures/phase1_tensor_oracle.json` using real
executed PyTorch CPU tensor operations across all required Phase 1 categories:
- Contiguous tensors
- Non-contiguous tensors
- Transpose and permute
- Reshape and view
- Slices with nonzero storage offsets
- Chained tensor views
- Scalar tensors
- Zero-sized dimensions
- Invalid shapes and operations
- Overflow / out-of-bounds cases
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "phase1_tensor_oracle.json"


def make_tensor(spec: dict[str, Any]) -> torch.Tensor:
    kind = spec["kind"]
    shape = tuple(spec["shape"])
    if kind == "arange_quarter":
        numel = int(np.prod(shape)) if shape else 1
        return (torch.arange(numel, dtype=torch.float32, device="cpu") * 0.25).reshape(shape)
    if kind == "zeros":
        return torch.zeros(shape, dtype=torch.float32, device="cpu")
    if kind == "full":
        return torch.full(shape, float(spec["value"]), dtype=torch.float32, device="cpu")
    raise ValueError(f"Unknown init kind: {kind}")


def apply_op(t: torch.Tensor, op: dict[str, Any]) -> torch.Tensor:
    kind = op["op"]
    if kind == "transpose":
        return t.transpose(op["dim0"], op["dim1"])
    if kind == "permute":
        return t.permute(*op["axes"])
    if kind == "narrow":
        return t.narrow(op["axis"], op["start"], op["len"])
    if kind == "slice":
        axis = op["axis"]
        start = op["start"]
        end = op["end"]
        step = op["step"]
        slices = [slice(None)] * t.ndim
        slices[axis] = slice(start, end, step)
        return t[tuple(slices)]
    if kind == "view":
        return t.view(tuple(op["shape"]))
    if kind == "reshape":
        return t.reshape(tuple(op["shape"]))
    if kind == "contiguous":
        return t.contiguous()
    if kind == "get_f32":
        idx = tuple(op["index"])
        _ = t[idx].item()
        return t
    raise ValueError(f"Unknown op: {kind}")


def sample_indices(shape: tuple[int, ...]) -> list[dict[str, Any]]:
    if 0 in shape:
        return []
    if len(shape) == 0:
        return [{"index": []}]
    coords = [
        [0] * len(shape),
        [d - 1 for d in shape],
        [d // 2 for d in shape],
    ]
    unique: list[list[int]] = []
    for c in coords:
        if c not in unique:
            unique.append(c)
    return [{"index": c} for c in unique]


def run_parity_case(
    name: str, category: str, init: dict[str, Any], ops: list[dict[str, Any]]
) -> dict[str, Any]:
    base = make_tensor(init)
    t = base
    for op in ops:
        t = apply_op(t, op)

    contig_t = t.contiguous()
    samples = []
    for s in sample_indices(tuple(t.shape)):
        idx = tuple(s["index"])
        samples.append({"index": list(idx), "value": float(t[idx].item())})

    return {
        "name": name,
        "category": category,
        "init": init,
        "ops": ops,
        "expected": {
            "shape": list(t.shape),
            "strides": list(t.stride()),
            "storage_offset": int(t.storage_offset()),
            "is_contiguous": bool(t.is_contiguous()),
            "numel": int(t.numel()),
            "data": [float(x) for x in contig_t.reshape(-1).tolist()],
            "samples": samples,
            "contiguous_shares_storage": bool(
                contig_t.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            ),
            "final_shares_base_storage": bool(
                t.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
            ),
        },
    }


def run_error_case(
    name: str,
    category: str,
    init: dict[str, Any],
    ops: list[dict[str, Any]],
    failing_op: dict[str, Any],
) -> dict[str, Any]:
    t = make_tensor(init)
    for op in ops:
        t = apply_op(t, op)

    caught: str | None = None
    try:
        _ = apply_op(t, failing_op)
    except Exception as exc:  # noqa: BLE001 - intentional oracle exception capture
        caught = f"{type(exc).__name__}: {exc}"

    if caught is None:
        raise AssertionError(
            f"Expected PyTorch to fail on error case {name!r} with op {failing_op}, but it succeeded"
        )

    return {
        "name": name,
        "category": category,
        "init": init,
        "ops": ops,
        "failing_op": failing_op,
        "pytorch_error": caught,
    }


def build_oracle_payload() -> dict[str, Any]:
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    parity_cases = [
        # 1. Contiguous tensors
        run_parity_case(
            "contiguous_1d_arange",
            "contiguous",
            {"kind": "arange_quarter", "shape": [8]},
            [],
        ),
        run_parity_case(
            "contiguous_4d_kv_cache",
            "contiguous",
            {"kind": "arange_quarter", "shape": [2, 4, 3, 2]},
            [],
        ),
        # 2. Non-contiguous tensors
        run_parity_case(
            "non_contiguous_2d_transpose",
            "non_contiguous",
            {"kind": "arange_quarter", "shape": [3, 4]},
            [{"op": "transpose", "dim0": 0, "dim1": 1}],
        ),
        run_parity_case(
            "non_contiguous_strided_slice",
            "non_contiguous",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [{"op": "slice", "axis": 2, "start": 0, "end": 4, "step": 2}],
        ),
        # 3. Transpose and permute
        run_parity_case(
            "transpose_self_axis_noop",
            "transpose_permute",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [{"op": "transpose", "dim0": 1, "dim1": 1}],
        ),
        run_parity_case(
            "permute_4d_kv_axes",
            "transpose_permute",
            {"kind": "arange_quarter", "shape": [2, 3, 4, 5]},
            [{"op": "permute", "axes": [0, 3, 1, 2]}],
        ),
        # 4. Reshape and view
        run_parity_case(
            "view_on_offset_contiguous_narrow",
            "reshape_view",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [
                {"op": "narrow", "axis": 0, "start": 1, "len": 1},
                {"op": "view", "shape": [3, 4]},
            ],
        ),
        run_parity_case(
            "view_non_contiguous_with_unit_dim",
            "reshape_view",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [
                {"op": "transpose", "dim0": 1, "dim1": 2},
                {"op": "view", "shape": [2, 4, 1, 3]},
            ],
        ),
        run_parity_case(
            "view_non_contiguous_trailing_unit_dim",
            "reshape_view",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [
                {"op": "transpose", "dim0": 1, "dim1": 2},
                {"op": "view", "shape": [2, 4, 3, 1]},
            ],
        ),
        run_parity_case(
            "view_non_contiguous_merged_strided_slice",
            "reshape_view",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [
                {"op": "slice", "axis": 2, "start": 0, "end": 4, "step": 2},
                {"op": "view", "shape": [6, 2]},
            ],
        ),
        run_parity_case(
            "reshape_non_contiguous_materializes",
            "reshape_view",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [
                {"op": "transpose", "dim0": 1, "dim1": 2},
                {"op": "reshape", "shape": [2, 12]},
            ],
        ),
        # 5. Slices with nonzero storage offsets
        run_parity_case(
            "slice_nonzero_offset_and_step",
            "nonzero_offset_slice",
            {"kind": "arange_quarter", "shape": [3, 6]},
            [
                {"op": "narrow", "axis": 0, "start": 1, "len": 2},
                {"op": "slice", "axis": 1, "start": 1, "end": 6, "step": 2},
            ],
        ),
        # 6. Chained tensor views
        run_parity_case(
            "chained_4d_views_then_contiguous",
            "chained_views",
            {"kind": "arange_quarter", "shape": [2, 4, 6, 4]},
            [
                {"op": "narrow", "axis": 0, "start": 1, "len": 1},
                {"op": "narrow", "axis": 2, "start": 1, "len": 4},
                {"op": "transpose", "dim0": 1, "dim1": 2},
                {"op": "slice", "axis": 3, "start": 1, "end": 4, "step": 2},
                {"op": "permute", "axes": [1, 0, 2, 3]},
                {"op": "contiguous"},
            ],
        ),
        run_parity_case(
            "chained_views_preserved_offset_before_reshape",
            "chained_views",
            {"kind": "arange_quarter", "shape": [4, 5, 3]},
            [
                {"op": "narrow", "axis": 0, "start": 1, "len": 2},
                {"op": "narrow", "axis": 1, "start": 2, "len": 3},
                {"op": "transpose", "dim0": 1, "dim1": 2},
                {"op": "view", "shape": [1, 2, 3, 3]},
            ],
        ),
        # 7. Scalar tensors
        run_parity_case(
            "scalar_rank0_full",
            "scalar",
            {"kind": "full", "shape": [], "value": 3.25},
            [],
        ),
        run_parity_case(
            "scalar_view_to_2d_and_back",
            "scalar",
            {"kind": "full", "shape": [], "value": 7.5},
            [
                {"op": "view", "shape": [1, 1]},
                {"op": "view", "shape": []},
            ],
        ),
        # 8. Zero-sized dimensions
        run_parity_case(
            "zero_sized_1d",
            "zero_sized",
            {"kind": "zeros", "shape": [0]},
            [],
        ),
        run_parity_case(
            "zero_sized_3d_middle_zero",
            "zero_sized",
            {"kind": "zeros", "shape": [2, 0, 4]},
            [{"op": "transpose", "dim0": 0, "dim1": 2}],
        ),
        run_parity_case(
            "zero_sized_narrow_at_end_preserved_offset",
            "zero_sized",
            {"kind": "arange_quarter", "shape": [3, 4]},
            [
                {"op": "narrow", "axis": 0, "start": 3, "len": 0},
                {"op": "narrow", "axis": 1, "start": 4, "len": 0},
                {"op": "view", "shape": [0, 5]},
            ],
        ),
    ]

    error_cases = [
        # 9. Invalid shapes & ops
        run_error_case(
            "invalid_view_non_contiguous_cross_boundary",
            "invalid_shape",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [{"op": "transpose", "dim0": 1, "dim1": 2}],
            {"op": "view", "shape": [2, 12]},
        ),
        run_error_case(
            "invalid_reshape_numel_mismatch",
            "invalid_shape",
            {"kind": "arange_quarter", "shape": [2, 3]},
            [],
            {"op": "reshape", "shape": [2, 4]},
        ),
        run_error_case(
            "invalid_permute_duplicate_axis",
            "invalid_shape",
            {"kind": "arange_quarter", "shape": [2, 3, 4]},
            [],
            {"op": "permute", "axes": [0, 1, 1]},
        ),
        run_error_case(
            "invalid_slice_zero_step",
            "invalid_shape",
            {"kind": "arange_quarter", "shape": [4, 4]},
            [],
            {"op": "slice", "axis": 0, "start": 0, "end": 4, "step": 0},
        ),
        run_error_case(
            "invalid_narrow_on_scalar",
            "invalid_shape",
            {"kind": "full", "shape": [], "value": 1.0},
            [],
            {"op": "narrow", "axis": 0, "start": 0, "len": 0},
        ),
        # 10. Out-of-bounds cases
        run_error_case(
            "oob_narrow_past_dim",
            "overflow_or_oob",
            {"kind": "arange_quarter", "shape": [3, 4]},
            [],
            {"op": "narrow", "axis": 0, "start": 2, "len": 2},
        ),
        run_error_case(
            "oob_transpose_axis",
            "overflow_or_oob",
            {"kind": "arange_quarter", "shape": [3, 4]},
            [],
            {"op": "transpose", "dim0": 0, "dim1": 2},
        ),
        run_error_case(
            "oob_element_index",
            "overflow_or_oob",
            {"kind": "arange_quarter", "shape": [3, 4]},
            [],
            {"op": "get_f32", "index": [3, 0]},
        ),
    ]

    return {
        "schema_version": "0.1.0",
        "pytorch_version": torch.__version__,
        "parity_cases": parity_cases,
        "error_cases": error_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 PyTorch tensor parity oracle")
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
    # Compare cases ignoring pytorch_version string differences across environments.
    assert existing["parity_cases"] == payload["parity_cases"], "Parity cases drifted vs PyTorch!"
    assert existing["error_cases"] == payload["error_cases"], "Error cases drifted vs PyTorch!"
    print(
        f"PASS: PyTorch {torch.__version__} verified all {len(payload['parity_cases'])} parity cases "
        f"and {len(payload['error_cases'])} error cases in {args.fixture.name}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
