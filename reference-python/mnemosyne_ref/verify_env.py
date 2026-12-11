"""Phase 0 environment and layout-parity oracle check.

Verifies that Python, NumPy, and CPU PyTorch work deterministically and that
PyTorch's 4D KV-cache stride and transpose semantics match Mnemosyne's `Layout`.
"""

from __future__ import annotations

import platform
import sys

import numpy as np
import torch


def main() -> int:
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)

    shape = (2, 8, 16, 64)
    # Use int32 to preserve exact element indices up to 16,383 without BF16 mantissa rounding,
    # and separately verify BF16 element width and striding.
    tensor = torch.arange(
        int(np.prod(shape)), dtype=torch.int32, device="cpu"
    ).reshape(shape)
    transposed = tensor.transpose(1, 2)
    bf16_view = torch.empty(shape, dtype=torch.bfloat16, device="cpu")
    assert bf16_view.element_size() == 2
    assert tuple(bf16_view.stride()) == (8192, 1024, 64, 1)

    assert tensor.is_contiguous(), "Expected initial tensor to be contiguous"
    assert not transposed.is_contiguous(), "Expected transposed view to be non-contiguous"
    assert tuple(tensor.stride()) == (8192, 1024, 64, 1), f"Unexpected stride: {tensor.stride()}"
    assert tuple(transposed.stride()) == (8192, 64, 1024, 1), (
        f"Unexpected transposed stride: {transposed.stride()}"
    )

    val_orig = tensor[1, 3, 5, 7].item()
    val_trans = transposed[1, 5, 3, 7].item()
    assert val_orig == val_trans, f"Element mismatch: {val_orig} != {val_trans}"

    # Verify linear element offset matches Mnemosyne's formula:
    # 1*8192 + 3*1024 + 5*64 + 7*1 = 11591 -> *2 bytes (BF16) = 23182 bytes.
    expected_elem_offset = 1 * 8192 + 3 * 1024 + 5 * 64 + 7
    assert int(tensor[1, 3, 5, 7].to(torch.int64).item()) == expected_elem_offset

    print(f"Python:  {sys.version.split()[0]} ({platform.machine()})")
    print(f"NumPy:   {np.__version__}")
    print(f"PyTorch: {torch.__version__} (deterministic CPU mode active)")
    print(
        "PASS: Phase 0 oracle verified 4D KV-cache strides "
        f"{tuple(tensor.stride())} -> transpose {tuple(transposed.stride())}, "
        f"element_offset={expected_elem_offset}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
