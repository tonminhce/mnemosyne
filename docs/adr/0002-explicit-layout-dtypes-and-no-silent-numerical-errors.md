# ADR 0002: Explicit Tensor Layouts, DTypes, and No Silent Numerical Errors

- **Status:** Accepted
- **Date:** 2026-12-11
- **Deciders:** Project Mnemosyne

## Context

Silent tensor bugs—implicit broadcasting mistakes, stride miscalculations on transposed KV views, integer size overflows on large allocations, silent FP16-to-FP32 mismatches, and propagating NaNs—corrupt LLM outputs subtly and waste hours of debugging.

## Decision

1. **Decoupled `Shape`, Element `Strides`, and `DType` in `Layout`:**
   - `Strides` are always stored in **elements** (not bytes) and checked against `Shape::rank()` on construction.
   - `Layout::from_parts` eagerly verifies element counts and `required_storage_bytes()` using checked arithmetic (`checked_mul`, `checked_add`), returning `MnemosyneError::SizeOverflow` instead of wrapping.
2. **Zero-Copy Views Preserve Safety:** Operations like `Layout::transpose` swap dimensions and strides without copying memory, and `Layout::is_contiguous()` follows exact strided semantics (handling rank-0 scalars, zero-sized dimensions, and unit-length dimensions).
3. **No Fractional Byte Strides for Sub-Byte Quants:** `DType` covers scalar types (`F32`, `F16`, `BF16`, `I8`, `U8`, `I32`). Sub-byte block-quantized formats (`Q4_0`, KIVI 2-bit KV) will use dedicated block-layout descriptors in Phases 7 and 10.
4. **Explicit Error Propagation:** `MnemosyneError` surfaces every shape, axis, index, device, overflow, and memory-budget error via `Result<T>`.

## Consequences

- **Positive:** Invalid shapes/strides fail fast at metadata creation time; transposed/sliced views carry exact storage span bounds (`required_storage_bytes`).
- **Negative / Trade-off:** Callers must handle `Result` explicitly rather than relying on panicking unchecked tensor builders.
