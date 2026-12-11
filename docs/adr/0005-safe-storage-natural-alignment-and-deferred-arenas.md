# ADR 0005: Safe Storage, Natural Alignment Honesty, and Deferred Custom Arenas

- **Status:** Accepted
- **Date:** 2026-12-11
- **Deciders:** Project Mnemosyne

## Context

Phase 1 introduces `CpuStorage`, `Storage`, `MemoryReservation`, and `Tensor`.
Two design tensions arise immediately:
1. **SIMD Alignment vs `unsafe_code = "deny"`:** Achieving guaranteed 32-byte (AVX2) or 64-byte (cache-line / AVX-512) heap alignment in Rust requires either `std::alloc::alloc` with custom `Layout` (which is `unsafe`) or over-allocating + pointer-aligning a safe slice, whereas `Vec<T>` only guarantees `align_of::<T>()` (4 bytes for `f32`, 2 bytes for `f16`/`bf16`).
2. **Buffer Arena Reuse vs Simplicity:** Decode-loop arenas reduce OS allocator churn, but premature arena pooling before scalar kernels exist adds complexity and hides real allocator costs during Phase 1 baseline measurement.

## Decision

1. **100% Safe Phase 1 `CpuStorage` with Honest Natural Alignment:**
   - `CpuStorage` uses typed `Vec<T>` buffers (`F32`, `F16Bits`, `BF16Bits`, `I8`, `U8`, `I32`) under workspace-wide `unsafe_code = "deny"`.
   - `CpuStorage::alignment_bytes()` and `StorageDiagnostics::guaranteed_alignment_bytes` honestly report `DType::alignment()` (e.g., 4 bytes for `F32`), never claiming 32-byte or 64-byte alignment.
   - Fallible allocation uses `Vec::try_reserve_exact` paired with an RAII `MemoryReservation` guard so host allocation failure rolls back ledger accounting automatically.
2. **Explicit `MemoryLedger` Scope:**
   - `MemoryLedger` accounts for **managed backing buffer capacity** (`Vec::capacity() * element_size`), including allocator over-capacity via `MemoryReservation::try_grow`.
   - It is a managed runtime budget, **not** an OS RSS sandbox (it does not include heap metadata, stack frames, `Arc` control blocks, or tiny shape/stride metadata vectors).
3. **Defer Custom 64-Byte Aligned Allocator & Buffer Pool Arena:**
   - When Phase 2B (SIMD kernels) or Phase 6 (Metal page-aligned buffers) requires guaranteed 64-byte or page-aligned storage, a dedicated safety-reviewed leaf module (`#[allow(unsafe_code)]` with Miri/ASAN verification) and size-bucketed `BufferPool` will be introduced via a follow-up ADR.
   - Until then, scalar kernels and zero-copy views remain 100% safe Rust.

## Consequences

- **Positive:** Zero `unsafe` code across the entire Phase 1 workspace; accurate capacity accounting; zero leak risk via RAII `MemoryReservation`; clear separation between scalar correctness and future unsafe SIMD/allocator optimizations.
- **Negative / Trade-off:** Phase 2B SIMD kernels must either handle unaligned loads (`_mm256_loadu_ps`, `vld1q_f32`) or wait for the dedicated safety-reviewed aligned-allocator ADR.
