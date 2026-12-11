# ADR 0008: Phase 3A Safe Cache-Blocked Kernels & Scratch Workspace

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 3A — Profiling, Cache-Blocked Matmul, Locality, & Workspaces

## Context

Phase 2A/2B measured scalar `matmul` at ~2.6–5.3 GFLOP/s and `matvec` at ~2.6–5.3 GFLOP/s on `Intel(R) Core(TM) i5-14600K`, while repeated 256 KB–4 MB heap allocations in `alloc_inclusive` incurred tens to hundreds of microseconds of OS allocation overhead. Before introducing any `unsafe` SIMD intrinsics or multithreading in Phase 3B, we want maximum portable, safe Rust performance across both Windows x86-64 and Apple Silicon ARM64.

## Decision

1. **100% Safe Cache-Blocked Kernels (`crates/mnemosyne-cpu/src/kernels/blocked.rs`):**
   - **Row-major `matmul` (`[M, K] x [K, N]`):** Reorders `(i, j, p)` to `(j0, p0, i0)` cache blocks (`MC = 64, KC = 128, NC = 64`) with inner **`i, p, j`** loop order so `rhs[p, j0..j_end]` and `out[i, j0..j_end]` iterate sequentially with unit stride and auto-vectorize cleanly via slices.
   - **Transposed weight `matmul` (`[M, K] x [N, K].T`):** Uses a **4x4 register-blocked**, 4-way K-unrolled micro-kernel (`dot_4x4_tile`) plus `chunks_exact(4)` unit-stride remainder loops so weights stored in PyTorch/HuggingFace `[out_features, in_features]` order execute without copying or transposing buffers.
   - **4-row simultaneous `matvec`:** Evaluates 4 rows per pass (`acc0..acc3`) with 4-way K unrolling (`x[k..k+4]` reused across 4 rows in registers) to break single-accumulator FP addition latency chains and maximize L1d input reuse.
   - **Fast contiguous `rmsnorm`/`softmax` + safe strided fallback:** Tight contiguous slice paths delegate any arbitrary strided view transparently to `kernels::scalar`.
2. **Managed `ScratchWorkspace` (`crates/mnemosyne-cpu/src/workspace.rs`):**
   - Provides a reusable `Vec<f32>` buffer backed by an RAII `MemoryReservation` under `MemoryCategory::Scratch`, charging capacity growth atomically via `MemoryReservation::try_grow` and reusing memory with zero heap allocations on steady-state passes.

## Consequences

- **Positive:** Measured 3.7x–9.8x speedups on Windows x86-64 release benchmarks with zero `unsafe` code (`matmul_32x512x256_T`: 2.65 -> 26.01 GFLOP/s; `matmul_128x576x1536_T`: 3.01 -> 18.62 GFLOP/s; `matvec_4096x4096`: 2.65 -> 9.83 GFLOP/s; `scratch_65536_f32`: 7.26 -> 0.01 us) while preserving `atol=1e-4, rtol=1e-4` parity with `kernels::scalar`.
- **Remaining Gap:** Single-threaded safe loops still rely on compiler auto-vectorization and scalar tails for `dot_4x4_tile`; Phase 3B adds explicit runtime-dispatched AVX2+FMA / NEON intrinsics and multi-core `rayon` parallelism.

## References

- `crates/mnemosyne-cpu/src/kernels/blocked.rs`
- `crates/mnemosyne-cpu/src/workspace.rs`
- `tests/phase3a_blocked_equivalence.rs`
- `benchmarks/baselines/phase3a_blocked_windows_x86_64.json`
