# ADR 0009: Phase 3B Isolated SIMD Leaf Modules, Runtime Dispatch, & `rayon` Parallelism

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 3B — AVX2+FMA, ARM64 NEON, & Runtime Dispatch

## Context

Phase 3A demonstrated 3.7x–9.8x speedups purely via safe cache blocking (`24.9–26.0 GFLOP/s`), leaving explicit 8-wide FMA vector instructions (`AVX2+FMA` on Intel x86-64, 4-wide `NEON` on Apple Silicon ARM64) and multi-core CPU parallelism untapped. Simultaneously, Project Mnemosyne preserves `[workspace.lints.rust] unsafe_code = "deny"` and requires zero platform breakage between Windows x86-64 and macOS ARM64.

## Decision

1. **Workspace `unsafe_code = "deny"` Preserved via Isolated Leaf Modules:**
   - Only `crates/mnemosyne-cpu/src/kernels/simd_x86.rs` (`#[cfg(target_arch = "x86_64")]`) and `crates/mnemosyne-cpu/src/kernels/simd_arm.rs` (`#[cfg(target_arch = "aarch64")]`) carry `#![allow(unsafe_code)]`.
   - Every intrinsic and pointer offset sits behind an explicit `// SAFETY:` invariant proof, uses unaligned vector loads/stores (`_mm256_loadu_ps` / `_mm256_storeu_ps`, `vld1q_f32` / `vst1q_f32`) honest with natural `f32` alignment (ADR 0005), and exposes safe public wrapper functions to `dispatch.rs` (keeping `dispatch.rs` and `ops.rs` 100% safe Rust).
2. **Hardware-Aware Runtime Dispatch (`crates/mnemosyne-cpu/src/dispatch.rs`):**
   - `KernelTier` (`ScalarReference`, `BlockedSafe`, `Avx2Fma`, `ArmNeon`) and `ExecutionConfig { tier, num_threads }`.
   - Caches `detect_cpu_features()` via `OnceLock`, selects `Avx2Fma` when `avx2 && fma` are present on `x86_64`, `ArmNeon` when `neon` is present on `aarch64`, and falls back safely to `BlockedSafe` / `ScalarReference` for non-contiguous layouts or absent ISA features.
   - `with_execution_pool` bypasses `rayon` completely when `num_threads == Some(1)` (zero synchronization overhead for single-thread latency or tiny kernels below work thresholds: `65_536` elements for `matvec`, `262_144` FLOPs for `matmul`).
   - Exposes reusable slice primitives `dot_f32` and `axpy_f32` for downstream attention and KV-cache decode loops (Phase 4).
3. **ARM64 Verification Honesty:**
   - `simd_arm.rs` implements complete NEON kernels for `dot`, `axpy`, `add`, `mul`, `rmsnorm`, `matvec`, and `matmul` behind `#[cfg(target_arch = "aarch64")]`; runtime execution and benchmarks on Apple Mac mini M4 remain explicitly marked pending until tested on ARM64 hardware.

## Consequences

- **Positive:** Measured 60x (`matmul_128x576x1536_T`: 4.83 -> 289.58 GFLOP/s), 53x (`matmul_512`: 3.73 -> 198.33 GFLOP/s), and 30.6x (`matvec_1536x576`: 2.66 -> 81.36 GFLOP/s) speedups over Phase 2A scalar on `i5-14600K`, while saturation of `matvec_4096x4096` at `22.54 GFLOP/s` (`~45.1 GB/s`) empirically hits host DRAM bandwidth. All Phase 0–3A PyTorch parity tests pass under active `x86_64-avx2-fma` dispatch.

## References

- `crates/mnemosyne-cpu/src/kernels/simd_x86.rs`
- `crates/mnemosyne-cpu/src/kernels/simd_arm.rs`
- `crates/mnemosyne-cpu/src/dispatch.rs`
- `tests/phase3b_simd_equivalence.rs`
- `benchmarks/baselines/phase3b_simd_windows_x86_64.json`
