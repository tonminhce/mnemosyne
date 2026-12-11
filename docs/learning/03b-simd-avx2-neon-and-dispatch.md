# 03b — AVX2+FMA, ARM64 NEON, Runtime Dispatch, and Hybrid-Core Parallelism

> **Phase:** Phase 3B (`mnemosyne-cpu`)
> **Prerequisite Reading:**
> [03a — Profiling, Cache Blocking, and Locality](03a-profiling-cache-blocking-and-locality.md)

Phase 3A maximized single-core locality in safe Rust (~25–28 GFLOP/s). Phase 3B unlocks **explicit data-level parallelism (SIMD)** and **multi-core thread parallelism (`rayon`)** while confining every `unsafe` intrinsic cleanly inside two leaf modules (`simd_x86.rs` and `simd_arm.rs`).

---

## 1. Vector Widths & Hardware Instruction Sets

| Feature | Work Host (`Intel i5-14600K`, x86-64) | Home Host (`Apple M4`, ARM64) |
| :--- | :--- | :--- |
| Register width | **256 bits (`__m256` = 8 x `f32`)** | **128 bits (`float32x4_t` = 4 x `f32`)** |
| Architectural SIMD regs | 16 (`ymm0`–`ymm15`) | 32 (`v0`–`v31`) |
| Fused Multiply-Add | `_mm256_fmadd_ps(a, b, c)` ($a \cdot b + c$, 1 rounding!) | `vfmaq_f32(c, a, b)` ($c + a \cdot b$, 1 rounding!) |
| Peak single-core vector throughput | ~16 FLOP/cycle/port x 2 FMA ports | Higher execution width per core (out-of-order M4) |
| Hybrid core topology | 6 P-cores (12T) + 8 E-cores (8T) = 20T | P-cores + E-cores on unified 16 GB LPDDR memory |

Notice Fused Multiply-Add (`FMA`) performs $a \cdot b + c$ with **one final rounding** rather than separate multiply-then-add rounding. That improves precision AND halves latency per multiply-accumulate, while shifting `f32` outputs within our documented `atol = 1e-4, rtol = 1e-4` matmul tolerance vs scalar.

---

## 2. Kernel Designs in `simd_x86.rs` & `simd_arm.rs`

1. **4-Accumulator Unrolled Dot Product (`dot_f32_avx2_fma_unchecked` / `dot_f32_neon_unchecked`):**
   - Processes 32 floats/iteration on AVX2 (`4 x __m256`) and 16 floats/iteration on NEON (`4 x float32x4_t`).
   - Why 4 vector accumulators? `_mm256_fmadd_ps` still has a ~4-cycle latency; rotating 4 independent registers `acc0..acc3` keeps both FMA execution pipelines fed simultaneously while reading sequential cache lines!
2. **Transposed Weight Matrix Multiply (`matmul_2d_transposed_rhs`):**
   - Each weight row (`[out_features, in_features]`) streams sequentially in L1/L2 cache; 4 output columns share the same loaded `__m256` activation chunk `va`, achieving `1 load : 4 vector FMAs`.
3. **4-Row `matvec` + Threshold-Gated `rayon`:**
   - Below `65,536` weights (`matvec`) or `262,144` FLOPs (`matmul`), parallelizing across `rayon` threads loses to barrier wake-up latency (~10–25 us). Above those thresholds, `par_chunks_mut` splits disjoint output rows across threads with zero false sharing or mutex contention.

---

## 3. Measured Phase 3B Scaling & Bandwidth Ceiling (`i5-14600K`)

Measured in [`benchmarks/baselines/phase3b_simd_windows_x86_64.json`](../../benchmarks/baselines/phase3b_simd_windows_x86_64.json):

| Workload | `scalar` (1T) | `blocked` (1T) | `avx2+fma` (1T) | `avx2+fma` (6T) | `avx2+fma` (20T) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `matmul_256x256x256` | `7993 us (4.20 GF/s)` | `1179 us (28.5 GF/s)` | `1064 us (31.6 GF/s)` | **`335 us (100.2 GF/s)`** | `409 us (82.0 GF/s)` |
| `matmul_512x512x512` | `71984 us (3.73 GF/s)` | `9847 us (27.3 GF/s)` | `7229 us (37.1 GF/s)` | `2331 us (115.2 GF/s)` | **`1353 us (198.3 GF/s)`** |
| `matmul_128x576x1536_T` | `46857 us (4.83 GF/s)` | `8180 us (27.7 GF/s)` | `4786 us (47.3 GF/s)` | `1258 us (180.0 GF/s)` | **`782 us (289.6 GF/s)`** |
| `matvec_1536x576` *(cache)* | `666 us (2.66 GF/s)` | `231 us (7.67 GF/s)` | `52.8 us (33.5 GF/s)` | `56.5 us (31.4 GF/s)` | **`21.8 us (81.4 GF/s)`** |
| `matvec_4096x4096` *(DRAM)* | `7305 us (4.59 GF/s)` | `3240 us (10.4 GF/s)` | `1750 us (19.2 GF/s)` | `1506 us (22.3 GF/s)` | **`1488 us (22.5 GF/s)`** |

Look at three vital systems insights directly exposed in these measurements:
1. **Compute-bound prefill scales nearly linearly (`59.9x` total on `matmul_128x576x1536_T`!)** because $289.6\text{ GFLOP/s}$ stays well below DRAM saturation thanks to cache reuse.
2. **Thread pool overhead matters on medium sizes:** On `matmul_256x256x256` (`335 us` at `6T` vs `409 us` at `20T`), waking 20 threads across hybrid P+E cores hurts compared to 6 P-cores!
3. **Memory-bound decode hits the physical DRAM roof:** `matvec_4096x4096` reads $67.1\text{ MB}$ of FP32 weights once. Going from 1 thread (`1.75 ms`, `38.4 GB/s`) to 20 threads (`1.49 ms`, **`45.1 GB/s`**) yields only a `1.17x` gain because dual-channel DRAM—not core ALU compute—is saturated! Breaking that `1.49 ms` decode wall requires **weight quantization (Phase 7)** to shrink weight bytes $4\times\text{–}8\times$.

---

## 4. Safety Architecture & Cross-Platform Status

- **Isolation:** Zero `unsafe` lines appear in `dispatch.rs`, `ops.rs`, `blocked.rs`, or `mnemosyne-core`. Every vector intrinsic in [`simd_x86.rs`](../../crates/mnemosyne-cpu/src/kernels/simd_x86.rs) uses `_mm256_loadu_ps` / `_mm256_storeu_ps` after checking slice lengths and host CPUID flags.
- **ARM64 status:** [`simd_arm.rs`](../../crates/mnemosyne-cpu/src/kernels/simd_arm.rs) compiles on `aarch64` with matching NEON kernels; runtime testing & Apple Silicon unified-memory benchmarks remain **pending Home Mac mini M4**.

---

## Review Questions & Exercises

1. Why did `matmul_128x576x1536_T` speed up by **59.9x** with AVX2+FMA + 20 threads, while `matvec_4096x4096` improved only **4.9x** overall and only **1.17x** going from 1 thread to 20 threads?
2. Why does `with_execution_pool` avoid entering `rayon` when `num_threads == Some(1)`, and why does `dispatch` use `loadu` instead of `load` (`32-byte aligned`)?
3. **Exercise:** Run `phase3b_simd` benchmark on your Apple Mac mini M4 (or inspect `dispatch.rs`) and compare NEON 1T vs multi-core unified memory decode bandwidth on `matvec_4096x4096`.
