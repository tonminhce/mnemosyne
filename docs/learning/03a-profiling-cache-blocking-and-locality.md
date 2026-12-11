# 03a — Profiling, Cache Blocking, Memory Locality, and Scratch Workspaces

> **Phase:** Phase 3A (`mnemosyne-cpu`)
> **Prerequisite Reading:**
> [02b — Batched Matmul, Masking, GQA, and SDPA](02b-batched-matmul-masking-and-attention.md)

Before reaching for assembly or `unsafe` SIMD intrinsics, the single largest multiplier in numerical systems performance is **data locality and loop structure**. In Phase 3A, purely by restructuring loop order, register reuse, and buffer lifetimes in **100% safe Rust**, `matmul` jumped from **2.65–3.91 GFLOP/s** to **18.6–26.0 GFLOP/s** (up to **9.8x speedup**) on a single core!

---

## 1. Mathematical Equivalence Under Loop Reordering

Matrix multiplication computes $C_{i,j} = \sum_{p=0}^{K-1} A_{i,p} B_{p,j}$. Mathematically, addition is associative and commutative, so we are free to tile $(i, j, p)$ into cache blocks $(i_0, p_0, j_0)$ or compute 4 rows simultaneously.

In IEEE-754 `f32`, changing accumulation order alters rounding by at most a few ULPs ($O(\sqrt{K} \cdot u_{f32})$), which is why our Phase 3A equivalence suite (`tests/phase3a_blocked_equivalence.rs`) verifies every boundary and prime dimension (`1, 3, 7, 15, 17, 63, 64, 65, 129, 256`) directly against `kernels::scalar` within `atol = 1e-4, rtol = 1e-4`.

---

## 2. Memory Representation & Cache Hierarchy Behavior

### Why Naive `i, j, p` Stalls
In naive `i, j, p` order over `[M, K] x [K, N]`:
- Inner loop `p` steps across `B[p, j]` with stride `N * 4` bytes (e.g., `2048 B` for $N=512$).
- Each `B[p, j]` load pulls an entire **64-byte cache line** into L1d (typical size 32–48 KB), uses **4 bytes**, and evicts earlier lines before column `j+1` runs!

### Cache-Blocked `(j0, p0, i0)` with Inner `i, p, j`
When we reorder to **`i, p, j`** inside tiles `(MC = 64, KC = 128, NC = 64)`:
1. Tile working set size:
   - $A_{\text{tile}}$: $64 \times 128 \times 4 = 32\text{ KB}$
   - $B_{\text{tile}}$: $128 \times 64 \times 4 = 32\text{ KB}$
   - $C_{\text{tile}}$: $64 \times 64 \times 4 = 16\text{ KB}$
   This fits cleanly within L1d/L2 caches of both Intel 14th Gen (48 KB L1d, 2 MB L2/core) and Apple M4!
2. Inside the innermost `j` loop (`c[i, j0..j_end] += a_val * b[p, j0..j_end]`): both `b` and `c` are contiguous **stride-1 slices**, eliminating bounds checks and allowing LLVM to emit packed vector loads/stores automatically.

### Transposed Weights (`[M, K] x [N, K].T`) — 4x4 Register Blocking
Hugging Face / Llama weights are stored as `[out_features, in_features]` ($[N, K]$). When transposed, **each column $j$ of $W^\top$ is a contiguous row $W[j, \cdot]$ along $K$**. Our 4x4 micro-kernel loads 4 values from $A$ rows ($a_0..a_3$) and 4 values from $W$ rows ($b_0..b_3$) in `p` (`8` loads -> `16` FMAs!), doubling arithmetic work per load.

### `matvec` — Breaking FP Add Latency Chains
A single `acc += w[k] * x[k]` accumulator has a **loop-carried dependency**: modern x86/ARM CPUs have ~4-cycle `fadd` latency, capping a single scalar accumulator at 1 op per 4 cycles even when L1 bandwidth is available! Unrolling 4 output rows simultaneously (`acc0..acc3`) by 4 `K` steps keeps `x[k..k+4]` in 4 registers and feeds 4 independent addition chains across rows.

---

## 3. Measured Phase 3A Speedups (`i5-14600K`, Release, Single-Thread Safe Rust)

Measured in [`benchmarks/baselines/phase3a_blocked_windows_x86_64.json`](../../benchmarks/baselines/phase3a_blocked_windows_x86_64.json):

| Workload | Scalar Med (us) | Blocked Med (us) | Blocked GFLOP/s | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `matmul_128x128x128` | `1072.35` | `168.25` | `24.93` | **6.37x** |
| `matmul_256x256x256` | `11614.10` | `1507.65` | `22.26` | **7.70x** |
| `matmul_512x512x512` | `75188.15` | `20009.40` | `13.42` | **3.76x** |
| `matmul_32x512x256_T` | `3167.20` | `322.55` | `26.01` | **9.82x** |
| `matmul_128x576x1536_T` *(SmolLM2 MLP)* | `75311.25` | `12163.80` | `18.62` | **6.19x** |
| `matvec_1024x1024` | `795.10` | `273.10` | `7.68` | **2.91x** |
| `matvec_4096x4096` | `12674.80` | `3414.50` | `9.83` | **3.71x** |
| `scratch_65536_f32` (`fresh` vs `workspace`) | `7.26` | `0.01` | — | **~726x** |

---

## 4. `ScratchWorkspace` & Memory Accounting

Repeated temporary `Vec<f32>` allocations force the OS allocator to reserve, fault in zero-filled pages, and unmap memory on every layer or attention step. [`ScratchWorkspace`](../../crates/mnemosyne-cpu/src/workspace.rs) holds an RAII `MemoryReservation` under `MemoryCategory::Scratch`, charges incremental capacity growth atomically via `try_grow`, and reuses the same memory slice at `0.01 us` per step while still honoring strict `MemoryBudget` limits.

---

## 5. Trade-Offs & Next Steps (Phase 3B)

- **Trade-off:** `matmul_512x512x512` (`13.42 GFLOP/s`) drops below `256x256x256` (`22.26 GFLOP/s`) because without packing `B` tiles or multi-row explicit SIMD registers (`4x8` `__m256` FMA registers), TLB/associativity misses still appear when `K` and `N` grow past 512 on a single thread.
- **Next (Phase 3B):** Explicit `x86_64` AVX2+FMA and `aarch64` NEON kernels plus `rayon` multi-core parallelization will push `matmul` and `matvec` well beyond single-core limits.

---

## Review Questions & Exercises

1. Why does `KC=128, NC=64, MC=64` keep `B_tile` + `C_tile` comfortably inside a 48 KB–64 KB L1/L2 cache? What happens if `MC = KC = NC = 512`?
2. Why did `matvec_blocked_into` unroll across **rows** (`row..row+4`) in addition to `K` (`k..k+4`)? How many `x_data` reads occur per 4 weight rows?
3. **Exercise:** Modify `ScratchWorkspace` capacity test in `tests/phase3a_blocked_equivalence.rs` to observe peak `MemoryLedger::snapshot().scratch_bytes` across a sequence `[1024, 256, 4096, 128]` elements.
