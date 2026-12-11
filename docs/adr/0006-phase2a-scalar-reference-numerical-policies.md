# ADR 0006: Phase 2A Scalar Reference Architecture & Numerical Policies

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 2A — Scalar Tensor Operators

## Context

Phase 1 delivered immutable, reference-counted `Tensor` storage, checked layouts, zero-copy views, and RAII `MemoryLedger` accounting in `mnemosyne-core`. Phase 2A establishes a portable, 100% safe scalar numerical reference backend in `mnemosyne-cpu` verified against a deterministic PyTorch CPU oracle (`reference-python/`) before Phase 2B introduces runtime-dispatched AVX2/FMA and ARM64 NEON kernels or Phase 6 introduces Apple Metal kernels.

Several architectural and numerical questions require explicit decisions so later backends, tests, and documentation do not diverge silently:

1. How operator validation, ledger-backed output allocation, and raw kernel execution are separated to avoid circular crate dependencies and allow isolated kernel-only benchmarking without heap allocations inside timed hot loops.
2. How broadcasting behaves for zero-sized dimensions (`0` vs `1`), nonzero storage offsets, and output memory layout compared to PyTorch's `TensorIterator`.
3. Exact floating-point accumulation, edge-case (`NaN`, `+/-inf`), and trigonometry precision policies for `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope`, `matmul`, and `matvec`.
4. How `rust-toolchain.toml` and `reference-python/` pin exact Rust and Python dependencies across Windows x86-64 and macOS ARM64.

## Decision

### 1. Four-Layer Operator & Kernel Split (Safe Rust Preserved)

Operator execution keeps `unsafe_code = "deny"` across the workspace and separates four responsibilities:

1. **Metadata & Storage (`mnemosyne-core`):** `broadcast_shapes`, `Layout::broadcast_strides_for`, stack-backed `LayoutOdometer`, and `Tensor::from_f32_writer` (plus `DType::I32` storage via `Tensor::from_vec_i32`).
2. **Validation (`mnemosyne_cpu::kernels::scalar::validate_*`):** Validates device (`Device::Cpu`), `DType` (`F32`, and `I32` for indices/position IDs), shapes, axes, parameters (finite `eps > 0`, even nonzero `rotary_dim <= head_dim`, finite `base_theta > 0`, non-negative position IDs), and checked output element/byte arithmetic before allocating output storage.
3. **Ledger-First Output Allocation (`mnemosyne_cpu::ops::*`):** Calls `Tensor::from_f32_writer(out_shape, category, ledger, |out| kernel_into(..., out))`. `CpuStorage::allocate_f32_with` reserves output capacity in `MemoryLedger` **before** constructing the output buffer and only passes `&mut [f32]` to the kernel; if the kernel fails (e.g. out-of-range embedding token ID), `MemoryReservation` drops automatically and rolls back the ledger reservation with zero leaked bytes.
4. **Pure Slice Kernels (`mnemosyne_cpu::kernels::scalar::*_into`):** Take `&Tensor` inputs plus a caller-provided `&mut [f32]` contiguous row-major output slice, never materialize non-contiguous or transposed inputs into temporary buffers, never read input elements when any output dimension is `0`, and allocate zero heap memory in elementwise/reduction/matmul hot loops.

Future AVX2/FMA (`x86_64`) and NEON (`aarch64`) kernels in Phase 2B will plug in behind this same `*_into` slice interface while falling back to `kernels::scalar::*_into` when features are absent or tensors are non-contiguous.

### 2. Right-Aligned Broadcasting & Contiguous Row-Major Outputs

- `broadcast_shapes(lhs, rhs)` aligns dimensions from the right; missing leading dimensions are treated as `1`, equal dimensions preserve their value, `(1, d)` or `(d, 1)` produces `d`, and crucially **`(0, 1)` or `(1, 0)` produces `0`** (matching NumPy/PyTorch), never `max(lhs, rhs) == 1`. Incompatible nonzero dimensions return `MnemosyneError::IncompatibleShape`.
- Broadcast inputs are traversed via `Layout::broadcast_strides_for(&target_shape)`, which sets stride `0` for any dimension of size `1` (or synthesized leading dimension) so inputs are never physically expanded.
- Unlike PyTorch's `TensorIterator` (which sometimes preserves transposed input strides on broadcast outputs, e.g., scalar `+ mat.T`), all `ops::*` in Phase 2A emit dense row-major contiguous outputs (`Strides::row_major`). This keeps `Tensor::from_f32_writer` simple, deterministic, and directly compatible with downstream contiguous kernels; the PyTorch oracle validates logical values and contiguous output strides.

### 3. Documented Numerical Policies (`F32` Reference)

- **`add` / `mul`:** IEEE-754 `f32` `+` and `*` over strided/broadcast offsets (`atol = 1e-6`, `rtol = 1e-5`, bit-exact for standard finite inputs).
- **`silu` (`silu_f32`):** Two-branch stable sigmoid matching PyTorch `F.silu`:
  - `x.is_nan()` -> `NaN`
  - `x >= 0.0` -> `x / (1.0 + (-x).exp())` (`+inf` -> `+inf`, avoids `x.exp()` overflow)
  - `x < 0.0` -> `let ex = x.exp(); x * (ex / (1.0 + ex))` (`-inf * 0.0` -> `NaN`, `-1000.0` -> `-0.0`).
- **`rmsnorm`:** Normalizes over the final dimension (`rank >= 1`, `last_dim > 0`, `eps` finite and `> 0.0`), with optional 1D learned scale `weight: Option<&Tensor>`. Computes `sum_sq = sum_j(x_j^2)` and `inv_rms = 1.0 / (sum_sq / D + eps).sqrt()` in `f32` per fiber without normalizing out `NaN`. Weight gradient/scale is distinct from LayerNorm (no mean subtraction, no additive bias).
- **`softmax`:** Supports arbitrary `axis < rank`, non-contiguous fibers, and singleton/empty dimensions. Uses max-subtraction (`exp(x_i - max_val)`) without heap temporaries (reuses the output slice as scratch for unnormalized exponentials before multiplying by `1.0 / sum`). Matching PyTorch `F.softmax`, any fiber containing `NaN`, `+inf`, or all `-inf` fills that fiber's output with `NaN`; finite entries alongside `-inf` yield `0.0` at the `-inf` positions.
- **`embedding_lookup`:** Requires 2D `F32` `weight` (`[vocab_size, hidden_size]`), `I32` `indices` (arbitrary shape, no silent float-to-int cast), and `0 <= id < vocab_size` checked during kernel execution. Out-of-bounds token IDs fail with `MnemosyneError::InvalidParameter` and roll back the output reservation. Empty index shapes succeed with zero reads of `weight`.
- **`rope` (`RopeConfig::split_half`):** Expects `[batch, n_heads, seq_len, head_dim]` (`F32`), even nonzero `rotary_dim <= head_dim`, finite `base_theta > 0.0`, and `RopePairing::SplitHalf` (`(j, j + rotary_dim / 2)` for `j in 0..rotary_dim/2`, matching Llama/Qwen `rotate_half`; adjacent-pair interleaved rotation is out of scope until needed and will be an explicit variant). Unrotated tail channels `[rotary_dim..head_dim]` are copied unchanged. Frequencies `inv_freq_j = theta^(-2j / rotary_dim)` and angles `pos * inv_freq_j` are evaluated in **`f64`** and cast to `f32` `cos`/`sin` once per `(batch, seq, j)` across all heads—preventing `f32` phase drift at large `theta` (e.g., `1_000_000.0`) and high position offsets.
- **`matmul` / `matvec`:** `matmul` handles rank-2 `[M, K] x [K, N]` (including transposed weight views without copying, `M=0`/`N=0`, and `K=0` zero-fill) in deterministic `i, j, p` loop order with `f32` accumulation; batched rank >= 3 `matmul` is deferred to Phase 2B. `matvec` handles `[out_features, in_features] x [in_features]` directly as the `M = 1` autoregressive decode path.

### 4. Reproducibility Pinning

- `rust-toolchain.toml` pins exact toolchain `1.100.1` (`components = ["rustfmt", "clippy"]`).
- `reference-python/requirements.lock.txt` pins `numpy==2.5.4` and `torch==2.14.1` matching the verified local CPU environment.

## Consequences

- **Positive:** Every Phase 2B SIMD kernel (AVX2/FMA, NEON), Phase 3 Transformer layer, and Phase 6 Metal shader has a clean, ledger-safe, PyTorch-verified Rust scalar oracle (`*_into` and `ops::*`) with deterministic edge-case and non-finite behavior.
- **Trade-Offs:**
  - `matmul_into` uses naive `i, j, p` dot-product order; for row-major `[K, N]` `rhs`, inner-loop `rhs[p, j]` has stride `N`, making transposed `[N, K]` weights actually faster (~5.3 GFLOP/s vs ~4.4 GFLOP/s on i5-14600K) until Phase 2B adds cache-blocked / AVX2+FMA / NEON micro-kernels.
  - Because every `ops::*` call reserves and allocates a fresh `Vec<f32>` output buffer inside `MemoryLedger`, OS page-commit latency dominates small/medium elementwise end-to-end timings (`alloc_inclusive` vs `kernel_only`). This is measured directly in `phase2a_scalar` benchmarks and motivates pre-allocated scratch buffers or Phase 3+ arena/buffer reuse only when profiling justifies it.

## References

- `crates/mnemosyne-core/src/layout.rs` (`broadcast_shapes`, `Layout::broadcast_strides_for`, `LayoutOdometer`)
- `crates/mnemosyne-core/src/storage.rs` (`CpuStorage::allocate_f32_with`, `CpuStorage::from_vec_i32`)
- `crates/mnemosyne-cpu/src/kernels/scalar.rs`
- `crates/mnemosyne-cpu/src/ops.rs`
- `docs/methodology.md`
- `reference-python/mnemosyne_ref/phase2_oracle.py`
