# Correctness & Benchmark Methodology

This document defines how Project Mnemosyne verifies **numerical correctness**
and measures **hardware performance** without silent errors or fabricated numbers.

---

## 1. Correctness Methodology

### 1.1 Three-Tier Verification Chain

Every numerical operator and model layer passes through three verification tiers:

1. **Tier 1 — Python / PyTorch Reference Oracle (`reference-python/`):**
   - Executed in deterministic CPU mode (`torch.use_deterministic_algorithms(True)`).
   - Uses `float64` (for reference stability checks) and `float32` (for direct kernel parity).
   - Generates reproducible binary/JSON test fixtures or compares outputs directly.
2. **Tier 2 — Rust Scalar Reference (`mnemosyne-cpu` scalar path):**
   - Clean, readable, branch-predictable Rust loops implementing the exact mathematical definition.
   - Must pass Tier 1 parity before any SIMD or GPU kernel is written.
3. **Tier 3 — Optimized Backends (AVX2/FMA, NEON, Apple Metal, Quantized):**
   - Must match Tier 2 (and Tier 1) within the tolerances below across randomized shapes, non-multiple-of-SIMD-width edge cases (e.g., `N = 1, 7, 15, 17, 63, 65, 129`), and non-contiguous views.

### 1.2 Numerical Tolerance Policy

Floating-point arithmetic is non-associative; FMA and reduction order affect rounding.
All comparisons check both maximum absolute error (`max_abs = max(|a - b|)`) and
maximum relative error (`max_rel = max(|a - b| / max(|b|, eps_floor))`):

| Operation / Regime | DType | Max Abs Tol (`atol`) | Max Rel Tol (`rtol`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `embedding_lookup` | `F32` (weight) / `I32` (idx) | `0` (exact) | `0` (exact) | Bit-exact row gather with bounds checks (`0 <= id < vocab_size`) |
| Elementwise (`add`, `mul`, `silu`) | `F32` | `1e-6` | `1e-5` | Exact bit-equality checked for `add`/`mul`; non-finite edge cases tested separately |
| Reduction (`rmsnorm`, `softmax`) | `F32` | `1e-5` | `1e-4` | Accumulation in `f32`/`f64`, never `f16`; `NaN`/`+/-inf` checked separately |
| Positional (`rope` SplitHalf) | `F32` | `1e-5` | `1e-4` | Frequencies/angles evaluated in `f64` then cast to `f32` `cos`/`sin` |
| `matmul` / `matvec` (`K <= 4096`) | `F32` | `1e-4` | `1e-4` | Scales proportionally with $\sqrt{K} \cdot u_{f32}$ for larger $K$ |
| `F16` / `BF16` operators | `F16` / `BF16` | `1e-2` (`F16`), `2e-2` (`BF16`) | `1e-2` / `2e-2` | Accumulate internally in `F32` |
| End-to-end tiny Transformer logits | `F32` | `5e-4` | `5e-4` | Plus `argmax` top-1 token identity and KL divergence $< 10^{-6}$ |
| Quantized Weights / KV Cache (Phases 7, 10, 11) | `Q8`/`Q4`/KIVI/SnapKV | N/A (lossy) | N/A (lossy) | Measured via logit cosine similarity ($\ge 0.99$), top-k overlap, KL div, and WikiText perplexity delta vs `F16`/`F32` baseline |

### 1.3 Mandatory Numerical Hygiene

- **No silent NaN/Inf & Separate Edge-Case Handling:** Finite workloads assert `!val.is_nan() && !val.is_infinite()` on every output element. Deliberate non-finite edge-case fixtures (`NaN`, `+inf`, `-inf`, all-masked `softmax` rows) are validated separately via exact IEEE category matching (`is_nan()` / sign of infinity) rather than conflating them with finite `atol`/`rtol` error metrics.
- **No silent narrowing:** Explicit conversions only; integer index/byte math uses `checked_mul`/`checked_add`.
- **Edge-case matrix:** Every kernel test suite covers empty tensors (`0` dim), scalars (`[]`), prime/odd sizes, `(0, 1) -> 0` broadcasting, extreme logits (`[-1e4, 1e4]`) in `softmax` and `rmsnorm`, and strided/transposed inputs.

---

## 2. Benchmark Methodology

### 2.1 Environment & Reproducibility Rules

1. **Release builds only:** Measure with `cargo bench` or `cargo run --release`, never debug builds.
2. **Record exact metadata:** Every benchmark JSON emitted in `benchmarks/results/` must validate against `benchmarks/schema/benchmark_record.schema.json` (git commit, dirty flag, OS, CPU model, logical cores, RAM, active backend, kernel tier, memory budget).
3. **Never fabricate or extrapolate:** Unmeasured numbers must never be written into docs or `DEVLOG.md`.

### 2.2 Hardware-Specific Measurement Discipline

- **Work Machine (Intel Core i5-14600K, Windows 11, 16 GB RAM):**
  - Hybrid P-core + E-core topology (14C / 20T). Record thread count explicitly (e.g., `threads = 1`, `threads = 6` P-cores, `threads = all`) and check variance caused by Windows background tasks or thermal boost decay.
- **Home Machine (Apple Mac mini M4, macOS ARM64, 16 GB unified memory):**
  - Unified memory shared between CPU and Metal GPU; record `process_rss_peak_bytes` alongside `MemoryLedger` tracked bytes so unified-memory pressure and swap activity (`vm_stat`) are visible.

### 2.3 Statistical Reporting & Roofline Metrics

- **Protocol:** Fixed warmup iterations (e.g., 5–10 warmup runs to populate instruction caches and stabilize clocks) followed by $N \ge 20$ timed iterations (or Criterion statistical sampling).
- **Latency stats:** Report `median`, `p95`, `min`, and `max` — never only `min`.
- **LLM Serving Metrics:**
  - **TTFT (Time To First Token):** Prefill latency in ms.
  - **TPOT (Time Per Output Token):** Autoregressive decode step latency in ms.
  - **Throughput:** Prefill tok/s and Decode tok/s.
  - **Bandwidth Utilization:** Achieved memory bandwidth $(\text{bytes moved} / \text{time})$ compared against host DRAM/unified memory ceiling to distinguish memory-bound decode from compute-bound prefill.
  - **Memory Fidelity:** `MemoryLedger::snapshot().peak_bytes` vs OS `RSS` peak, verifying budget adherence.
