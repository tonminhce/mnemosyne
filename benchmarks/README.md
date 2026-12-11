# Mnemosyne Benchmarks

All performance claims in Project Mnemosyne must follow the reproducible
measurement protocol defined in `docs/methodology.md`.

- `benchmarks/baselines/` stores committed, reproducible measured hardware baselines
  emitted directly by `cargo bench` binaries (never hand-edited or fabricated).
- `benchmarks/results/` is gitignored for ad-hoc local experiment JSON runs conforming
  to `benchmarks/schema/benchmark_record.schema.json`.

## Core Rules

1. **Zero Fabricated Numbers:** Never interpolate, estimate, or copy numbers
   across machines or commits.
2. **Release Builds Only:** All performance benchmarks run with `--release` / `cargo bench`
   and record exact `git_commit`, `rustc`, OS, CPU, and build profile metadata.
3. **Warmup & Distribution:** Report warmup iterations, timed sample count,
   `median`, `p95`, `min`, and `max` rather than cherry-picking a single run.
4. **Memory & Quality Together:** Memory-saving optimizations (quantization,
   KV eviction, adaptive budgets) must always be reported alongside output
   quality metrics (e.g., logit cosine similarity, KL divergence, or perplexity).

## Running Phase 1 Benchmarks

Recorded baseline: `benchmarks/baselines/phase1_windows_x86_64.json`.
Note on Phase 1 `tensor_from_vec` timing boundary: `tensor_from_vec` constructs/fills the input `Vec<f32>` **outside** the timed closure and times `Tensor::from_vec` ownership transfer, `MemoryLedger` reservation, and drop of the resulting `Tensor`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-core --bench phase1_runtime
```

## Running Phase 2A Scalar Benchmarks

Recorded baseline: `benchmarks/baselines/phase2a_scalar_windows_x86_64.json`.
`phase2a_scalar` reports two modes separately for every workload:
- `kernel_only`: times `mnemosyne_cpu::kernels::scalar::*_into` writing into a pre-allocated output slice (pure scalar kernel latency).
- `alloc_inclusive`: times `mnemosyne_cpu::ops::*` end-to-end, including `MemoryLedger` reservation, `Vec<f32>` output allocation, kernel execution, and drop.

*(Note: `cargo bench -p mnemosyne-cpu` executes with CWD `crates/mnemosyne-cpu/`, so pass an absolute path to `--write-baseline`.)*

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase2a_scalar -- --write-baseline "$PWD\benchmarks\baselines\phase2a_scalar_windows_x86_64.json"
```

## Running Phase 2B Attention & Batched Matmul Benchmarks

Recorded baseline: `benchmarks/baselines/phase2b_attention_windows_x86_64.json`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase2b_attention -- --write-baseline "$PWD\benchmarks\baselines\phase2b_attention_windows_x86_64.json"
```

## Running Phase 3A Cache-Blocked Benchmarks

Recorded baseline: `benchmarks/baselines/phase3a_blocked_windows_x86_64.json`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase3a_blocked -- --write-baseline "$PWD\benchmarks\baselines\phase3a_blocked_windows_x86_64.json"
```

## Running Phase 3B SIMD vs Blocked vs Scalar Benchmarks

Recorded baseline: `benchmarks/baselines/phase3b_simd_windows_x86_64.json` (records `scalar`, `blocked_1t`, `simd_1t`, `simd_6t`, and `simd_all` with exact thread counts).

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase3b_simd -- --write-baseline "$PWD\benchmarks\baselines\phase3b_simd_windows_x86_64.json"
```

## Running Phase 5 End-to-End `SmolLM2-135M-Instruct` Benchmarks

Recorded baseline: `benchmarks/baselines/phase5_smollm2_135m_windows_x86_64.json` (records cold Safetensors BF16->F32 streaming load time, TTFT, prefill tok/s, decode tok/s & TPOT ms/tok, `MemoryLedger` tracked peak bytes, and OS process `PeakWorkingSetSize` across `scalar`, `blocked`, and `simd` 1T/6T/default threads).

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --release -p mnemosyne-cli
python benchmarks\run_phase5_smollm2_bench.py --out "$PWD\benchmarks\baselines\phase5_smollm2_135m_windows_x86_64.json"
```
