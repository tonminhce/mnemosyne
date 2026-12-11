# Project Mnemosyne

> A research-grade, memory-aware, observable LLM inference runtime written from scratch in Rust for commodity hardware.

Project Mnemosyne is an educational and research-driven systems engineering project focused on understanding and advancing LLM inference internals—tensor memory layouts, numerical stability, SIMD/GPU kernel execution, KV cache compression, and **adaptive inference under strict memory budgets**—without wrapping `llama.cpp` or relying on Python in the production runtime.

## Mission & Core Principles

- **Rust-first, CPU-first:** Portable scalar reference implementations first, followed by explicit x86-64/ARM64 SIMD kernels and optional Apple Metal acceleration.
- **Correctness before optimization:** Every operator and transformer block is verified against a deterministic PyTorch oracle (`reference-python/`) and scalar Rust reference.
- **Explicit everything:** Tensor shapes, strides, data types, device placement, memory budgets, and numerical errors are always explicit—never silently truncated or hidden behind magic defaults.
- **Memory as a first-class constraint:** Every allocation passes through `MemoryLedger` so the runtime can enforce hard memory ceilings and adapt precision, KV retention, tiling, and placement.
- **Reproducible science:** Zero fabricated benchmarks, zero unverified novelty claims, and full session-to-session continuity via `DEVLOG.md` and ADRs.

## Dual-Machine Target Hardware

Development alternates between two independent 16 GB machines (not clustered):

| Profile | Machine | CPU / ISA | Memory | GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Home** | Apple Mac mini M4 | ARM64 (Apple Silicon, NEON/FP16/DotProd) | 16 GB unified memory | Apple Metal GPU (Phase 6+) |
| **Work (Inspected)** | Windows 11 x86-64 | Intel Core i5-14600K (14C / 20T; AVX2, FMA, F16C, AVX-VNNI) | 15.77 GB RAM (~16 GB) | Integrated UHD 770 (treat as CPU-only) |

Both machines compile and run the exact same repository.

## Rust Ecosystem & Differentiation

In our [Technical Landscape Review](docs/landscape-review.md), we evaluate `candle`, `mistral.rs`, `burn`, `tract`, `ort`, `ratchet`, `kalosm`, `llama-cpp-2`, and `minfer`, alongside `llama.cpp`, `mlx`, `vllm`, `mini-sglang`, `KIVI`, `SnapKV`, `MInference`, and `FlexLLMGen`.

Mnemosyne differentiates itself by combining:
1. **Budget-first unified memory controller** (`MemoryLedger` + Phase 12 adaptive policy planner) tailored for 16 GB commodity hardware rather than datacenter HBM assumptions.
2. **Joint adaptation** across weight precision, KIVI-style KV quantization, SnapKV-style eviction, FlashAttention tiling, and CPU vs Metal placement.
3. **Three-tier numerical oracle verification** (PyTorch FP64/FP32 -> Rust scalar -> SIMD/Metal/quantized).
4. **First-class observability & learning curriculum** built into every phase (`docs/learning/`, `DEVLOG.md`, and future profiling studio).

## Repository Layout

```text
.
├── Cargo.toml                 # Workspace manifest & strict lint policy
├── rust-toolchain.toml        # Pinned stable toolchain + rustfmt + clippy
├── rustfmt.toml               # Formatting rules (edition 2024)
├── crates/
│   ├── mnemosyne-core/        # DType, Layout, broadcast_shapes, MemoryLedger, CpuStorage, Tensor
│   ├── mnemosyne-cpu/         # Host ISA dispatch + scalar ref, cache-blocked, & AVX2+FMA/NEON kernels
│   ├── mnemosyne-nn/          # Explicit Transformer architecture (Llama/Qwen2) & managed KvCache
│   ├── mnemosyne-models/      # Streaming Safetensors loader, BPE TextTokenizer, & generation loop
│   └── mnemosyne-cli/         # `mnemosyne` CLI (`info`, `self-check`, `verify-tiny`, `inspect-model`, `run`)
├── tests/                     # Integration, Phase 1–5 PyTorch/HF parity, & proptest suites
├── reference-python/          # Deterministic PyTorch/HF correctness oracle (`requirements.lock.txt`)
├── benchmarks/                # Benchmark protocol, JSON schema, & Windows x86-64 baselines
│   ├── baselines/             # phase1, phase2a, phase2b, phase3a, phase3b, & phase5_smollm2_135m
├── docs/
│   ├── landscape-review.md    # Rust & systems LLM inference landscape analysis
│   ├── methodology.md         # Correctness tolerances & reproducible benchmark rules
│   ├── release-0.1-plan.md    # Detailed plan for Release v0.1.0 (Phases 1–3)
│   ├── adr/                   # Architecture Decision Records (0001–0011)
│   └── learning/              # Algorithm math, complexity, bandwidth, & hardware guides
├── .github/workflows/ci.yml   # Cross-platform CI (Linux, Windows, macOS ARM64)
├── ARCHITECTURE.md            # System architecture & portability contracts
├── ROADMAP.md                 # Phases 0–17 mapped to working releases
├── DEVLOG.md                  # Chronological engineering log for cross-machine continuity
├── AGENTS.md                  # Operational guide for coding agents
└── GEMINI.md                  # Gemini-specific collaboration guide
```

## Quickstart

### Windows (PowerShell 5.1)

```powershell
# If cargo is installed in %USERPROFILE%\.cargo\bin and not on default PATH:
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release
cargo bench -p mnemosyne-core --bench phase1_runtime
cargo bench -p mnemosyne-cpu --bench phase2a_scalar
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
cargo run -p mnemosyne-cli -- verify-tiny
# Optional with downloaded HF weights in models/SmolLM2-135M-Instruct:
cargo run --release -p mnemosyne-cli -- run --model-dir models/SmolLM2-135M-Instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0.0 --no-special-tokens
python reference-python/mnemosyne_ref/verify_env.py
python reference-python/mnemosyne_ref/phase1_oracle.py --check
python reference-python/mnemosyne_ref/phase2_oracle.py --check
python reference-python/mnemosyne_ref/phase2b_oracle.py --check
python reference-python/mnemosyne_ref/phase4_transformer_oracle.py --check
```

### macOS (Apple Silicon / zsh)

```zsh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release
cargo bench -p mnemosyne-core --bench phase1_runtime
cargo bench -p mnemosyne-cpu --bench phase2a_scalar
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
cargo run -p mnemosyne-cli -- verify-tiny
python3 reference-python/mnemosyne_ref/verify_env.py
python3 reference-python/mnemosyne_ref/phase1_oracle.py --check
python3 reference-python/mnemosyne_ref/phase2_oracle.py --check
python3 reference-python/mnemosyne_ref/phase2b_oracle.py --check
python3 reference-python/mnemosyne_ref/phase4_transformer_oracle.py --check
```

## Current Status: Phase 2A Complete (towards `v0.1.0`)

- **Phase 1:** Safe `CpuStorage`, `Storage`, `MemoryReservation` RAII accounting, immutable-storage `Tensor` + zero-copy views (`transpose`, `permute`, `narrow`, `slice`, `view`, `reshape`, `contiguous()`), PyTorch parity & property tests, and Windows x86-64 release baselines.
- **Phase 2A:** Portable 100% safe FP32 scalar reference operators in `mnemosyne-cpu` (`add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope` SplitHalf, rank-2 `matmul`, `matvec`), right-aligned `(0, 1) -> 0` broadcasting & `LayoutOdometer` strided iteration, `I32` tensor support, ledger-first `Tensor::from_f32_writer`, PyTorch parity & property tests, release baselines (`benchmarks/baselines/phase2a_scalar_windows_x86_64.json`), and `docs/learning/02-scalar-tensor-operators.md`. Tooling pinned via `rust-toolchain.toml` (`1.100.1`) and `reference-python/requirements.lock.txt`.
- **Next milestone:** **Phase 2B** ([Release 0.1 Plan](docs/release-0.1-plan.md)) — batched `matmul`, runtime-dispatched AVX2+FMA (x86-64) and NEON (ARM64) kernels + optional `rayon` parallelism verified against Phase 2A scalar reference.

## License

Dual-licensed under `Apache-2.0 OR MIT`. See [Landscape Review](docs/landscape-review.md) for license notes on external reference projects.
