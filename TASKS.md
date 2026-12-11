# Project Mnemosyne — Persistent Engineering Backlog (`TASKS.md`)

> Cross-machine continuity backlog enabling autonomous or interactive resumption on either **Work (Windows 11 x86-64, Intel Core i5-14600K)** or **Home (macOS ARM64, Apple Mac mini M4)**.
> Status values: `Pending` | `In Progress` | `Done`
> Verification values: `Pending` | `Verified (Windows x86-64)` | `Verified (macOS ARM64)` | `Verified (Both)`

---

## Phase 0 — Architecture & Workspace Foundation

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-001` | Workspace setup, lints (`unsafe_code = "deny"`), CI, & architecture docs | — | `Cargo.toml`, `rustfmt.toml`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`, `GEMINI.md`, ADRs `0001–0004` pass fmt/clippy | `Done` | `Verified (Windows x86-64)` |
| `T-002` | Core metadata (`DType`, `Shape`, `Strides`, `Layout`, `Device`, `MnemosyneError`, `MemoryLedger`) | `T-001` | Checked shape/stride/overflow math, 16 GB budget tests (`phase0_invariants.rs`), & Phase 0 PyTorch oracle pass | `Done` | `Verified (Windows x86-64)` |
| `T-003` | CPU ISA probing (`mnemosyne-cpu`) & CLI (`info`, `self-check`) | `T-002` | Accurate runtime AVX2/FMA/NEON feature detection & passing CLI diagnostics | `Done` | `Verified (Windows x86-64)` |

## Phase 1 — Tensor Storage & Memory Runtime

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-101` | Safe RAII `CpuStorage` & `MemoryReservation` (`ADR 0005`) | `T-002` | `try_reserve_exact`, rollback on alloc fail, capacity tracking, automatic drop release | `Done` | `Verified (Windows x86-64)` |
| `T-102` | Immutable-storage `Tensor` & zero-copy views | `T-101` | `transpose`, `permute`, `narrow`, `slice`, `view`, `reshape`, `contiguous`, bounds checks | `Done` | `Verified (Windows x86-64)` |
| `T-103` | Phase 1 invariants, PyTorch parity, benchmarks, & `01-tensor-storage-and-arenas.md` | `T-102` | 12 memory invariants, 19 parity + 8 error cases, `proptest`, & `phase1_windows_x86_64.json` pass | `Done` | `Verified (Windows x86-64)` |

## Phase 2A — Scalar Tensor Operators

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-201` | Right-aligned `(0, 1) -> 0` `broadcast_shapes`, `LayoutOdometer`, `from_f32_writer`, & `I32` storage | `T-102` | Broadcast strides without expansion, zero-element safety, & mid-kernel reservation rollback pass | `Done` | `Verified (Windows x86-64)` |
| `T-202` | FP32 scalar kernels (`add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope`, `matmul`, `matvec`) | `T-201` | Safe `*_into` & `ops::*` match PyTorch `2.14.1` (39 parity + 18 error cases, non-finite & `proptest` suites) | `Done` | `Verified (Windows x86-64)` |
| `T-203` | Phase 2A benchmarks (`phase2a_scalar`), `ADR 0006`, `02-scalar-tensor-operators.md`, & toolchain pins | `T-202` | 66 release baseline rows recorded; `rustc 1.100.1` & `requirements.lock.txt` pinned; fmt/clippy/tests green | `Done` | `Verified (Windows x86-64)` |

## Phase 2B — Batched Matmul, Masking, Attention, & Composition

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-211` | Core `unsqueeze`, `squeeze`, & `cat` tensor ops | `T-201` | Zero-copy `unsqueeze`/`squeeze`, checked axis `cat` accounted in `MemoryLedger`, unit tests pass | `Done` | `Verified (Windows x86-64)` |
| `T-212` | Auxiliary scalar ops (`sub`, `div`, `scale`) & generalized rank >= 2 batched `matmul` | `T-202` | Broadcast batched `[..., M, K] x [..., K, N]` without copying transposed/broadcast weights; zero-size safe | `Done` | `Verified (Windows x86-64)` |
| `T-213` | Composition ops: `linear`, `causal_mask`, `repeat_kv`, & GQA `scaled_dot_product_attention` | `T-211`, `T-212` | Contiguous GQA `kv_head = q_head / n_rep`, no full `H_q`-expanded KV copy, causal masking & prefill/decode support | `Done` | `Verified (Windows x86-64)` |
| `T-214` | Phase 2B PyTorch oracle (`phase2b_oracle.py`), parity/property tests, & attention benchmarks | `T-213` | PyTorch parity (`F.scaled_dot_product_attention`, MHA/GQA, prefill/decode), causal invariance proptest, `phase2b_attention_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |
| `T-215` | `ADR 0007` & `docs/learning/02b-batched-matmul-masking-and-attention.md` | `T-214` | Complete mathematical, memory, attention KV layout, GQA bandwidth, & trade-off curriculum guide | `Done` | `Verified (Windows x86-64)` |

## Phase 3A — Profiling, Cache-Blocked Matmul, Locality, & Workspaces

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-301` | Cache-blocked `matmul_blocked_into` (`MC/KC/NC` + `i,p,j` + transposed `4x4` micro-kernel) & 4-row `matvec_blocked_into` | `T-212` | 100% safe Rust; matches scalar `matmul`/`matvec` within `atol=1e-4, rtol=1e-4` across prime/odd/boundary sizes | `Done` | `Verified (Windows x86-64)` |
| `T-302` | Contiguous fast `rmsnorm`/`softmax` paths & `MemoryLedger`-tracked `ScratchWorkspace` | `T-213` | Eliminates per-step heap re-allocations in iterative scratch usage while tracking `MemoryCategory::Scratch` | `Done` | `Verified (Windows x86-64)` |
| `T-303` | Equivalence tests, `phase3a_blocked` benchmarks, `ADR 0008`, & `03a-profiling-cache-blocking-and-locality.md` | `T-301`, `T-302` | Measurable `matmul`/`matvec` speedup over scalar recorded in `phase3a_blocked_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |

## Phase 3B — AVX2+FMA, ARM64 NEON, & Runtime Dispatch

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-311` | Isolated `x86_64` AVX2+FMA kernels (`simd_x86.rs`: `dot`, `matvec`, `matmul`, `rmsnorm`, `add`, `mul`) + `rayon` row parallelism | `T-301` | Narrow `#[allow(unsafe_code)]` with `// SAFETY:` comments; matches scalar within `docs/methodology.md` tolerances | `Done` | `Verified (Windows x86-64)` |
| `T-312` | Isolated `aarch64` NEON kernels (`simd_arm.rs`) compiled behind `target_arch = "aarch64"` | `T-301` | Clean code structure & `// SAFETY:` proofs; runtime verification flagged pending Home Mac mini M4 | `Done` | `Pending (macOS ARM64)` |
| `T-313` | Hardware-aware `KernelTier` / `ExecutionConfig` runtime dispatch & CLI tier/thread controls | `T-311`, `T-312` | Auto-selects `Avx2Fma` on x86-64 with safe fallback; `mnemosyne info` reports active dispatched tier | `Done` | `Verified (Windows x86-64)` |
| `T-314` | SIMD equivalence suite, multi-thread benchmarks (`phase3b_simd`), `ADR 0009`, & `03b-simd-avx2-neon-and-dispatch.md` | `T-313` | Zero parity regressions across Phase 0–2B + edge lengths; measured speedup recorded in `phase3b_simd_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |

## Phase 4 — Explicit Transformer Architecture in Rust (`mnemosyne-nn`)

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-401` | `mnemosyne-nn` crate setup (`TransformerConfig` for `Llama` & `Qwen2`) & `KvCache` (`MemoryCategory::KvCache`) | `T-313` | Pre-allocated KV cache avoids per-token reallocation & tracks KV capacity cleanly in `MemoryLedger` | `Done` | `Verified (Windows x86-64)` |
| `T-402` | Explicit `Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`, `DecoderLayer`, `TransformerModel`, & `ForwardTrace` | `T-213`, `T-401` | Tied embeddings share `Arc` storage (`0` duplicate bytes); prefill & single-token decode paths implemented | `Done` | `Verified (Windows x86-64)` |
| `T-403` | PyTorch tiny-model parity (`Llama` + `Qwen2`), KV-cache vs full-recompute check, tight-budget test, & CLI `verify-tiny` | `T-402` | Prefill & decode logits match PyTorch (`atol=5e-4, rtol=5e-4`, KL `< 1e-6`, 100% greedy token match) | `Done` | `Verified (Windows x86-64)` |
| `T-404` | `ADR 0010` & `docs/learning/04-transformer-architecture-and-kv-cache.md` | `T-403` | Complete architecture & KV-cache math/memory guide | `Done` | `Verified (Windows x86-64)` |

## Phase 5 — Real Model Loading, Tokenization, Generation, & CLI Inference

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-501` | `mnemosyne-models` crate: streaming `Safetensors` reader (`F32`/`BF16`/`F16`, single & sharded) | `T-402` | Zero-`unsafe` streaming reader charges weights directly to `MemoryLedger` (`MemoryCategory::Weights`) | `Done` | `Verified (Windows x86-64)` |
| `T-502` | Hugging Face `config.json` / weight mapper (`Llama` & `Qwen2`), & pure-Rust BPE `Tokenizer` integration | `T-501` | Loads HF directories cleanly, validates tensor shapes/missing keys, encodes/decodes UTF-8 tokens | `Done` | `Verified (Windows x86-64)` |
| `T-503` | Autoregressive generation loop (greedy + seeded top-k/top-p sampling, streaming callback, metrics) & CLI `run` / `inspect-model` | `T-502` | Live token streaming, TTFT/prefill/decode tok/s telemetry, `MemoryLedger` & tight-budget handling | `Done` | `Verified (Windows x86-64)` |
| `T-504` | CI-safe synthetic Phase 5 loading/tokenization/generation integration test (`tests/phase5_model_loading.rs`) | `T-503` | Exercises `BF16`/`F16`/`F32` `.safetensors` + `config.json` + minimal WordLevel/BPE tokenizer offline | `Done` | `Verified (Windows x86-64)` |
| `T-505` | Real pretrained model verification & benchmarks (`HuggingFaceTB/SmolLM2-135M-Instruct` vs pinned HF `transformers`) | `T-503` | Tokenizer, intermediate layer activations, logits, & 16-token greedy generation match HF; RSS & throughput recorded | `Done` | `Verified (Windows x86-64)` |
| `T-506` | `ADR 0011`, `05-model-loading-tokenization-and-generation.md`, final docs, & Phase 5 milestone verification | `T-504`, `T-505` | Full workspace fmt/clippy/tests/oracles pass; zero weights committed; ready for macOS ARM64 & Phase 6 | `Done` | `Verified (Windows x86-64)` |
