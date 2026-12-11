# Release `v0.1.0` Implementation Plan (Phases 1–3)

**Goal:** Deliver a verified, pure-Rust CPU tensor engine and tiny Llama-style
Transformer forward pass passing strict PyTorch numerical parity on both
Windows x86-64 and macOS ARM64.

---

## Phase 1 — Tensor Runtime & Memory Runtime *(Complete)*

### Deliverables (`mnemosyne-core`)
1. **Safe Owned `CpuStorage` & `Storage`:**
   - 100% safe typed `Vec<T>` storage (`F32` prioritized, extensible storage variants for `F16`, `BF16`, `I8`, `U8`, `I32`) under workspace `unsafe_code = "deny"`.
   - Honest natural alignment (`DType::alignment()`, e.g., 4 bytes for `F32`). Custom 64-byte aligned allocators and size-bucketed buffer arenas are deferred to a dedicated safety-reviewed phase per **ADR 0005**.
   - Integration with `MemoryLedger`: `MemoryReservation` RAII guard reserves backing capacity via `try_reserve_exact`, rolls back automatically on allocation failure, and releases automatically on drop of the final owner.
2. **`Tensor` Type & View Operations:**
   - Immutable shared storage `Tensor { storage: Arc<Storage>, layout: Layout }`.
   - Zero-copy view ops: `transpose`, `permute`, `narrow`, `slice` (positive unsigned step), `view` (rejects stride-incompatible layouts), `reshape` (zero-copy when compatible, materializes when required), and `contiguous()` (no-op clone when already contiguous).
   - Broadcasting shape validation (`broadcast_shapes`) deferred to Phase 2 alongside binary elementwise kernels.

### Acceptance Criteria (Phase 1 Gate — Passed on Windows x86-64)
- All 12 memory accounting invariants verified (including concurrent reservation/release and `try_reserve_exact` rollback).
- 19 PyTorch parity cases + 8 PyTorch error cases + 64-case `proptest` view/ledger invariants passed (`tests/phase1_pytorch_parity.rs`, `tests/phase1_memory_and_properties.rs`).
- Phase 1 release baselines recorded (`benchmarks/baselines/phase1_windows_x86_64.json`).
- Learning doc written: `docs/learning/01-tensor-storage-and-arenas.md`.

---

## Phase 2 — CPU Scalar & SIMD Kernels

### Stage 2A: Scalar Reference Kernels *(Complete on Windows x86-64)*
Implemented clean safe FP32 scalar loops in `mnemosyne-cpu::kernels::scalar` and ledger-tracked `mnemosyne-cpu::ops` (per **ADR 0006**):
- Elementwise binary/unary: `add`, `mul` (right-aligned `(0, 1) -> 0` broadcasting without physical expansion via `broadcast_shapes` + `LayoutOdometer`), and numerically stable two-branch `silu`.
- Reductions & normalization: `rmsnorm` (sum-of-squares in `f32`, finite `eps > 0`, optional 1D scale), `softmax` (arbitrary `axis`, 3-pass max-subtraction without heap temporaries, matching PyTorch `NaN`/`+/-inf` fiber behavior).
- Positional encoding & embeddings: `embedding_lookup` (`I32` indices with bounds checks and ledger rollback), `rope` (`RopePairing::SplitHalf`, `f64` frequency/trig precision, `Offset` and `Ids` position modes).
- Matrix multiplication: rank-2 `matmul` (`[M, K] x [K, N]` supporting strided/transposed weights without copying, `K=0` zero-fill) and `matvec` (`[out_features, in_features] x [in_features]` decode path). Batched rank >= 3 `matmul` and `sub`/`div`/`scale`/`gelu` deferred cleanly to Phase 2B as needed.

Verified against PyTorch `2.14.1+cpu`: **39 PyTorch parity cases + 18 error cases**, property tests & memory rollback tests (`tests/phase2a_pytorch_parity.rs`, `tests/phase2a_memory_and_properties.rs`), release baselines (`benchmarks/baselines/phase2a_scalar_windows_x86_64.json`), and learning guide `docs/learning/02-scalar-tensor-operators.md`.

### Stage 2B: Portable SIMD Acceleration *(Next)*
Only after Stage 2A passes all PyTorch parity tests:
- Add batched rank >= 3 `matmul` and any auxiliary elementwise ops needed for Phase 3.
- `x86_64` kernels (runtime-dispatched via `CpuFeatures`): AVX2 + FMA `dot_f32`, `matvec_f32`, `blocked_matmul_f32`, `rmsnorm_f32`, `softmax_f32`.
- `aarch64` kernels (runtime-dispatched): NEON `dot_f32`, `matvec_f32`, `blocked_matmul_f32`, `rmsnorm_f32`, `softmax_f32`.
- Multi-threading across rows/heads via `rayon` (optional or configurable thread count for reproducible benchmarking).
- Release benchmarks comparing scalar vs SIMD vs parallel SIMD (`phase2b_simd`).

### Acceptance Criteria (Phase 2 Gate)
- [x] **Stage 2A (Windows x86-64):** All scalar kernels match PyTorch within `docs/methodology.md` tolerances across broadcasting, strided views, empty/scalar shapes, `NaN`/`+/-inf` edge cases, rectangular/transposed `matmul`, and `RoPE` `SplitHalf`. Learning doc written: `docs/learning/02-scalar-tensor-operators.md`.
- [ ] **Stage 2B:** Every SIMD kernel matches scalar reference within tolerances on both x86-64 (AVX2+FMA) and ARM64 (NEON), plus `docs/learning/02b-cpu-kernels-and-simd.md`.

---

## Phase 3 — Transformer Forward Pass (`mnemosyne-nn`)

### Deliverables
1. **Model Configuration (`TransformerConfig`):**
   - `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads` (supporting MHA and GQA), `head_dim`, `rms_norm_eps`, `rope_theta`, `max_position_embeddings`.
2. **Decoder Components:**
   - Token `Embedding`
   - `RmsNorm`
   - `RotaryEmbedding` (`cos`/`sin` table or on-the-fly computation)
   - `GroupedQueryAttention` with causal mask and basic contiguous `KvCache` (`[n_layers, 2, batch, n_kv_heads, max_seq, head_dim]` tracked in `MemoryLedger` as `MemoryCategory::KvCache`)
   - `SwiGLU` MLP (`gate_proj`, `up_proj`, `down_proj`)
   - Final `RmsNorm` + `lm_head` linear projection (supporting tied embeddings).
3. **End-to-End Parity Fixture (`reference-python/`):**
   - Deterministic Python script generates a tiny synthetic Llama-style model (e.g., `2 layers, hidden=64, 4 Q heads, 2 KV heads, vocab=128`) and records exact PyTorch prefill logits (e.g., 5 prompt tokens) + 4 autoregressive decode step logits and greedy token IDs.
   - `mnemosyne-cli` gains a `verify-tiny` or `run` smoke command for the synthetic fixture.

### Acceptance Criteria (Phase 3 Gate)
- Rust forward pass prefill logits and multi-step KV-cached decode logits match PyTorch within `atol=5e-4, rtol=5e-4` and 100% greedy token ID agreement.
- Prefill-then-decode with KV cache matches full-recompute forward pass logits within `1e-4`.
- `MemoryLedger` accurately tracks Weights + KvCache + Activations peak and enforces a tight simulated budget test.
- Learning doc written: `docs/learning/03-transformer-forward-and-kv-cache.md`.
