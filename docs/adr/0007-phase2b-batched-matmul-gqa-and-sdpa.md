# ADR 0007: Phase 2B Batched Matmul, GQA Head Grouping, & Memory-Bounded SDPA

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 2B — Batched Matmul, Masking, Attention, & Composition

## Context

Phase 2A delivered portable rank-2 `matmul`, `matvec`, elementwise ops, normalization, embeddings, and `RoPE` in `mnemosyne-cpu`. Assembling a real Transformer forward pass (`Phase 4`/`Phase 5`) requires:

1. Zero-copy dimension manipulation (`unsqueeze`, `squeeze`) and axis concatenation (`cat`).
2. Rank $\ge 2$ batched matrix multiplication with broadcast batch dimensions (`[..., M, K] x [..., K, N]`) and composed `linear` layers with optional bias.
3. Exact GQA/MHA attention (`scaled_dot_product_attention`) supporting prefill, incremental KV-cache decode ($Q = 1$, `past_len > 0`), chunked prefill, and arbitrary additive masks without allocating an expanded `[B, H_q, K, D]` KV copy or an $O(Q \cdot K)$ attention matrix.

## Decision

1. **Zero-Copy `unsqueeze`/`squeeze` & Ledger-Tracked `Tensor::cat` (`mnemosyne-core`):**
   - `unsqueeze` inserts a size-1 dimension using natural row-major product stride without copying backing buffers.
   - `squeeze` removes a size-1 axis cleanly (`IncompatibleShape` if size $\ne 1$).
   - `cat` validates device/dtype/rank/non-concatenated dims via `validate_cat_dims`, allocates through `Tensor::from_f32_writer`, uses slice `copy_from_slice` for contiguous operands, and uses `LayoutOdometer` for non-contiguous views.
2. **Right-Aligned Broadcast Batched `matmul` (`mnemosyne-cpu`):**
   - Generalizes `validate_matmul` / `matmul_into` to arbitrary rank $\ge 2$ by broadcasting prefix batch dims via `broadcast_shapes` and walking batch coordinates with `LayoutOdometer::advance_pair`, dispatching each pair of 2D slices into `matmul_2d_slice` without copying transposed or broadcast weights.
3. **Contiguous GQA Grouping & `kv_head = q_head / n_rep` Direct Indexing:**
   - `repeat_kv` uses Hugging Face Llama/Qwen2 contiguous head grouping (`q_head = kv_head * n_rep + rep`), matching PyTorch `expand(...).reshape(...)` and returning a zero-copy clone when `n_rep == 1`.
   - `scaled_dot_product_attention` indexes `kv_head = q_head / (H_q / H_kv)` directly inside the kernel rather than calling `repeat_kv`, saving $(H_q / H_{kv} - 1) \times$ KV memory traffic and avoiding any expanded KV allocation.
4. **Row-Wise Scratch SDPA (`O(K)` Scratch Memory) & PyTorch All-Masked Row Parity:**
   - Instead of materializing `[B, H_q, Q, K]` attention scores in `MemoryLedger`, `scaled_dot_product_attention` reserves a single 1D `scores_scratch` buffer of length `kv_len` (`MemoryCategory::Scratch`) and writes outputs directly into `[B, H_q, Q, D_v]`.
   - Matches PyTorch `F.scaled_dot_product_attention` edge-case semantics verified against the oracle: rows containing `NaN` or `+inf` fill output with `NaN`, whereas completely `-inf`-masked rows fill output with `0.0` (contrast `softmax`, where all-`-inf` yields `NaN`).

## Consequences

- **Positive:** GQA `3:1` and `7:1` attention executes cleanly with exact `kv_len * 4` byte scratch overhead; `linear` handles both 1D decode and arbitrary ND prefill projections without copying transposed `[out_features, in_features]` weights; every Phase 2B operator matches PyTorch `2.14.1+cpu` on all 20 parity and 7 error cases.
- **Limitation Deferred to Phase 3A/3B:** Scalar SDPA recomputes per-row dot products using naive scalar loops (~3.3–6.6 GFLOP/s). Cache blocking and AVX2+FMA / NEON vectorization belong cleanly to Phases 3A–3B.

## References

- `crates/mnemosyne-core/src/layout.rs`, `crates/mnemosyne-core/src/tensor.rs`
- `crates/mnemosyne-cpu/src/kernels/scalar.rs`, `crates/mnemosyne-cpu/src/ops.rs`
- `reference-python/mnemosyne_ref/phase2b_oracle.py`
