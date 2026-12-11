# ADR 0010: Phase 4 Explicit Transformer Architecture & `[n_kv_heads, max_seq, head_dim]` KV Cache

- **Status:** Accepted
- **Date:** 2026-12-11
- **Phase:** Phase 4 — Explicit Transformer Architecture (`mnemosyne-nn`)

## Context

With verified scalar/blocked/SIMD operators (`mnemosyne-cpu`), Phase 4 builds an explicit decoder-only Transformer runtime (`mnemosyne-nn`) supporting Llama (`SmolLM2` / `Llama`) and Qwen2 (`Qwen2.5`) models without wrapping external Transformer libraries. We need deterministic prefill and single-token autoregressive decode whose intermediate states, logits, and KV-cache behavior match PyTorch identically while minimizing decode-step allocations and DRAM traffic.

## Decision

1. **Contiguous Pre-Allocated KV Cache (`[n_kv_heads, max_seq_len, head_dim]`):**
   - `LayerKvCache` reserves `2 * n_kv_heads * max_seq_len * head_dim * 4` bytes atomically via `MemoryReservation` (`MemoryCategory::KvCache`) upfront.
   - Organizing dimensions as `[n_kv_heads, max_seq_len, head_dim]` places every token key/value vector for a given KV head sequentially along contiguous DRAM, enabling unit-stride `copy_from_slice` on `append` and zero-copy slice inputs directly to `mnemosyne_cpu::dot_f32` / `axpy_f32` (`sdpa_with_scratch`) without calling `repeat_kv` or re-allocating KV buffers per token.
2. **Tied Embeddings via Shared `Arc<Storage>`:**
   - When `tie_word_embeddings == true`, `lm_head.weight` clones `embed_tokens.weight` (`Tensor::clone`), sharing the backing `Arc<Storage>` with **0** duplicate weight bytes recorded in `MemoryLedger`.
3. **Explicit Prefill-Last-Only vs Full-Trace Execution:**
   - `TransformerModel::forward_tokens` supports both `record_trace` (recording `embed_out`, every `layer_outputs[i]`, and `final_norm_out` for PyTorch parity) and `last_token_only` (`narrow(1, seq_len - 1, 1)` before `lm_head`, saving `(seq_len - 1) * vocab_size` logits compute during normal generation).
4. **Dual-Architecture Verification Gate:**
   - Oracle (`phase4_transformer_oracle.py`) and integration suite verify both tied/bias-free `Llama` and untied/QKV-bias `Qwen2` (`rope_theta = 1_000_000.0`) layer by layer, alongside KV-cache vs full-recompute equivalence and tight memory-budget rejection.

## Consequences

- **Positive:** Achieved `max_abs <= 1.48e-6` against PyTorch across all intermediate layers, prefill logits, and 4 greedy decode steps for both Llama and Qwen2 tiny architectures, and bit-exact (`0.0`) KV-cache vs full-recompute parity.

## References

- `crates/mnemosyne-nn/src/{config.rs,kv_cache.rs,modules.rs}`
- `reference-python/mnemosyne_ref/phase4_transformer_oracle.py`
- `tests/phase4_transformer_parity.rs`
