# 04 — Explicit Transformer Architecture, Residual Stream, SwiGLU, and KV Cache

> **Phase:** Phase 4 (`mnemosyne-nn`)
> **Prerequisite Reading:**
> [02b — Batched Matmul, Masking, and SDPA](02b-batched-matmul-masking-and-attention.md),
> [03b — AVX2+FMA, ARM64 NEON, and Dispatch](03b-simd-avx2-neon-and-dispatch.md)

Every modern causal decoder-only Transformer (`Llama`, `SmolLM2`, `Qwen2`, `Mistral`) is a surprisingly compact loop over identical residual blocks. Implementing it cleanly in Rust exposes the exact shapes, parameter shares, numerical stability boundaries, and memory bandwidth shifts between **prefill** (compute-bound matrix multiplications) and **autoregressive decode** (memory-bandwidth-bound `matvec` + KV-cache streaming).

---

## 1. End-to-End Decoder Architecture & Dataflow

Given token sequence $\mathbf{t} = (t_0, \dots, t_{S-1}) \in \mathbb{Z}^{1 \times S}$ and KV-cache offset $p_{\text{past}}$:

1. **Embedding Lookup (`embed_tokens`):**
   $$X^{(0)} = W_{\text{emb}}[\mathbf{t}] \in \mathbb{R}^{1 \times S \times H}$$
2. **Decoder Layers ($\ell = 0, \dots, L - 1$):**
   Each layer mutates the **residual stream** $X^{(\ell)}$ via two additive sub-blocks:
   - **Pre-Attention Normalization + GQA + Residual:**
     $$\tilde{X} = \text{RMSNorm}(X^{(\ell)}, \gamma_{\text{attn}}^{(\ell)}, \epsilon)$$
     $$Q = \tilde{X} W_Q^\top (+ b_Q), \quad K = \tilde{X} W_K^\top (+ b_K), \quad V = \tilde{X} W_V^\top (+ b_V)$$
     Reshape & transpose to $[1, H_q, S, d_h]$ and $[1, H_{\text{kv}}, S, d_h]$; apply `RoPE` (`SplitHalf`, `Offset(p_past)`) to $Q$ and $K$; append $(K, V)$ into `LayerKvCache` (now length $T = p_{\text{past}} + S$); evaluate GQA causal SDPA against cached $[0..T]$ slices; project back with $W_O^\top$:
     $$Y^{(\ell)} = X^{(\ell)} + \text{GQA}(Q, K_{0:T}, V_{0:T}) W_O^\top$$
   - **Pre-MLP Normalization + SwiGLU + Residual:**
     $$\hat{Y} = \text{RMSNorm}(Y^{(\ell)}, \gamma_{\text{mlp}}^{(\ell)}, \epsilon)$$
     $$X^{(\ell+1)} = Y^{(\ell)} + \bigl(\text{SiLU}(\hat{Y} W_{\text{gate}}^\top) \odot (\hat{Y} W_{\text{up}}^\top)\bigr) W_{\text{down}}^\top$$
3. **Final Normalization & LM Head:**
   $$Z = \text{RMSNorm}(X^{(L)}, \gamma_{\text{final}}, \epsilon) W_{\text{lm\_head}}^\top \in \mathbb{R}^{1 \times S_{\text{out}} \times V}$$
   During generation/prefill where only the next token prediction matters (`last_token_only = true`), slicing `[1, S-1..S, H]` *before* $W_{\text{lm\_head}}^\top$ avoids multiplying $[S-1, H] \times [H, V]$ (huge savings when vocabulary $V = 49{,}152\text{–}151{,}936$!).

---

## 2. Llama vs Qwen2 Architectural Differences Handled by `TransformerConfig`

| Feature | Llama / `SmolLM2-135M` | `Qwen2` / `Qwen2.5-0.5B` | Implemented Support |
| :--- | :--- | :--- | :--- |
| `attention_bias` (Q/K/V) | `false` (`o_proj` also bias-free) | `true` on `q_proj`, `k_proj`, `v_proj`; `false` on `o_proj` | Explicit `Option<Tensor>` per `Linear` |
| `tie_word_embeddings` | `true` (`lm_head` shares `embed_tokens`) | `true` (or `false` on larger variants) | Zero-copy `Arc` clone (`has_tied_embeddings()`) |
| `rms_norm_eps` | `1e-5` | `1e-6` | Parameterized in `TransformerConfig` |
| `rope_theta` | `100_000.0` (SmolLM2) | `1_000_000.0` | `f64` frequency trig prevents phase drift |
| `RoPE` pairing | `SplitHalf` (`rotate_half`) | `SplitHalf` (`rotate_half`) | `RopePairing::SplitHalf` |

---

## 3. KV Cache Memory Representation & Decode Arithmetic Intensity

### Why `[n_kv_heads, max_seq_len, head_dim]`?
[`LayerKvCache`](../../crates/mnemosyne-nn/src/kv_cache.rs) stores K and V in flat pre-allocated `Vec<f32>` buffers of layout `[n_kv_heads, max_seq_len, head_dim]` backed by `MemoryCategory::KvCache`:
1. **Zero reallocation during decode:** Appending token $t$ copies `[n_kv_heads][1][head_dim]` into reserved slots via contiguous `copy_from_slice` without calling the allocator or triggering page faults.
2. **Contiguous SIMD dot products:** For each head `kv_h`, all historical key vectors $k_0, \dots, k_{T-1}$ lie contiguously along `head_dim`, letting `sdpa_with_scratch` call `mnemosyne_cpu::{dot_f32, axpy_f32}` directly with unit stride and **zero `repeat_kv` head expansion**.

### Concrete Memory Footprint Example (`SmolLM2-135M`, `F32`)
- `30 layers`, `3 KV heads`, `head_dim = 64`:
  - Per token (K + V): $30 \times 2 \times 3 \times 64 \times 4 = \mathbf{46{,}080\text{ B}} \approx \mathbf{45\text{ KB / token}}$.
  - At `max_seq_len = 2048`: $\approx \mathbf{90\text{ MB}}$ total KV cache (alongside ~538 MB FP32 weights).
- By contrast, storing $H_q = 9$ heads (`repeat_kv` materialized) would triple KV memory to `270 MB` and triple attention KV DRAM reads!

---

## 4. Prefill vs Decode Roofline Shift

- **Prefill ($S$ prompt tokens):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` execute `linear` -> **`matmul_2d_transposed_rhs`** across $S$ rows simultaneously (`AI` scales with $S$, compute-bound on AVX2+FMA / NEON).
- **Decode ($S = 1$ token per step):** Every projection has `outer_count = 1` (`linear` -> **`matvec_unit_rows`**), reading every weight matrix once for 1 activation vector (`AI = 0.5` FLOP/B, strictly DRAM bandwidth bound!). Furthermore, as context length $T$ grows into thousands of tokens, `LayerKvCache` scans ($4 \cdot L \cdot 2 \cdot H_{\text{kv}} \cdot T \cdot d_h$) add linearly to decode latency—motivating Paged KV (Phase 9), KIVI 2/4-bit KV quantization (Phase 10), and SnapKV compression (Phase 11).

---

## 5. Verification Results (`tests/phase4_transformer_parity.rs`)

- Verified **both** synthetic 2-layer Llama (tied, no bias, $\theta = 100{,}000$) and Qwen2 (untied, QKV bias, $\theta = 1{,}000{,}000$) against PyTorch:
  - `embed_out`: `max_abs = 0.0`
  - All layer outputs, `final_norm`, 5-token `prefill_logits`, and 4 autoregressive `decode` steps: **`max_abs <= 1.48e-6`** (vs `5e-4` ceiling), KL divergence `< 1e-6`, `100%` greedy token ID match.
  - KV-cache decode vs full-recompute logits: **`max_abs = 0.0` bit-identical**.
  - `mnemosyne verify-tiny`: `PASS` (`peak = 92,564 B`, `after_drop = 0 B`).

---

## Review Questions & Exercises

1. Why does slicing `final_norm` to `[1, seq_len - 1..seq_len, hidden_size]` before `lm_head` change zero output predictions while saving huge compute on `vocab_size = 151,936`?
2. Compute the FP32 `KvCache` bytes for `Qwen2.5-0.5B` (`24 layers, 2 KV heads, head_dim = 64`) at `max_seq_len = 4096`.
3. **Exercise:** Trace `LayerKvCache::sdpa_with_scratch` in [`crates/mnemosyne-nn/src/kv_cache.rs`](../../crates/mnemosyne-nn/src/kv_cache.rs) and explain why rotating `(max_seq_len, head_dim)` into `[n_kv_heads, max_seq_len, head_dim]` avoids `2x` strided copies during decode compared to `[seq, n_kv_heads, head_dim]`.
