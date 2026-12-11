# 02b — Batched Matmul, Causal Masking, GQA, and Scaled Dot-Product Attention

> **Phase:** Phase 2B (`mnemosyne-core` + `mnemosyne-cpu`)
> **Prerequisite Reading:**
> [02 — Scalar Tensor Operators](02-scalar-tensor-operators.md)

Transformer attention binds multiple queries, keys, values, attention heads, and batch elements together in a single structured computation. Phase 2B bridges standalone FP32 operators into full **Grouped-Query Attention (GQA)** and **`linear` composition** while keeping peak scratch memory $O(K)$ instead of materializing an $O(B H_q Q K)$ attention matrix.

---

## 1. Mathematical Foundations

### 1.1 Batched Matrix Multiplication
Given $A \in \mathbb{R}^{B_A \times M \times K}$ and $B \in \mathbb{R}^{B_B \times K \times N}$ where prefix batch shapes $B_A, B_B$ broadcast under right-aligned rules to $B_{\text{out}} = \text{broadcast}(B_A, B_B)$:

$$
C[\mathbf{b}, i, j] = \sum_{p=0}^{K-1} A[\mathbf{b}_A, i, p] \cdot B[\mathbf{b}_B, p, j], \qquad C \in \mathbb{R}^{B_{\text{out}} \times M \times N}
$$

Each batch coordinate $\mathbf{b}$ maps to source coordinates $\mathbf{b}_A, \mathbf{b}_B$ via stride-`0` broadcast strides without ever materializing repeated batch slices.

### 1.2 Linear Projection (`linear`)
Neural weights in PyTorch/Hugging Face (`nn.Linear`) are stored in `[out_features, in_features]` order so each output neuron corresponds to a contiguous row in DRAM:

$$
Y = X W^\top + \mathbf{b}, \qquad X \in \mathbb{R}^{[\dots, K_{\text{in}}]},\quad W \in \mathbb{R}^{M_{\text{out}} \times K_{\text{in}}},\quad \mathbf{b} \in \mathbb{R}^{M_{\text{out}}}
$$

### 1.3 Scaled Dot-Product Attention (SDPA) & Causal Masking
For query slice $Q_h \in \mathbb{R}^{L_q \times d_k}$ and corresponding key/value slice $K_{h_{\text{kv}}} \in \mathbb{R}^{L_k \times d_k}$, $V_{h_{\text{kv}}} \in \mathbb{R}^{L_k \times d_v}$:

$$
\text{Attention}(Q_h, K_{h_{\text{kv}}}, V_{h_{\text{kv}}}) = \text{softmax}\!\left(\frac{Q_h K_{h_{\text{kv}}}^\top}{\sqrt{d_k}} + M_{\text{causal}} + M_{\text{custom}}\right) V_{h_{\text{kv}}}
$$

Why divide by $\sqrt{d_k}$? If components of $q, k$ are independent with mean $0$ and variance $1$, their dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$ and standard deviation $\sqrt{d_k}$. Without scaling, large $d_k$ pushes dot products into saturation regions of $\text{softmax}$ where gradients and dynamic range collapse.

For autoregressive generation at KV cache offset $p_{\text{past}}$ (`past_len`), query row $q \in \{0, \dots, L_q - 1\}$ sits at absolute sequence index $p_{\text{past}} + q$ and can only attend to keys $k \le p_{\text{past}} + q$:

$$
M_{\text{causal}}[q, k] = \begin{cases} 0.0 & \text{if } k \le p_{\text{past}} + q \\ -\infty & \text{if } k > p_{\text{past}} + q \end{cases}
$$

- **Prefill ($p_{\text{past}} = 0, L_q = L_k$):** Lower-triangular mask.
- **Decode ($L_q = 1, L_k = p_{\text{past}} + 1$):** $k \le p_{\text{past}}$ covers every cached key, so nothing is masked and $Q \in \mathbb{R}^{B \times H_q \times 1 \times d_k}$ attends across all historical keys.
- **Chunked prefill ($L_q > 1, p_{\text{past}} > 0$):** Bottom-right staircase causal mask.

### 1.4 Grouped-Query Attention (GQA)
In Multi-Head Attention (MHA), $H_{\text{kv}} = H_q$. In Multi-Query Attention (MQA, Shazeer 2019), $H_{\text{kv}} = 1$. In **Grouped-Query Attention (Ainslie et al., 2023)**, $r = H_q / H_{\text{kv}}$ query heads share each KV head via contiguous head grouping:

$$
h_{\text{kv}} = \lfloor h_q / r \rfloor
$$

For example:
- **SmolLM2-135M:** $H_q = 9, H_{\text{kv}} = 3 \implies r = 3$ (saves $3\times$ KV cache memory & KV decode bandwidth).
- **Qwen2.5-0.5B:** $H_q = 14, H_{\text{kv}} = 2 \implies r = 7$ (saves $7\times$ KV cache memory & bandwidth).

---

## 2. Tensor Shapes & Memory Representation

| Tensor | Shape | Typical Layout in Decoder |
| :--- | :--- | :--- |
| `q` | `[B, H_q, Q, D]` | `input.reshape([B, Q, H_q, D]).transpose(1, 2)` (non-contiguous!) |
| `k`, `v` | `[B, H_kv, K, D]` | Direct cache view or `[B, K, H_kv, D].transpose(1, 2)` |
| `attn_mask` | Broadcastable to `[B, H_q, Q, K]` | `[1, 1, Q, K]` or padding `[B, 1, 1, K]` |
| `scores_scratch` | `[K]` (1D!) | Only `4 * K` bytes in `MemoryCategory::Scratch` |
| `output` | `[B, H_q, Q, D_v]` | Contiguous row-major output via `Tensor::from_f32_writer` |

Notice how PyTorch's naive materialization of `scores = Q @ K^T` requires `4 * B * H_q * Q * K` bytes (at $B=1, H_q=14, Q=K=2048$, **235 MB** per layer!). Our row-wise `scaled_dot_product_attention` reduces peak scratch per query row to **`4 * K` bytes** (at $K=2048$, **8 KB**!) and avoids calling `repeat_kv` altogether.

---

## 3. Numerical Stability (`NaN`, `+inf`, vs All-Masked Rows)

Our PyTorch parity check (`tests/phase2b_pytorch_parity.rs`) uncovered a crucial distinction between standalone `F.softmax` and `F.scaled_dot_product_attention`:
1. If a score row contains `NaN` or `+inf`: output row is filled with `f32::NAN` (matches PyTorch; never silently zeroed).
2. If an entire score row is `-inf` (`max_score == f32::NEG_INFINITY` with no `NaN`):
   - Standalone `F.softmax([-inf, -inf])` returns `[NaN, NaN]`.
   - **`F.scaled_dot_product_attention`** defines completely masked query rows as **`0.0`**, preventing padding/prefix-masked positions from poisoning downstream residual streams with `NaN`. Mnemosyne matches PyTorch's exact convention in [`scaled_dot_product_attention_with_scratch_into`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs).

---

## 4. Computational Complexity & Memory Bandwidth Roofline

For 1 batch item of SDPA (`H_q` query heads, `Q` query tokens, `K` key tokens, `D` head dim):
- **FLOPs:** $2 H_q Q K D$ (dot products $QK^\top$) $+ 2 H_q Q K D$ (value mix $PV$) $= 4 H_q Q K D$ (+ minor mask/exp scaling).
- **Minimum DRAM traffic (`F32`, no expanded KV copy):** Read $Q$ ($4 H_q Q D$), read $K,V$ ($8 H_{\text{kv}} K D$), write $O$ ($4 H_q Q D$).
  - **Prefill ($Q=K=128, H_q=8, H_{\text{kv}}=8$):** $\text{AI} = \frac{4 H Q^2 D}{4(2HQD + 2HKD)} = \frac{Q}{4} = \mathbf{32}$ FLOP/B (**compute-bound**).
  - **GQA Decode ($Q=1, K=512, H_q=14, H_{\text{kv}}=2$):** Total weights/KV traffic $\approx 8 H_{\text{kv}} K D = 524\text{ KB}$, FLOPs $= 4 \cdot 14 \cdot 512 \cdot 64 = 1.835\text{ MFLOP}$, giving $\text{AI} \approx \mathbf{3.4}$ FLOP/B (**memory-bandwidth bound** once vectorized!). Without GQA direct indexing (`H_kv = 14`), DRAM KV reads would be $7\times$ larger!

Measured Phase 2B release baselines on `Intel(R) Core(TM) i5-14600K` (`benchmarks/baselines/phase2b_attention_windows_x86_64.json`):
- `bmm_8x64x64x64` (`kernel_only`): `893.30 us` (`4.70 GFLOP/s`)
- `bmm_4x64x128x256_T` (`kernel_only`): `3672.70 us` (`4.57 GFLOP/s`)
- `sdpa_mha_prefill_h8_s64_d64` (`alloc_inclusive`): `1278.20 us` (`6.56 GFLOP/s`, Peak `524,544 B`)
- `sdpa_gqa3_prefill_h9_s64_d64` (`alloc_inclusive`): `1491.90 us` (`6.33 GFLOP/s`, Peak `393,472 B` — zero `3x` KV copy!)
- `sdpa_gqa7_decode_h14_k512_d64` (`alloc_inclusive`): `487.80 us` (`3.76 GFLOP/s`, Peak `533,504 B` — zero `7x` KV copy!)

---

## 5. Implementation Walkthrough

- **Core views & concat:** [unsqueeze / squeeze / cat](../../crates/mnemosyne-core/src/tensor.rs) keep `unsqueeze`/`squeeze` zero-copy and use slice `copy_from_slice` for contiguous `Tensor::cat` operands.
- **Batched matmul:** `matmul_into` decomposes prefix batch shapes via `broadcast_shapes`, iterates batch slices via `LayoutOdometer::advance_pair`, and invokes `matmul_2d_slice` without copying transposed inputs.
- **SDPA:** `ops::scaled_dot_product_attention` reserves `kv_len * 4` bytes under `MemoryCategory::Scratch`, maps `kv_head = q_head / (n_q_heads / n_kv_heads)`, scans `scores_scratch` for `max_score`/`has_nan`, exponentiates in place, and accumulates into `out_row`.

---

## 6. Optimization Opportunities & Research Connections

1. **Phases 3A–3B (Next):** Cache blocking (`i,p,j`) and AVX2+FMA / ARM64 NEON vector dot products for $q \cdot k$ and $\text{prob} \cdot v$ will push `bmm` and `sdpa` far past scalar `4.5–6.6 GFLOP/s`.
2. **Phase 8 (FlashAttention, Dao et al. 2022/2023):** Our row-wise loop already avoids the $Q \times K$ activation buffer on CPU; tiling over $(B_r, B_c)$ blocks in SRAM/L1d fuses multiple queries together so $K, V$ blocks stay cached in L1d/registers while online softmax merges running `(m_i, l_i)`.
3. **Phases 9–11 (`PagedAttention` / `KIVI` / `SnapKV`):** Direct `kv_head` indexing cleanly extends to non-contiguous paged KV blocks and quantized K/V caches.

---

## Review Questions & Exercises

1. If a decoder has $H_q = 14, H_{\text{kv}} = 2$, which KV head backs query heads `0, 6, 7, 13` under contiguous head grouping vs interleaved grouping?
2. Why does `sdpa_gqa7_decode_h14_k512_d64` allocate only `533,504 B` peak instead of `> 3.5 MB`? Break down every buffer in `MemoryLedger`.
3. **Exercise:** Modify a local scratch test to compute `scaled_dot_product_attention` via explicit `matmul(q, repeat_kv(k).T)` + `causal_mask` + `softmax` + `matmul(..., repeat_kv(v))` for `[1, 14, 64, 64]` vs `scaled_dot_product_attention` directly, and compare peak `MemoryLedger` `peak_bytes`.
