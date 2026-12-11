# 02 — Scalar Tensor Operators, Numerical Stability, and Arithmetic Intensity

> **Phase:** Phase 2A (`mnemosyne-core` + `mnemosyne-cpu`)
> **Prerequisite Reading:**
> [00 — Memory Roofline & Strided Tensor Layouts](00-memory-roofline-and-tensor-layouts.md),
> [01 — Tensor Storage, Views, Reference Counting, & Memory Accounting](01-tensor-storage-and-arenas.md)

Every modern Large Language Model forward pass—from Llama and Qwen to Mistral—decomposes into a remarkably small set of tensor operators: elementwise arithmetic and activations (`add`, `mul`, `silu`), normalizations (`rmsnorm`), probability normalization (`softmax`), discrete lookups (`embedding_lookup`), rotary position rotations (`rope`), matrix-matrix products (`matmul`) during prefill, and matrix-vector products (`matvec`) during single-sequence autoregressive decode.

Before writing a single SIMD intrinsic (`AVX2`/`FMA` or `ARM64 NEON`) or Apple Metal compute shader, we build a **100% safe, portable scalar reference** in [`crates/mnemosyne-cpu/src/kernels/scalar.rs`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs) and verify every edge case—broadcasting, strided views, empty dimensions, extreme exponents, `NaN`/`+/-inf`, and `f64` trig phase stability—against the PyTorch oracle in [`reference-python/mnemosyne_ref/phase2_oracle.py`](../../reference-python/mnemosyne_ref/phase2_oracle.py).

This guide walks through all 15 foundational concepts behind Phase 2A, grounded in Mnemosyne's actual source code and measured Windows x86-64 release benchmarks.

---

## 1. Broadcasting Mathematics

When combining two tensors $A$ of shape $S_A = [a_0, \dots, a_{p-1}]$ and $B$ of shape $S_B = [b_0, \dots, b_{q-1}]$ without copying data, we align their shapes **from the right** (the innermost, fastest-varying dimensions). Let $R = \max(p, q)$. Pad the shorter shape on the left with `1`s so both have length $R$:

$$
\tilde{a}_k = \begin{cases} 1 & k < R - p \\ a_{k - (R - p)} & \text{otherwise} \end{cases}, \qquad
\tilde{b}_k = \begin{cases} 1 & k < R - q \\ b_{k - (R - q)} & \text{otherwise} \end{cases}
$$

For each axis $k \in \{0, \dots, R-1\}$, two dimensions $(\tilde{a}_k, \tilde{b}_k)$ are compatible if and only if:

$$
\tilde{a}_k = \tilde{b}_k \quad \text{or} \quad \tilde{a}_k = 1 \quad \text{or} \quad \tilde{b}_k = 1
$$

The output dimension $c_k$ is:

$$
c_k = \begin{cases} \tilde{b}_k & \text{if } \tilde{a}_k = 1 \\ \tilde{a}_k & \text{if } \tilde{b}_k = 1 \\ \tilde{a}_k & \text{if } \tilde{a}_k = \tilde{b}_k \end{cases}
$$

**Why `max(a, b)` is a subtle bug:** If you implement broadcasting as `a.max(b)`, then broadcasting a size-`0` axis with a size-`1` axis returns `1` instead of `0`! Mathematically, broadcasting repeats a singleton `1` to match the other operand's extent $d$: if $d = 0$, repeating an element $0$ times yields **0 elements**, not 1. Mnemosyne explicitly handles this in `broadcast_shapes` ([`crates/mnemosyne-core/src/layout.rs`](../../crates/mnemosyne-core/src/layout.rs)):
- `(1, d) -> d` (so `(1, 0) -> 0`)
- `(d, 1) -> d` (so `(0, 1) -> 0`)
- `(d, d) -> d`
- Rank-0 scalar `[]` aligns on the left with all dimensions padded to `1`, so `[] + [2, 3]` yields `[2, 3]` and `[] + [0, 3]` yields `[0, 3]`.

### Stride-Zero Virtual Expansion

How do we read from a broadcast input without allocating an expanded copy? Any axis $k$ where the input had original dimension $1$ (or was absent/padded on the left) gets **effective broadcast stride `0`**, while matching axes keep their original stride!

**Worked Example:** Suppose $A$ has shape `[2, 1]` and row-major strides `[1, 1]`, storage offset $5$, and $B$ has shape `[3]` and non-contiguous stride `[2]`, storage offset $1$.
1. Right-align to output shape `[2, 3]`:
   - $\tilde{S}_A = [2, 1]$, broadcast strides $= [1, \mathbf{0}]$.
   - $\tilde{S}_B = [1, 3]$, broadcast strides $= [\mathbf{0}, 2]$.
2. At output coordinates $(i, j) \in \{0,1\} \times \{0,1,2\}$:
   - $\text{idx}_A(i, j) = 5 + i \cdot 1 + j \cdot 0 = 5 + i$
   - $\text{idx}_B(i, j) = 1 + i \cdot 0 + j \cdot 2 = 1 + 2j$

No memory is copied, no heap buffer is allocated, and `A` and `B` remain immutable `Arc`-backed tensors.

---

## 2. Stride-Aware Iteration (`LayoutOdometer`)

For arbitrary rank $R$ and non-contiguous views (transposes, slices, permuted axes, nonzero offsets), converting flat index `idx` to coordinates via `/ dim` and `% dim` inside the hot loop is slow (integer division costs ~10–20 cycles) and allocating a `Vec<usize>` coordinate buffer per tensor wastes cache.

Mnemosyne uses **`LayoutOdometer`** ([`crates/mnemosyne-core/src/layout.rs`](../../crates/mnemosyne-core/src/layout.rs)), a stack-inline (`[usize; 8]` for rank $\le 8$, heap fallback only if rank $> 8$) incremental coordinate odometer:

1. Maintain running offsets (`lhs_off`, `rhs_off`) starting at `tensor.storage_offset()`.
2. On each step, increment the innermost coordinate $c_{R-1} \leftarrow c_{R-1} + 1$ and advance each operand's offset by its inner stride: `off += stride[R-1]`.
3. Only on axis wrap-around ($c_k = d_k$) do we reset $c_k \leftarrow 0$, subtract the wrapped span (`off -= (d_k - 1) * stride[k]`), and carry into axis $k - 1$! Notice we avoid signed arithmetic (`isize`) entirely because `(d_k - 1) * stride[k]` cannot exceed the forward jumps already added.
4. For zero-sized outputs (`numel == 0`), loops return immediately **before** dereferencing `src[lhs_off]` or `rhs[rhs_off]`, guaranteeing out-of-bounds panics cannot occur even on empty broadcast views.

---

## 3. Floating-Point Representation and Rounding (`IEEE-754 F32`)

Mnemosyne Phase 2A uses `DType::F32` (`binary32`):

| Field | Bits | Meaning | Value Range |
| :--- | :--- | :--- | :--- |
| Sign $s$ | 1 | $(-1)^s$ | $+0.0$ and $-0.0$ are distinct bit patterns |
| Exponent $e$ | 8 | Biased by $127$ | $e \in [1, 254] \implies 2^{e-127}$; $e=255 \implies \infty / \text{NaN}$ |
| Mantissa $m$ | 23 | Implicit leading `1.` (normal) | Unit roundoff $u = 2^{-24} \approx 5.96 \times 10^{-8}$ |

Critical properties every ML systems engineer must internalize:
1. **Non-associativity:** $(a + b) + c \ne a + (b + c)$ in `f32`! Why? Adding a small number to a large running sum shifts out low mantissa bits ("swamping"). Therefore, **reduction loop order changes exact outputs** between scalar `i,j,p`, SIMD 8-wide lane accumulators (`AVX2`), 4-wide (`NEON`), and GPU warp reductions (`Metal`). This is why our [`docs/methodology.md`](../methodology.md) specifies operator-family tolerances rather than naive `==`.
2. **Catastrophic cancellation:** Computing $(x + y) - x$ when $|y| \ll |x|$ discards trailing bits of $y$. In normalization (`LayerNorm` `x - mean`) or unstabilized `exp`/`softmax`, subtracting nearly equal large numbers destroys precision or creates overflow/underflow traps.
3. **Signed zero:** IEEE-754 preserves $-0.0$: e.g., in `silu(-1000.0)`, $\exp(-1000.0)$ underflows to $+0.0$, so `-1000.0 * (0.0 / 1.0) = -0.0`, matching PyTorch bit-for-bit.

---

## 4. Numerical Stability Principles

An algorithm is **numerically stable** when intermediate values neither overflow to $+\infty$ (`> 3.4028e38` in `f32`) nor underflow catastrophically when the final mathematical result is finite and well-scaled, and when perturbations only amplify proportionally to rounding error.

Three practices keep Mnemosyne Phase 2A stable:
1. **Branching to bound exponentials (`silu`):** Never evaluate $\exp(x)$ when $x \to +\infty$ if you only need $\sigma(x) = \frac{1}{1 + e^{-x}}$.
2. **Shift invariance (`softmax`):** Shift inputs by $m = \max_i x_i$ before exponentiating so every exponent argument is $\le 0$.
3. **Higher-precision phase accumulation (`rope`):** Frequencies $\theta^{-2j/d}$ multiplied by positions up to $10^5$ lose significant mantissa precision in `f32` before calling `cos`/`sin`, so phase angles are computed in `f64` and converted back to `f32` afterwards.

---

## 5. Exponential Overflow & `SiLU` Branching

In IEEE-754 `f32`:
- $\exp(x)$ overflows to $+\infty$ whenever $x > \ln(\text{f32::MAX}) \approx 88.7228$.
- If you naively compute `sigmoid(x) = 1.0 / (1.0 + (-x).exp())` for $x = -100$, then `-x = 100 > 88.72`, `exp(100) = +inf`, and `1.0 / (1.0 + inf) = 0.0` (which happens to survive here, though `(-x).exp()` is infinite).
- Conversely, if you naively compute `exp(x) / (1.0 + exp(x))` for $x = +100$, BOTH numerator and denominator overflow to $+\infty$, yielding `inf / inf = NaN`!

Look at `silu_f32` in [`crates/mnemosyne-cpu/src/kernels/scalar.rs`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L184-L193):

```rust
pub fn silu_f32(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        x * (ex / (1.0 + ex))
    }
}
```

Check every regime:
- $x \ge 0$: `-x <= 0`, so `(-x).exp() in [0.0, 1.0]`, denominator in `[1.0, 2.0]`. At $x = +\infty$, `(-inf).exp() = 0.0` and `inf / 1.0 = +inf`. No overflow ever!
- $x < 0$: `x.exp() in [0.0, 1.0)`, so `ex / (1.0 + ex)` is bounded in `[0.0, 0.5)`. At $x = -1000.0$, `ex = 0.0`, result is `-0.0`. At $x = -\infty$, `ex = 0.0`, `-inf * 0.0 = NaN`. Notice how this matches PyTorch `F.silu` with `max_abs = 2.98e-8` on finite inputs and identical non-finite semantics!

---

## 6. Stable Softmax

### Mathematical Formulation

For a 1D vector (fiber) $\mathbf{x} = (x_0, \dots, x_{C-1})$ along normalization axis $a$:

$$
\text{softmax}(\mathbf{x})_i = \frac{e^{x_i}}{\sum_{k=0}^{C-1} e^{x_k}} = \frac{e^{x_i - m}}{\sum_{k=0}^{C-1} e^{x_k - m}}, \qquad m = \max_{0 \le k < C} x_k
$$

### Why Naive Softmax Fails

Even modest logits in Transformer attention—say $x_i = 100.0$ before scaling or attention biases—cause `100.0_f32.exp() = +inf`, turning `inf / inf` into `NaN`. Similarly, if all logits are `-200.0`, every `exp(-200.0)` underflows to `0.0`, producing `0.0 / 0.0 = NaN`.

By subtracting $m = \max_k x_k$:
- For all $k$, $x_k - m \le 0 \implies e^{x_k - m} \in [0, 1]$, **never overflowing**.
- There exists at least one index $k^*$ where $x_{k^*} = m \implies e^{x_{k^*} - m} = 1.0$, so $\sum_k e^{x_k - m} \ge 1.0$, **never underflowing to $0/0$** (for finite $m$).

### Three-Pass Scalar Implementation Without Scratch Heap Buffers

In [`softmax_into`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L407-L472), we process each 1D fiber along `axis` with zero extra allocations by reusing `out` itself between Pass 2 and Pass 3:
1. **Pass 1 (Max & NaN scan):** Compute `max_val` across `C` elements. If any element is `NaN`, or if `!max_val.is_finite()` (meaning an entry was `+inf`, or *all* entries were `-inf` so `max_val == -inf`), fill that entire output fiber with `f32::NAN`. (Why? In IEEE/PyTorch semantics: `+inf / inf = NaN`, and all-`-inf` yields `0 / 0 = NaN`—for example, a completely causal-masked attention row! Wait: a `-inf` entry alongside finite entries has finite `max_val`, so `(-inf - max_val).exp() = 0.0` cleanly.)
2. **Pass 2 (Shifted exp + sum):** Write `e = (x_k - max_val).exp()` directly into `out[fiber_k]` and accumulate `sum += e`.
3. **Pass 3 (Normalize):** Compute `inv_sum = 1.0 / sum` once and multiply `out[fiber_k] *= inv_sum` (multiplying by reciprocal is cheaper than repeating scalar division $C$ times).

*(Notice for Phase 8: FlashAttention fuses Pass 1, 2, and 3 into an online-softmax single pass using running `(m_old, l_old)` statistics so attention scores never materialize $N \times N$ in DRAM!)*

---

## 7. RMSNorm vs LayerNorm

Given an activation vector $\mathbf{x} \in \mathbb{R}^D$, small stabilizer $\epsilon > 0$ (typically $10^{-5}$ or $10^{-6}$), and optional learned gain $\boldsymbol{\gamma} \in \mathbb{R}^D$:

| Aspect | LayerNorm (GPT-2 / BERT) | RMSNorm (Llama / Qwen / Mistral) |
| :--- | :--- | :--- |
| Mean centering | Yes: $\mu = \frac{1}{D}\sum x_i$, centers $x_i - \mu$ | **No** (assumes zero-mean invariance adds unneeded work) |
| Denominator | $\sqrt{\frac{1}{D}\sum (x_i - \mu)^2 + \epsilon}$ | $\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{D}\sum_{i=0}^{D-1} x_i^2 + \epsilon}$ |
| Affine params | Scale $\boldsymbol{\gamma}$ + Bias $\boldsymbol{\beta}$ | Scale $\boldsymbol{\gamma}$ only (optional, no bias) |
| Passes over $\mathbf{x}$ | 2 stats passes (mean + var) or Welford | **1 reduction pass** ($\sum x_i^2$) + 1 scale pass |

Exact formula implemented in [`rmsnorm_into`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L223-L352):

$$
\text{RMSNorm}(\mathbf{x})_i = \frac{x_i}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_j^2 + \epsilon}} \cdot \gamma_i
$$

**Why modern LLMs prefer RMSNorm:** Skipping mean subtraction eliminates a full reduction pass and removes the bias parameter, saving ~7–64% normalization wall-time on GPU/CPU while achieving virtually identical convergence. Note `rmsnorm` rejects scalar (`rank == 0`), empty final axis (`D == 0`), and non-positive or non-finite `eps`, and enforces `weight.shape() == [D]` when `weight.is_some()`.

---

## 8. SiLU and SwiGLU

A standalone activation `silu(x)` (also called Swish-1) is:

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

Why does `SiLU` appear inside Llama/Qwen MLPs? Instead of a single linear-activation-linear MLP $\text{ReLU}(xW_1)W_2$, modern decoders use **SwiGLU** (in Phase 3):

$$
\text{SwiGLU}(x) = \bigl(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}
$$

Phase 2A already provides every building block needed for SwiGLU:
1. `matmul(x, W_gate)` and `matmul(x, W_up)`
2. `silu(gate)`
3. `mul(silu_gate, up)`
4. `matmul(hidden, W_down)`

Because $x \in \mathbb{R}^{M \times H}$ projects up to $D_{\text{ff}}$ (often $\frac{8}{3} H$ rounded to a multiple of 256, e.g., $4096 \to 11008$ or $896 \to 4864$) and splits into two matrices ($W_{\text{gate}}, W_{\text{up}}$), FFN weights dominate parameter count (~2/3 of total transformer weights) and intermediate activation memory.

---

## 9. Token Embeddings (`embedding_lookup`)

Given embedding weight table $W \in \mathbb{R}^{V \times H}$ (`[vocab_size, hidden_size]`, `F32`) and integer token IDs $I \in \mathbb{Z}^{d_0 \times \dots \times d_{r-1}}$ (`DType::I32`, **never silently cast from floats**):

$$
Y[i_0, \dots, i_{r-1}, h] = W\bigl[I[i_0, \dots, i_{r-1}],\; h\bigr], \qquad 0 \le I[\cdot] < V, \quad 0 \le h < H
$$

- **Output shape:** `indices.shape() ++ [hidden_size]`. For empty token tensor `[0]`, output is `[0, hidden_size]` (`numel == 0`) and `W` is never read.
- **Safety & Ledger Rollback:** Every token ID $t$ is bounds-checked (`0 <= t < V`) inside [`embedding_lookup_into`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L494). If an invalid token ID (negative or $\ge V$) is encountered after reserving output storage in `ops::embedding_lookup`, `Tensor::from_f32_writer` returns `Err(MnemosyneError::InvalidParameter)` and RAII drops `MemoryReservation`, restoring the exact prior `MemoryLedger` byte count.
- **Bandwidth pattern:** Unlike `matmul`, `embedding_lookup` performs **0 FLOPs**—it is pure scattered row-gather (`O(N_tokens * H)` memory movement).

---

## 10. RoPE Mathematics & Pairing Conventions

Rotary Position Embeddings (Su et al., 2021) inject **relative** sequence position into Query ($\mathbf{Q}$) and Key ($\mathbf{K}$) attention projections by rotating 2D planes inside each head vector by an angle proportional to token position $p$. Because rotating $\mathbf{q}$ by $p_q \theta$ and $\mathbf{k}$ by $p_k \theta$ produces inner product $\langle R_{p_q}\mathbf{q}, R_{p_k}\mathbf{k} \rangle = \mathbf{q}^\top R_{p_k - p_q} \mathbf{k}$, attention scores depend solely on relative distance $(p_k - p_q)$—all while **preserving Euclidean norms** ($\|R_\alpha \mathbf{v}\|_2 = \|\mathbf{v}\|_2$).

### Input Layout & Parameters in Mnemosyne

[`RopeConfig`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L30-L38) operates on 4D `[batch, n_heads, seq_len, head_dim]` tensors (`F32`) with:
- `rotary_dim`: even, nonzero, $\le \text{head\_dim}$. (If `rotary_dim < head_dim`, trailing channels `rotary_dim..head_dim` pass through unchanged—partial RoPE.)
- `base_theta`: finite $> 0.0$ (commonly `10_000.0` in Llama-2, `500_000.0` in Llama-3, `1_000_000.0` in Qwen2.5).
- `positions`: `RopePositions::Offset(start)` for contiguous decode (`p = start + s`) or `RopePositions::Ids(&Tensor)` (`I32`, shape `[seq_len]` or `[batch, seq_len]`, all entries $\ge 0$).

For pair index $j \in \{0, \dots, \frac{\text{rotary\_dim}}{2} - 1\}$ at position $p$:

$$
\omega_j = \theta_{\text{base}}^{-2j / \text{rotary\_dim}}, \qquad \alpha_{p,j} = p \cdot \omega_j
$$

$$
\begin{bmatrix} y_1 \\ y_2 \end{bmatrix} =
\begin{bmatrix} \cos\alpha_{p,j} & -\sin\alpha_{p,j} \\ \sin\alpha_{p,j} & \cos\alpha_{p,j} \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
=
\begin{bmatrix} x_1 \cos\alpha_{p,j} - x_2 \sin\alpha_{p,j} \\ x_2 \cos\alpha_{p,j} + x_1 \sin\alpha_{p,j} \end{bmatrix}
$$

### Critical Trap: Split-Half vs Adjacent-Interleaved Pairing

Two incompatible channel-pairing conventions exist across open models:

| Convention | Pairs $(x_1, x_2)$ | Used By | Scalar Implementation |
| :--- | :--- | :--- | :--- |
| **`RopePairing::SplitHalf`** (`rotate_half`) | `(j, j + rotary_dim / 2)` | **Llama, Qwen2/2.5, Mistral** | **Implemented in Phase 2A** |
| Interleaved / Adjacent (RoFormer/GPT-NeoX orig) | `(2j, 2j + 1)` | Original RoFormer, older GPT-J/DeepSeek-style | Explicitly not confused; future `RopePairing` variant if needed |

Swapping these two conventions produces plausible-looking tensors with completely broken attention! Mnemosyne models `RopePairing` as a strict enum so callers must choose explicitly. Furthermore, computing `inv_freq` and `pos * inv_freq` in **`f64`** before casting `cos`/`sin` to `f32` gave **0.0 max absolute error** against PyTorch even at `theta = 1_000_000.0` and high position offsets (where naive `f32` `powf` + trig drifted up to `~4.8e-5`).

---

## 11. Matrix Multiplication (`matmul`)

For $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$:

$$
C_{i,j} = \sum_{p=0}^{K-1} A_{i,p} B_{p,j}, \qquad C \in \mathbb{R}^{M \times N}
$$

- **Total FLOPs:** Each of the $MN$ outputs performs $K$ multiplications and $K$ additions (FMA count $= K$):
  $$\text{FLOPs} = 2 M N K$$
- **Logical memory bytes (F32):** Read $A$ ($4MK$), read $B$ ($4KN$), write $C$ ($4MN$):
  $$\text{Bytes}_{\min} = 4(MK + KN + MN)$$
- **Phase 2A behavior:** [`matmul_into`](../../crates/mnemosyne-cpu/src/kernels/scalar.rs#L763) uses deterministic `i, j, p` `f32` accumulation, indexes arbitrary strided views (`lhs.strides()`, `rhs.strides()`), zero-fills $C$ when $K = 0$, and never copies transposed weight tensors into temporary contiguous buffers.

### Surpise in Measured Benchmarks: Why Transposed Weights Beat Row-Major `RHS`!

Look at our measured Windows `i5-14600K` release baselines (`phase2a_scalar`):
- `matmul_rect_32x512x256` (`[32, 512] x [512, 256]`, contiguous `[256, 1]` strides): **`1918.20 us` (`4.37 GFLOP/s`)**
- `matmul_transposed_w_32x512x256` (`[32, 512] x [256, 512].T`, `rhs` strides `[1, 512]`): **`1575.60 us` (`5.32 GFLOP/s`)** — **18% faster when transposed!**

Why? In naive `i, j, p` order, inner loop `p in 0..K` computes:
- `lhs[i, p]` with `lhs_col_stride = 1` (sequential!)
- `rhs[p, j]` with `rhs_row_stride`:
  - When `rhs` is normal row-major `[K, N]`, `rhs_row_stride = N = 256` floats = **1024-byte stride per `p` step**! Every step jumps 16 cache lines across columns.
  - When `rhs` is `[N, K].transpose(0, 1)` (the exact linear weight layout $W \in \mathbb{R}^{N \times K}$ stored by PyTorch/Llama `nn.Linear`!), `rhs_row_stride = 1`! Both `lhs` and `rhs` stream sequentially across cache lines (`stride = 1`), giving the hardware prefetcher contiguous reads and higher scalar throughput!

---

## 12. Matrix-Vector Multiplication (`matvec`)

Single-sequence autoregressive token generation (**decode**) processes $M = 1$ token at a time. A linear projection $y = W x$ uses $W \in \mathbb{R}^{M_{\text{out}} \times K_{\text{in}}}$ (`out_features x in_features`, already stored row-major along `K_in`) and $x \in \mathbb{R}^{K_{\text{in}}}$:

$$
y_i = \sum_{k=0}^{K_{\text{in}}-1} W_{i, k} \cdot x_k, \qquad i \in \{0, \dots, M_{\text{out}} - 1\}
$$

- **FLOPs:** $2 M_{\text{out}} K_{\text{in}}$
- **Bytes read/written (`F32`):** $4(M_{\text{out}} K_{\text{in}} + K_{\text{in}} + M_{\text{out}}) \approx 4 M_{\text{out}} K_{\text{in}}$
- **Measured scalar baseline (`i5-14600K`):**
  - `matvec_1024x1024` (`kernel_only`): `394.60 us` (`5.31 GFLOP/s`, `10.65 GB/s`)
  - `matvec_4096x4096` (`kernel_only`): `6951.00 us` (`4.83 GFLOP/s`, `9.66 GB/s`)

Look closely at `9.66 GB/s` on a dual-channel DDR4/DDR5 desktop whose DRAM bandwidth is tens of GB/s: a **single-threaded scalar accumulation chain** (`acc += w * x`) has an FP addition loop-carried latency dependency of 3–4 CPU cycles per element, preventing a single scalar core from even saturating DRAM bandwidth! Phase 2B (`AVX2`/`FMA` multi-accumulators + `rayon` row parallelism) and Phase 7 (`Q4_0`/`Q8_0` weight quantization reducing weight bytes $4\times\text{–}8\times$) directly target this decode bottleneck.

---

## 13. Arithmetic Intensity ($\text{AI}$)

**Arithmetic Intensity** measures compute operations performed per byte transferred across memory:

$$
\text{AI} = \frac{\text{FLOPs}}{\text{Bytes Moved}} \quad [\text{FLOP / Byte}]
$$

Using the Phase 2A FP32 definitions (4 bytes per element):

| Operator | Shape Example | FLOPs | Min Bytes Moved (`F32`) | Arithmetic Intensity |
| :--- | :--- | :--- | :--- | :--- |
| `add` / `mul` | `[N]` | $N$ | $12N$ (read 2, write 1) | **$0.083$ FLOP/B** |
| `silu` / `rope` | `[N]` | $\sim 5\text{–}6N$ (incl. exp/trig) | $8N$ (read 1, write 1) | **$< 1$ FLOP/B** |
| `rmsnorm` / `softmax` | `[M, D]` | $\sim 3\text{–}5 MD$ | $8MD$ (or $12MD$ uncaching) | **$< 1$ FLOP/B** |
| **`matvec` (Decode)** | `[4096, 4096] x [4096]` | $2MK \approx 3.36 \times 10^7$ | $\approx 4MK = 67.1$ MB | **$0.50$ FLOP/B** |
| `matmul` (Prefill $M=16$) | `[16, 256] x [256, 512]` | $2MNK = 4.19 \times 10^6$ | $4(MK+KN+MN) = 573$ KB | **$7.31$ FLOP/B** |
| **`matmul` (Prefill $M=256$)** | `[256, 256] x [256, 256]` | $2N^3 = 3.36 \times 10^7$ | $12 N^2 = 786$ KB | **$42.67$ FLOP/B** |

Notice how `matmul` AI scales with batch/sequence tokens $M$: when $M = K = N$, $\text{AI} = \frac{2N^3}{12N^2} = \frac{N}{6}$ grows linearly with matrix size, whereas `matvec` stays stuck at **0.5 FLOP/B** in FP32 regardless of model size!

---

## 14. Compute-Bound vs Memory-Bound (The Roofline Model)

The **Roofline Model** caps achievable performance $P$ (GFLOP/s) by whichever ceiling hits first:

$$
P \le \min\bigl(P_{\text{peak\_compute}},\; \text{BW}_{\text{mem}} \times \text{AI}\bigr)
$$

Where the **ridge point** $\text{AI}_{\text{ridge}} = P_{\text{peak\_compute}} / \text{BW}_{\text{mem}}$ separates the two regimes:
- **Memory-bandwidth-bound ($\text{AI} < \text{AI}_{\text{ridge}}$):** Decode (`matvec`, `AI = 0.5`), `add`, `mul`, `rmsnorm`, `softmax`, `embedding_lookup`, KV-cache reads. Even an infinitely fast ALU waits on RAM/unified memory fetches. Adding vector lanes only helps up to DRAM saturation; **reducing bytes moved** (quantization, operator fusion, SnapKV/KIVI compression, buffer reuse) directly increases tok/s.
- **Compute-bound ($\text{AI} \ge \text{AI}_{\text{ridge}}$):** Long-sequence prefill (`matmul` for large $M$, $N$, $K$). Here CPU AVX2+FMA / ARM64 NEON / Apple Metal matrix units + cache blocking (`L1`/`L2` tiling) unlock huge speedups.

**Concrete Measured Proof of Allocation/Page-Commit Overhead (`kernel_only` vs `alloc_inclusive`):**
On Windows x86-64 (`i5-14600K`):
- `add_4096`: `kernel_only = 0.40 us (121.66 GB/s L1-resident)` vs `alloc_inclusive = 0.83 us` (`~0.43 us` allocator overhead)
- `add_65536` (`256 KB`): `kernel_only = 4.70 us (167.33 GB/s L2-resident)` vs `alloc_inclusive = 73.10 us` (`~68 us` dominated by OS/allocator heap page allocation & zero-commit + drop!)
- `add_1048576` (`4 MB`): `kernel_only = 166.70 us (75.48 GB/s)` vs `alloc_inclusive = 1077.50 us` (`~911 us` OS virtual memory commit + page-fault overhead!)

While `matvec_4096x4096` allocates only a 16 KB output (`6951 us` vs `7574 us`), large intermediate activations like `[batch, seq, hidden]` suffer heavily if allocated and unmapped every layer. Separating `*_into` from `ops::*` exposes this exact systems cost transparently!

---

## 15. How These Operators Compose Into a Transformer Layer

One pre-norm Llama/Qwen decoder layer (coming in **Phase 3**) strings together **every single Phase 2A operator**:

1. **Token entry (layer 0 only):** $x \leftarrow \text{embedding\_lookup}(W_{\text{tok}}, \text{tokens})$
2. **Pre-attention norm:** $h \leftarrow \text{rmsnorm}(x, \gamma_{\text{attn}}, \epsilon)$
3. **QKV projections:** $Q = h W_Q^\top,\; K = h W_K^\top,\; V = h W_V^\top$ (`matmul` in prefill, `matvec` in decode)
4. **Positional encoding:** $Q \leftarrow \text{rope}(Q, \text{pos}, \theta),\; K \leftarrow \text{rope}(K, \text{pos}, \theta)$
5. **Attention scores & weights:** $S = \frac{Q K^\top}{\sqrt{d_h}}$, optional causal mask $+\; (-\infty)$, $P = \text{softmax}(S, \text{axis}=-1)$
6. **Context projection + Residual:** $O = (P V) W_O^\top$, then $x \leftarrow \text{add}(x, O)$
7. **Pre-MLP norm:** $h \leftarrow \text{rmsnorm}(x, \gamma_{\text{mlp}}, \epsilon)$
8. **SwiGLU MLP + Residual:** $u = \text{mul}(\text{silu}(h W_{\text{gate}}^\top),\; h W_{\text{up}}^\top)$, $d = u W_{\text{down}}^\top$, then $x \leftarrow \text{add}(x, d)$
9. **Final head:** $z \leftarrow \text{rmsnorm}(x, \gamma_{\text{final}}, \epsilon) W_{\text{lm\_head}}^\top$ -> logits `[vocab_size]`!

---

## Optimization Roadmap from Scalar Baseline (Phases 2B, 6, 7, 13)

1. **Phase 2B (AVX2/FMA on x86-64, NEON on Apple Silicon):**
   - Replace stride-1 `rhs` jump in `matmul` with cache-blocked `i, p, j` + packed `M_r x N_r` micro-kernels (`8`-wide AVX2 `fmadd`, `4`-wide NEON `vfmaq`).
   - Multi-accumulator SIMD dot products in `matvec` + `rayon` across output rows `M_out`.
   - Fast polynomial `exp` approximation in SIMD for `silu`/`softmax` (validated against Phase 2A scalar oracle!).
2. **Phase 6 (Apple Metal):** Offload high-AI prefill `matmul` and bandwidth-bound `matvec` across Apple M4's wide unified memory GPU cores.
3. **Phase 7 (`Q4_0` / `Q8_0`):** Shrink `W` in `matvec` from 4 bytes/param down to 0.56–1.06 bytes/param, raising effective decode tok/s proportionally to memory bandwidth saved.
4. **Phase 13 (Buffer reuse & Fusion):** Fuse residual `add` + `rmsnorm`, fuse `silu * up` in SwiGLU, and pre-allocate reusable `MemoryCategory::Scratch` workspaces (`*_into`) to eliminate the ~0.9 ms page-fault overhead seen on 4 MB activations.

---

## Review Questions

1. Suppose $A$ has shape `[4, 1, 8]` and $B$ has shape `[0, 8]`. What is `broadcast_shapes(&A, &B)`, what are the resulting broadcast strides for $A$ and $B$, and why must `binary_into` return before reading any element?
2. Why does `silu_f32` switch formulas at `x = 0.0`? What happens if someone evaluates `x * exp(x) / (1.0 + exp(x))` for `x = 120.0_f32`?
3. Explain the difference between `softmax([0.0, -inf])` and `softmax([-inf, -inf])` in PyTorch and Mnemosyne. Why is the latter `NaN` while the former is `[1.0, 0.0]`?
4. Why did `matmul_transposed_w_32x512x256` run faster (`1575.6 us`) than `matmul_rect_32x512x256` (`1918.2 us`) in our Windows scalar release benchmark?
5. At `add_1048576` (4 MB output), why was `kernel_only` `166.7 us` while `alloc_inclusive` was `1077.5 us`? Which Phase 2A API boundary makes this cost observable, and which future phase eliminates it?

## Hands-On Exercises

1. **Trace a Broadcast Odometer by Hand:** Given `lhs` shape `[2, 1]` (`strides=[1, 1]`, `offset=3`) and `rhs` shape `[2, 3]` (`strides=[6, 2]`, `offset=1`), compute the broadcast strides for target shape `[2, 3]` and trace every `(lhs_off, rhs_off)` pair visited by `LayoutOdometer::advance_pair`. Verify your answer against `Layout::broadcast_strides_for` in `crates/mnemosyne-core/src/layout.rs`.
2. **Verify RoPE Norm Preservation:** Add a temporary test or inspect `tests/phase2a_memory_and_properties.rs` to verify $\| \text{rope}(x) \|_2 \approx \| x \|_2$ for each head vector when `base_theta = 1_000_000.0` and `pos = 4096`. Compare `f64` frequency math vs `f32` frequency math against `torch` in `reference-python/mnemosyne_ref/phase2_oracle.py`.
3. **Predict Matmul Cache Behavior:** Estimate the memory footprint of `lhs` (`32x512`), `rhs` (`512x256`), and `out` (`32x256`) in bytes. Check which of L1d (32–48 KB), L2 (1.25–2 MB per P-core on 14th Gen Intel), or L3 each matrix fits into, and benchmark `matmul_into` with `i, p, j` loop order mentally vs `i, j, p` to see how cache locality changes when `rhs` is row-major vs transposed.
