# 00 — Memory Roofline & Strided Tensor Layouts

Before writing a single matrix multiplication kernel or Metal shader, an ML
systems engineer must understand **two foundational ideas**:
1. How logical $N$-dimensional tensors map onto flat 1D byte arrays (`Shape`, `Strides`, `Layout`).
2. Why LLM inference on commodity hardware is overwhelmingly governed by **memory bandwidth** and **memory capacity** rather than raw FLOPs.

---

## 1. Mathematical Foundations

### Strided Addressing Formula
An $R$-dimensional tensor with shape $S = (d_0, d_1, \dots, d_{R-1})$, element
strides $\Delta = (\delta_0, \delta_1, \dots, \delta_{R-1})$, base element offset
$o_0$, and element byte width $w$ maps a valid multi-index
$i = (i_0, i_1, \dots, i_{R-1})$ (where $0 \le i_k < d_k$) to a flat element
index and byte offset:

$$
\text{elem\_offset}(i) = o_0 + \sum_{k=0}^{R-1} i_k \cdot \delta_k, \qquad
\text{byte\_offset}(i) = w \cdot \text{elem\_offset}(i)
$$

For a contiguous row-major (C-order) layout starting at $o_0 = 0$:

$$
\delta_{R-1} = 1, \qquad \delta_k = \prod_{m=k+1}^{R-1} d_m \quad (0 \le k < R-1)
$$

### Arithmetic Intensity & the Roofline Model
Let $F$ be floating-point operations performed and $B$ be bytes transferred
between main memory (DRAM / unified memory) and compute registers.
**Arithmetic intensity** $I$ (FLOPs/byte) is:

$$
I = \frac{F}{B}
$$

Attainable performance $P$ (FLOP/s) on hardware with peak compute $P_{\text{peak}}$
and peak memory bandwidth $BW_{\text{peak}}$ is bounded by:

$$
P \le \min\bigl(P_{\text{peak}},\; I \cdot BW_{\text{peak}}\bigr)
$$

The **ridge point** $I^* = P_{\text{peak}} / BW_{\text{peak}}$ separates:
- **Memory-bandwidth-bound** regime ($I < I^*$): compute units stall waiting for bytes.
- **Compute-bound** regime ($I \ge I^*$): compute units run near peak throughput.

---

## 2. Tensor Dimensions

Consider a 4D KV cache tensor in `mnemosyne-core`:
- Shape: `[B, H_kv, T, D_h] = [2, 8, 16, 64]` ($B$ batch, $H_{kv}$ KV heads, $T$ sequence length, $D_h$ head dimension).
- Contiguous row-major element strides: `[8192, 1024, 64, 1]`.
- Logical element count: $2 \times 8 \times 16 \times 64 = 16{,}384$ elements.
- Transposing axes `1` and `2` (`transpose(1, 2)`) changes metadata only:
  - New shape: `[2, 16, 8, 64]`
  - New strides: `[8192, 64, 1024, 1]`
  - Zero bytes copied; `is_contiguous()` becomes `false`.

---

## 3. Memory Representation

- **Decoupled element strides:** `mnemosyne_core::Strides` stores offsets in **elements**, not bytes. Multiplying by `dtype.size_bytes()` happens only at byte-offset calculation (`Layout::byte_offset`), keeping shape/transpose logic identical across `F32` (4 B), `BF16`/`F16` (2 B), and `I8`/`U8` (1 B).
- **View safety via `required_storage_bytes()`:** A sliced or strided view can have a small `size_bytes()` (e.g., `[2, 2]` F32 = 16 B) while spanning a much wider backing buffer (`offset=2, strides=[4, 1]` reaches element index $2 + 1\cdot 4 + 1\cdot 1 = 7$, requiring $8 \times 4 = 32$ B). `Layout` verifies this bound eagerly on construction.
- **Unit dimensions (`dim == 1`):** Because valid index $i_k$ can only be `0`, `i_k * delta_k = 0` regardless of `delta_k`. Thus `Layout::is_contiguous()` skips dimensions of length `1`, matching PyTorch semantics.

---

## 4. Numerical Stability & Arithmetic Safety

While `Layout` manipulates integer indices rather than floats, silent integer
overflow in tensor indexing is a classic source of memory corruption and wrong
strides:
- Every product (`Shape::checked_num_elements`, `Strides::row_major`, `Layout::required_storage_bytes`, `Layout::byte_offset`) uses `checked_mul` / `checked_add`.
- Overflow returns `MnemosyneError::SizeOverflow` instead of wrapping in release mode.
- Sub-byte packed formats (`Q4_0`, KIVI 2-bit) are deliberately **excluded** from scalar byte-per-element strides so fractional-byte addressing bugs cannot occur.

---

## 5. Computational Complexity

Let's compare the two phases of LLM inference for a linear projection $y = x W^T$ with weight $W \in \mathbb{R}^{N \times K}$:
- **Decode ($M = 1$ token, GEMV):**
  - Operations: $F = 2 N K$ FLOPs (1 multiply + 1 add per weight).
  - Bytes read (F16 weights): $B \approx 2 N K + 2 K + 2 N \approx 2 N K$ bytes.
  - Arithmetic intensity:
    $$I_{\text{decode}} = \frac{2 N K}{2 N K} \approx 1\;\text{FLOP/byte}$$
- **Prefill ($M = 512$ tokens, GEMM):**
  - Operations: $F = 2 M N K$ FLOPs.
  - Bytes moved (assuming $W$ fits or is tiled in cache): $B \approx 2 N K + 2 M K + 2 M N$.
  - For $M = 512$ and $N=K=4096$:
    $$I_{\text{prefill}} \approx \frac{2 M N K}{2 N K} = M \approx 512\;\text{FLOP/byte}$$
  *(Actual DRAM traffic depends on cache blocking/tiling effectiveness.)*

---

## 6. Memory Bandwidth Implications

Because $I_{\text{decode}} \approx 1$ FLOP/byte (in FP16) or $\approx 4$ FLOP/byte (in 4-bit weights, since $2\text{ FLOPs} / 0.5\text{ B} = 4$), **single-batch autoregressive decode is almost purely memory-bandwidth bound** on both target machines:
- Reading a 7B model in FP16 moves ~14 GB **per generated token**.
- Reading the same 7B model in 4-bit quantization moves ~3.5–4.0 GB **per token**—giving nearly a $3.5\times$ decode speedup *plus* fitting inside 16 GB RAM alongside a KV cache!
- Furthermore, non-contiguous transposed views (`strides=[8192, 64, 1024, 1]`) break spatial locality: sequential reads along an uncontiguous axis jump by `1024 * 2 = 2048` bytes per step, hurting cache-line utilization and hardware prefetchers unless materialized or tiled carefully.

---

## 7. Hardware-Specific Optimization Opportunities

| Hardware Aspect | Work PC: Intel Core i5-14600K (16 GB RAM) | Home: Apple Mac mini M4 (16 GB Unified) |
| :--- | :--- | :--- |
| **Memory Topology** | Host DRAM (CPU-only; no discrete GPU VRAM) | Unified SoC memory shared zero-copy by CPU & Metal GPU |
| **SIMD / Compute** | AVX2 (256-bit), FMA, F16C, AVX-VNNI (`i8` dot), hybrid 14C/20T | ARM64 NEON (128-bit), FP16, DotProd + Metal SIMD-group matrix ops |
| **Cache / Alignment** | 64-byte cache lines; AVX2 prefers 32-byte aligned loads | 128-byte cache lines on Apple Silicon; Metal buffers prefer page/16B alignment |
| **Primary Decode Bottleneck** | Dual-channel DDR4/DDR5 DRAM bandwidth (~50–90 GB/s class depending on DIMMs) | High-bandwidth unified LPDDR5X (~120 GB/s class on base M4) |
| **Key Mnemosyne Strategy** | Quantized weights (`Q4`) + AVX2/VNNI fused dequantize-dot + cache-blocked prefill | Metal zero-copy unified buffers + MSL tiled GEMV/FlashAttention + KIVI KV |

*(Hardware bandwidth numbers above are qualitative architecture context, not benchmark claims; actual achieved bandwidth will be measured in Phase 2/6 via `benchmarks/`.)*

---

## 8. Trade-Offs (Speed, Memory, Accuracy)

1. **Zero-Copy Strided Views vs Contiguous Materialization:**
   - *View (`transpose`)*: $O(1)$ time, $0$ extra memory, but slower non-unit-stride inner loops.
   - *Materialize (`contiguous()`)*: $O(\text{bytes})$ copy and temporary `MemoryLedger` allocation, but unlocks sequential SIMD/Metal vector loads.
2. **DType Width (`F32` vs `F16`/`BF16` vs `Q4`):**
   - `F32` (4 B/param): highest precision, $4\times$ bandwidth cost vs `Q8`, $8\times$ vs `Q4`, exceeds 16 GB RAM even for 7B models.
   - `F16`/`BF16` (2 B/param): halves memory and bandwidth, minor rounding variance (requires `F32` accumulation).
   - `Q4` (~0.5 B/param + scales): unlocks 7B–8B models in 16 GB RAM and speeds up bandwidth-bound decode, at the cost of measurable quantization error verified via perplexity and KL divergence.
