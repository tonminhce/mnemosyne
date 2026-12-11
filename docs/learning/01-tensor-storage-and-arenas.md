# 01 — Tensor Storage, Views, Reference Counting, and Memory Accounting

In Phase 0 we built pure metadata (`DType`, `Shape`, `Strides`, `Layout`, `MemoryLedger`).
In Phase 1 we connect that metadata to **real heap memory** via `MemoryReservation`,
`CpuStorage`, `Storage`, and `Tensor`. This guide teaches how physical storage,
logical views, RAII memory accounting, and cache-line behavior interact—including
concrete numbers measured on our Intel Core i5-14600K work machine.

---

## 1. Mathematical Foundations

### Physical vs Logical Representation
A tensor separates **what bytes live in RAM** from **how indices map to them**:
- **Physical Storage (`CpuStorage`):** A contiguous 1D array $M[0 \dots C-1]$ of $N \le C$ initialized elements of type `DType` (capacity $C$, logical element length $N$).
- **Logical Tensor View (`Tensor` = `Arc<Storage>` + `Layout`):** A tuple $(S, \Delta, o_0)$ where shape $S = (d_0, \dots, d_{R-1})$, element strides $\Delta = (\delta_0, \dots, \delta_{R-1})$, and storage offset $o_0 \ge 0$ define a mapping:

$$
\phi(i_0, \dots, i_{R-1}) = o_0 + \sum_{k=0}^{R-1} i_k \delta_k
$$

Every valid multi-index $0 \le i_k < d_k$ must satisfy $\phi(i) < N$.
Because $\delta_k \ge 0$ (Project Mnemosyne forbids negative strides), the
maximum reachable index in a non-empty view is attained at $i_k = d_k - 1$:

$$
\phi_{\max} = o_0 + \sum_{k=0}^{R-1} (d_k - 1)\delta_k
$$

Thus `Layout::required_storage_elements()` checks $\phi_{\max} + 1 \le N$ once at
view construction time—eliminating per-element bounds checks inside future inner
loops while guaranteeing memory safety.

### Stride Transformations
1. **Row-Major (C-Order) Contiguous Strides:**
   $$\delta_{R-1} = 1, \qquad \delta_k = \prod_{m=k+1}^{R-1} \max(d_m, 1)$$
   Notice $\max(d_m, 1)$ matches PyTorch's convention for zero-sized shapes like `[2, 0, 4]` $\to$ strides `[4, 4, 1]`.
2. **Permute / Transpose:** Given a bijection $\pi$ on $\{0, \dots, R-1\}$:
   $$d'_k = d_{\pi(k)}, \qquad \delta'_k = \delta_{\pi(k)}, \qquad o'_0 = o_0$$
3. **Narrow / Strided Slice along axis $a$ ($[s, e)$ with step $p \ge 1$):**
   $$o'_0 = o_0 + s \cdot \delta_a, \qquad d'_a = \left\lceil \frac{e - s}{p} \right\rceil, \qquad \delta'_a = p \cdot \delta_a$$
4. **Zero-Copy `view` Compatibility:** Adjacent non-unit axes $(d_{k}, \delta_k)$ and $(d_{k+1}, \delta_{k+1})$ can merge into one contiguous subspace iff $\delta_k = d_{k+1}\delta_{k+1}$. Any `view` target shape that factors those subspaces right-to-left without crossing a non-merged boundary succeeds in $O(R)$ metadata work with **0 bytes copied**; otherwise `view` fails and `reshape` falls back to `contiguous()`.

### Worked Numerical Example
Take a 3D tensor `A` of shape `[2, 3, 4]` with contiguous `F32` storage `[0, 1, ..., 23]` ($o_0 = 0, \Delta = [12, 4, 1]$):
1. `B = A.narrow(0, 1, 1)` $\implies S_B=[1, 3, 4], \Delta_B=[12, 4, 1], o_B = 0 + 1 \cdot 12 = 12$.
   - Is `B` contiguous? Yes! Axis `0` has length `1`, so its stride `12` is ignored; axes `1, 2` have strides `[4, 1]`.
2. `C = B.view([3, 4])` $\implies S_C=[3, 4], \Delta_C=[4, 1], o_C = 12$ (0 bytes copied!).
3. `D = C.transpose(0, 1)` $\implies S_D=[4, 3], \Delta_D=[1, 4], o_D = 12$ (`is_contiguous() == false`).
4. Read `D[2, 1]`:
   $$\phi(2, 1) = 12 + 2 \cdot 1 + 1 \cdot 4 = 18 \implies \text{element } 18 \text{ (byte offset } 72\text{)}$$
   Check against original `A[1, 1, 2]`: $1\cdot 12 + 1\cdot 4 + 2\cdot 1 = 18$. Exact match!

---

## 2. Tensor Dimensions (Transformer & KV-Cache Relevance)

In a decoder-only Transformer with $B$ batch, $H_{kv}$ KV heads, sequence length
$T$, and head dimension $D_h$:
- Logical KV cache layout is often `[B, H_kv, T, D_h]` (contiguous along `D_h` so dot products $q \cdot k_t$ stream sequentially) or `[B, T, H_kv, D_h]` when appended token-by-token from projections.
- Switching between `[B, H_kv, T, D_h]` and `[B, T, H_kv, D_h]` via `transpose(1, 2)` is **zero-copy** (~79 ns in our Phase 1 release benchmark!), whereas materializing a non-contiguous view via `contiguous()` copies $B \cdot H_{kv} \cdot T \cdot D_h \cdot w$ bytes.
- Grouped-Query Attention (GQA) repeats KV heads across $G = H_q / H_{kv}$ query heads; zero-copy `narrow`, `transpose`, and `view` let attention kernels slice `[1, H_kv, T_cur, D_h]` out of a pre-allocated `[1, H_kv, T_max, D_h]` KV buffer without re-allocating every decode step.

---

## 3. Memory Representation, Ownership & RAII Accounting

### Source Code Walkthrough
1. **RAII Reservation (`crates/mnemosyne-core/src/memory.rs`):**
   - `MemoryLedger::try_reserve(&Arc<MemoryLedger>, category, bytes)` atomically verifies `total_bytes + bytes <= hard_limit_bytes` under a `Mutex` and returns a `MemoryReservation` guard.
   - `MemoryReservation::drop` calls `ledger.release_on_drop(...)` unconditionally (recovering gracefully even if a mutex was poisoned so `Drop` never double-panics).
2. **Fallible Safe Storage (`crates/mnemosyne-core/src/storage.rs`):**
   - `CpuStorage::zeros` reserves bytes in `MemoryLedger` **before** calling `Vec::try_reserve_exact(len)`. If host allocation fails, returning `Err(AllocationFailed)` drops `MemoryReservation`, rolling back the ledger automatically!
   - If the allocator grants `capacity > len`, `reconcile_capacity` calls `reservation.try_grow(...)` so `MemoryLedger` reflects actual backing capacity.
3. **Immutable Shared `Tensor` (`crates/mnemosyne-core/src/tensor.rs`):**
   - `Tensor` holds `{ storage: Arc<Storage>, layout: Layout }`.
   - `Tensor::clone`, `transpose`, `permute`, `narrow`, `slice`, and `view` only `Arc::clone(&self.storage)` (~79–203 ns) and construct a new `Layout`—**zero data copy and zero duplicate ledger billing**.
   - Only when the **final** `Tensor` (or view) referencing that `Arc<Storage>` is dropped does `CpuStorage` drop, triggering `MemoryReservation::drop` and returning those bytes to `MemoryLedger`.
   - Why **immutable** storage? Because multiple views alias the same `Arc<Storage>` across arbitrary offsets and strides; preventing casual in-place mutation eliminates data races and silent aliasing corruption. (Future KV-cache append buffers in Phase 3/9 will use explicit, controlled write interfaces.)

### What `MemoryLedger` Tracks vs Does Not Track
- **Tracked:** Managed tensor backing buffer capacity (`Vec::capacity() * element_size_bytes`) across `Weights`, `KvCache`, `Activations`, `Scratch`, and `Other`.
- **Not Tracked:** Total OS process RSS, system allocator slab/metadata overhead, stack frames, `Arc` refcount control blocks (~16 bytes), and tiny `Shape`/`Strides` `Vec<usize>` vectors.

---

## 4. Numerical Stability & Arithmetic Safety

Even in pure storage/view code without floating-point math ops:
- Every element count, stride product, offset addition, and byte-capacity calculation uses `checked_mul` / `checked_add`, surfacing `MnemosyneError::SizeOverflow`.
- `Shape::checked_num_elements()` checks `dims.contains(&0)` up front so `[usize::MAX, 2, 0]` and `[0, 2, usize::MAX]` both consistently return `0`.
- `Tensor::from_parts_checked` is private: external callers cannot construct an arbitrary `Layout` that reads past `storage.len()`.
- `Tensor::as_contiguous_f32_slice()` explicitly rejects non-contiguous views instead of silently returning underlying storage bytes in the wrong logical order!

---

## 5. Alignment, Cache Lines, and Contiguous vs Non-Contiguous Access

- **Natural vs SIMD Alignment (ADR 0005):** Phase 1 uses 100% safe `Vec<f32>`, which guarantees 4-byte alignment (`align_of::<f32>()`), **not** 64-byte cache-line or 32-byte AVX2 alignment. `StorageDiagnostics::guaranteed_alignment_bytes` reports `4` honestly.
- **Why Cache Lines & Contiguity Matter:** Modern CPUs fetch RAM in **64-byte cache lines** (x86-64) or **128-byte cache lines** (Apple Silicon M4).
  - *Contiguous traversal (`stride = 1`)* loads 16 `f32` values per 64-byte cache line and lets the hardware prefetcher stream ahead sequentially.
  - *Strided traversal (`stride = 1024` floats = 4096 bytes)* touches only **4 useful bytes per 4096-byte OS page / 64-byte cache line** (6.25% cache-line efficiency!) and jumps a full 4 KiB page on every read, thrashing L1/TLB prefetchers.

---

## 6. Computational Complexity & Memory Bandwidth Implications

Let $N$ be the logical element count of a view (`numel`) and $w$ be element width in bytes:
- **Zero-copy ops (`clone`, `transpose`, `permute`, `narrow`, `slice`, `view`):** $O(R)$ time in tensor rank $R \le 8$, $O(1)$ storage allocations ($0$ heap data bytes moved).
- **`contiguous()` on an already contiguous view:** $O(1)$ (`Arc::clone`, $0$ bytes copied).
- **`contiguous()` on a non-contiguous view:** $O(N)$ reads + $O(N)$ writes = $2 N w$ bytes transferred across the memory hierarchy.

**Observed Phase 1 Baselines on Windows x86-64 (Intel i5-14600K, `release` build):**
From `benchmarks/baselines/phase1_windows_x86_64.json`:
- `tensor_clone_1024x1024_f32`: **97.0 ns** median (0 B allocated)
- `tensor_transpose_zero_copy_1024x1024_f32`: **79.0 ns** median (0 B allocated)
- `tensor_zeros_1024x1024_f32` (4 MiB dense zero-init): **637.35 µs** median (~6.58 GB/s single-thread zero-fill + OS page fault)
- `tensor_contiguous_transpose_1024x1024_f32` (4 MiB `[1024, 1024]^T` where every step jumps 4096 bytes): **3,544.40 µs (3.54 ms)** median — **5.56x slower** than sequential 4 MiB `zeros` initialization due to stride-4096B cache/TLB misses!
- `tensor_contiguous_kv_2x8x64x64_f32` (256 KiB 4D KV transpose `(1, 2)` where inner `head_dim=64` stays contiguous): **178.70 µs** median (~2.93 GB/s combined read+write despite non-contiguous outer axes, because 64-element inner rows stay cache-line friendly!).

---

## 7. Hardware-Specific Optimization Opportunities (Future Phases)

1. **Blocked Cache-Oblivious Transpose (`Phase 2`):** Tiling 2D transpose materialization into $32 \times 32$ or $64 \times 64$ blocks in L1 cache eliminates the 4096-byte page-stride miss seen in `[1024, 1024]^T`.
2. **64-Byte Aligned Storage & Decode Buffer Pool (`ADR 0005`):** Eliminating repeated `~637 µs` OS page-fault allocations per decode step by reusing pooled buffers for transient `Activations` and `Scratch`.
3. **Apple Silicon Unified Memory (`Phase 6`):** Page-aligned (4 KiB / 16 KiB) Metal buffers can wrap the same unified physical memory for CPU + GPU without PCIe copies—preserving `Storage` abstraction boundaries we established in Phase 1.

---

## 8. Trade-Offs: Speed, Memory, Accuracy

| Design Choice | Speed Impact | Memory Impact | Accuracy / Safety Impact |
| :--- | :--- | :--- | :--- |
| **Zero-copy `transpose`/`slice` + lazy `contiguous()`** | `~79–203 ns` view creation; saves milliseconds when fused kernels read strided layouts directly | `0` extra bytes until materialization is actually needed | Identical logical elements; strict bounds checked once at view creation |
| **`reshape` auto-materializes; `view` rejects** | Prevents accidental hidden copies in hot paths if caller chooses `.view()` | `reshape` temporarily holds 2x buffer bytes (`orig` + `contiguous`) while both live | Guarantees predictable memory ceilings under `MemoryLedger` |
| **Single `Mutex<LedgerState>` in `MemoryLedger`** | `46.0 ns` uncontended, `~266–275 ns` at 4–8 contending threads; negligible vs `~637 µs` multi-MB allocs, noticeable if called per tiny scalar | Negligible (`< 100 B` per ledger) | Exact atomic enforcement of `hard_limit_bytes` with zero race conditions |
| **Safe `Vec<T>` vs custom 64B allocator (Phase 1)** | Natural 4B alignment for `F32`; deferred SIMD alignment until Phase 2B | Zero extra padding waste | 100% safe Rust (`unsafe_code = "deny"`) |
