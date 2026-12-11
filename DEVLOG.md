# Project Mnemosyne — Development Log (`DEVLOG.md`)

This log preserves exact engineering state, verified command outputs, decisions,
caveats, and next steps so any coding agent or developer can resume seamlessly
on either the **Work PC (Windows x86-64)** or **Home Mac mini M4 (macOS ARM64)**.

---

## Session 0 — 2026-12-11 (Work PC: Windows 11 x86-64) — Phase 0 Complete

### 1. Completed Work
- **Git & Workspace Tooling:**
  - Initialized local Git repository on branch `main` (`git init -b main`).
  - Added `.gitignore`, `rust-toolchain.toml` (`channel = "stable"`, `rustfmt`, `clippy`), `rustfmt.toml` (`edition = "2024"`, `max_width = 100`), and root `Cargo.toml` (`resolver = "3"`, `unsafe_code = "deny"`, `missing_docs = "warn"`, `clippy::pedantic`).
- **Rust Workspace Crates (Zero External Dependencies in Phase 0):**
  - `crates/mnemosyne-core` (`src/lib.rs`, `error.rs`, `dtype.rs`, `device.rs`, `layout.rs`, `memory.rs`):
    - Implemented `MnemosyneError` / `Result<T>` with explicit rank, stride, axis, overflow, out-of-bounds, device, and memory budget error variants.
    - Implemented `DType` (`F32`, `F16`, `BF16`, `I8`, `U8`, `I32`), `Device` (`Cpu`, `Metal { index }`), `Shape`, `Strides`, `Layout` (with checked math, `is_contiguous`, `required_storage_bytes`, `element_offset`, `byte_offset`, and zero-copy `transpose`), and `MemoryLedger` / `MemoryBudget` / `MemorySnapshot` / `MemoryCategory`.
  - `crates/mnemosyne-cpu` (`src/lib.rs`):
    - Implemented runtime host ISA probing (`detect_cpu_features()`) and `CpuBackendInfo` supporting both x86/x86-64 (`avx`, `avx2`, `fma`, `f16c`, `avxvnni`, `avx512f`) and ARM64 (`neon`, `fp16`, `dotprod`, `i8mm`, `bf16`), reporting `active_kernel_tier() == "scalar-reference"` in Phase 0.
  - `crates/mnemosyne-cli` (`src/main.rs`):
    - Implemented binary `mnemosyne` with `info`, `self-check`, `help`, and `version` commands.
  - `tests/` (`Cargo.toml`, `phase0_invariants.rs`, `README.md`):
    - Added cross-crate integration tests for 4D KV cache & 2D weight layouts, overflow rejection, simulated 16 GB / 12 GiB budget enforcement, and CPU feature invariants.
- **Reference Oracle, Benchmarks, & CI:**
  - `reference-python/` (`pyproject.toml`, `README.md`, `mnemosyne_ref/__init__.py`, `mnemosyne_ref/verify_env.py`).
  - `benchmarks/` (`README.md`, `schema/benchmark_record.schema.json`).
  - `.github/workflows/ci.yml` covering `ubuntu-latest`, `windows-latest`, `macos-latest` (ARM64) plus `python-ref-ci`.
- **Documentation, ADRs, & Learning Guides:**
  - `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`, `GEMINI.md`
  - `docs/landscape-review.md`, `docs/methodology.md`, `docs/release-0.1-plan.md`
  - `docs/adr/0001` through `0004`
  - `docs/learning/README.md`, `docs/learning/00-memory-roofline-and-tensor-layouts.md`

### 2. Verified Hardware & Toolchain Snapshot (Observed)
- **OS:** Windows 11 (`Microsoft Windows NT 10.0.26300.0`, `x86_64`)
- **CPU:** `Intel(R) Core(TM) i5-14600K` (14 physical cores / 20 logical processors; detected ISA flags: `avx`, `avx2`, `fma`, `f16c`, `avx-vnni`; no `avx512f`)
- **RAM:** 15.77 GB
- **GPU:** `Intel(R) UHD Graphics 770` (integrated; treated as CPU-only)
- **Rust Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)` (`x86_64-pc-windows-msvc`, LLVM 23.1.5) auto-synced via `rust-toolchain.toml` (`1.98.1` was also present prior to `rustup` sync)
- **MSVC Build Tools:** `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools`
- **Python:** `Python 3.14.8` (`C:\Python314\python.exe`), `numpy 2.5.4`, `torch 2.14.1+cpu`, `uv 0.13.12`
- **Git:** `git version 2.45.1.windows.1`

### 3. Important Decisions
- Recorded in ADRs `0001`–`0004`:
  - **ADR 0001:** Pure Rust CPU-first architecture with platform-agnostic `Device` enum and future `#[cfg(all(target_os = "macos", feature = "metal"))]` isolation for Apple Metal.
  - **ADR 0002:** Decoupled `Shape` + element `Strides` + `DType` in `Layout`, checked integer arithmetic, and explicit `MnemosyneError` propagation.
  - **ADR 0003:** `MemoryLedger` and `MemoryBudget` built into `mnemosyne-core` from Phase 0 to support strict RAM ceilings and Phase 12 adaptive policies.
  - **ADR 0004:** PyTorch (`reference-python/`) strictly as deterministic correctness oracle; anti-fabrication benchmark schema.

### 4. Tests Executed & Observed Results
All commands executed on 2026-12-11 after final code/script edits, all exiting with code `0`:
- `cargo fmt --all -- --check`: **PASS** (0 diffs)
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings, 0 errors)
- `cargo test --workspace`: **PASS** — **17 tests passed, 0 failed**:
  - `mnemosyne-core` unit tests: 11 passed (`device`, `dtype`, `layout`, `memory`)
  - `mnemosyne-cpu` unit tests: 2 passed (`cpu_backend_info_reports_scalar_active_in_phase0`, `cpu_feature_detection_invariants`)
  - `mnemosyne-integration-tests` (`phase0_invariants`): 4 passed
  - `mnemosyne-cli` unit tests: 0 tests; doc-tests: 0 tests
- `cargo run -p mnemosyne-cli -- info`: **PASS** — reported `windows / x86_64`, `Logical Cores: 20`, `Active Kernel Tier: scalar-reference`, `Target SIMD Tier: x86_64-avx2-fma-f16c`, `Detected SIMD: avx, avx2, fma, f16c, avx-vnni`.
- `cargo run -p mnemosyne-cli -- self-check`: **PASS** — `PASS: mnemosyne self-check verified DType, 4D Layout/transpose offsets, and MemoryLedger invariants (peak=3072 B, current=2560 B / limit=4096 B).`
- `python reference-python/mnemosyne_ref/verify_env.py`: **PASS** — `Python: 3.14.8 (AMD64)`, `NumPy: 2.5.4`, `PyTorch: 2.14.1+cpu (deterministic CPU mode active)`, verified 4D KV-cache strides `(8192, 1024, 64, 1) -> transpose (8192, 64, 1024, 1)` and `element_offset=11591`.

### 5. Verified Benchmark Results
- None in Phase 0 (no compute kernels implemented yet; `benchmarks/README.md` and `benchmarks/schema/benchmark_record.schema.json` established).

### 6. Known Bugs & Environment Caveats
- **Windows PATH caveat:** `$env:USERPROFILE\.cargo\bin` is not in the default non-login PowerShell `PATH`; prepend `$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"` before running `cargo`/`rustc`.
- **Python dev extras:** `pytest` and `safetensors` are not globally installed in `C:\Python314\python.exe` (not needed for Phase 0; install in `.venv` via `uv` when Phase 4/5 or pytest parity suites begin).
- **CI Status:** `.github/workflows/ci.yml` has been authored for `ubuntu-latest`, `windows-latest`, and `macos-latest`, and will run once pushed to a remote repository (not pushed yet per Phase 0 rules).

### 7. Technical Debt
- None unintended. `mnemosyne-cli` currently uses a minimal hand-written argument matcher (`info`, `self-check`, `help`, `version`); `clap` may be added when inference CLI flags grow in Phase 4/5.

### 8. Next Recommended Task
Begin **Phase 1 (`v0.1.0`, Step 1 of `docs/release-0.1-plan.md`)**:
1. Implement `CpuStorage` (aligned buffer allocation for `F32`, `I32`, `U8`, `I8`, plus `F16`/`BF16` via `half` when ready) wired to `MemoryLedger` with RAII drop-guard deallocation so leaked accounting is impossible.
2. Implement `Tensor` (`Arc<Storage>`, `Layout`, `Device`, `MemoryCategory`), zero-copy `reshape`/`slice`/`transpose`/`squeeze`/`unsqueeze`, `contiguous()` materialization, and `broadcast_shapes`.
3. Add PyTorch parity tests for strided/transposed `Tensor::contiguous()` and author `docs/learning/01-tensor-storage-and-arenas.md`.


---

## Session 1 — 2026-12-11 (Work PC: Windows 11 x86-64) — Phase 1 Complete

### 1. Phase 0 Audit & Fixes Applied
Audited actual Phase 0 source files and cross-checked edge cases against executed PyTorch (`2.14.1+cpu`):
- **`Strides::row_major` (`crates/mnemosyne-core/src/layout.rs`):** Fixed zero-dimension stride calculation to multiply by `dim.max(1)` so `[2, 0, 4]` produces strides `[4, 4, 1]` matching PyTorch instead of `[0, 4, 1]`.
- **`Shape::checked_num_elements` (`layout.rs`):** Made zero-element handling order-independent by returning `Ok(0)` whenever `self.0.contains(&0)` (fixing `[usize::MAX, 2, 0]` vs `[0, usize::MAX]`).
- **`Layout::required_storage_elements` & `is_contiguous` (`layout.rs`):** Added `required_storage_elements(&self)` with empty-tensor `offset_elements * dtype.size_bytes()` overflow checking, and replaced `saturating_mul` in `is_contiguous()` with `checked_mul`.
- **`MemoryLedger` (`memory.rs`):** Added `MemoryReservation` RAII guard (`try_reserve`, `try_grow`, non-panicking `Drop`), `MemoryBudget::unlimited()`, `MemoryLedger::new_shared()`, concurrent stress tests, and explicit tracked vs untracked scope documentation.
- **`tests/Cargo.toml`:** Verified `autotests = false` requires explicit `[[test]]` entries for every integration test binary (`phase0_invariants`, `phase1_pytorch_parity`, `phase1_memory_and_properties`).

### 2. Completed Work (Phase 1)
- **`crates/mnemosyne-core/src/error.rs`:** Added `AllocationFailed`, `DTypeMismatch`, `IncompatibleShape`, `InvalidPermutation`, `InvalidSlice`, `StorageOutOfBounds`, `UnsupportedDType`.
- **`crates/mnemosyne-core/src/layout.rs`:** Added `required_storage_elements`, `permute`, `narrow`, `slice` (positive unsigned step only), and PyTorch-compatible `view` (`compute_view_strides`).
- **`crates/mnemosyne-core/src/storage.rs`:** Implemented `CpuBuffer`, `CpuStorage` (`from_vec_f32`, `zeros`, `full_f32`, `extract_logical_f32`, `materialize_contiguous`), and `Storage` enum in 100% safe Rust (`unsafe_code = "deny"`), with fallible `Vec::try_reserve_exact`, capacity reconciliation, and RAII rollback.
- **`crates/mnemosyne-core/src/tensor.rs`:** Implemented immutable-storage `Tensor` (`from_vec`, `zeros`, `full`, `shape`, `strides`, `storage_offset`, `dtype`, `device`, `rank`, `numel`, `logical_bytes`, `is_contiguous`, `storage_ref_count`, `shares_storage_with`, `storage_id`, `StorageDiagnostics`, `get_f32`, `as_contiguous_f32_slice`, `to_vec_f32`, `transpose`, `permute`, `narrow`, `slice`, `view`, `reshape`, `contiguous`).
- **`crates/mnemosyne-cli/src/main.rs`:** Updated `info` (Phase 1 label) and `self-check` (`Tensor` views, `contiguous()`, RAII cleanup to `0 B`).
- **PyTorch Oracle & Tests:**
  - `reference-python/mnemosyne_ref/phase1_oracle.py` + `tests/fixtures/phase1_tensor_oracle.json` (19 executed PyTorch parity cases + 8 executed PyTorch error cases).
  - `tests/phase1_pytorch_parity.rs` + `tests/phase1_memory_and_properties.rs` (all 12 required memory accounting invariants + 64-case `proptest` view/ledger suite).
- **Benchmarks, ADRs, & Docs:**
  - `crates/mnemosyne-core/benches/phase1_runtime.rs` + `benchmarks/baselines/phase1_windows_x86_64.json`.
  - `docs/adr/0005-safe-storage-natural-alignment-and-deferred-arenas.md`.
  - `docs/learning/01-tensor-storage-and-arenas.md` and `docs/learning/README.md`.
  - Updated `ARCHITECTURE.md`, `ROADMAP.md`, `docs/release-0.1-plan.md`, `README.md`, `benchmarks/README.md`, and `.github/workflows/ci.yml`.

### 3. Important Decisions
- **ADR 0005:** Keep Phase 1 `CpuStorage` 100% safe (`Vec<T>`) with honest natural alignment (`DType::alignment()`, e.g., 4 bytes for `F32`) rather than claiming 32B/64B alignment or weakening `unsafe_code = "deny"`; defer custom 64-byte aligned allocators and decode buffer arenas to a dedicated safety-reviewed phase. Document explicitly that `MemoryLedger` tracks managed backing buffer capacity, not OS process RSS.

### 4. Exact Tests Executed & Observed Results
All commands ran on 2026-12-11 on Windows 11 x86-64 (`Intel(R) Core(TM) i5-14600K`, `rustc 1.100.1`), all exiting with code `0`:
- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings, 0 errors)
- `cargo test --workspace` (debug): **PASS — 39 passed, 0 failed** across all test binaries:
  - `mnemosyne-core` unit tests: 18 passed
  - `mnemosyne-cpu` unit tests: 2 passed
  - `phase0_invariants`: 4 passed
  - `phase1_memory_and_properties`: 13 passed (invariants 01–12, constructor error no-leak check, 64-case `proptest`)
  - `phase1_pytorch_parity`: 2 passed (19 PyTorch parity cases + 8 PyTorch error cases)
  - `mnemosyne-cli` unit tests: 0 tests; doc-tests: 0 tests
- `cargo test --workspace --release`: **PASS — 39 passed, 0 failed** (same breakdown)
- `python reference-python/mnemosyne_ref/verify_env.py`: **PASS** (`Python 3.14.8`, `NumPy 2.5.4`, `PyTorch 2.14.1+cpu`)
- `python reference-python/mnemosyne_ref/phase1_oracle.py --check`: **PASS** (verified 19 parity cases + 8 error cases against PyTorch `2.14.1+cpu`)
- `cargo run -p mnemosyne-cli -- info`: **PASS** (`windows / x86_64`, 20 logical cores, `scalar-reference`, `Target SIMD Tier: x86_64-avx2-fma-f16c`)
- `cargo run -p mnemosyne-cli -- self-check`: **PASS** (`peak=80 B, after_drop=0 B / limit=512 B`)

### 5. Verified Benchmark Results (`release` profile)
Executed via `cargo bench -p mnemosyne-core --bench phase1_runtime -- --write-baseline "$PWD\benchmarks\baselines\phase1_windows_x86_64.json"` on `Intel(R) Core(TM) i5-14600K` (`windows / x86_64`, `rustc 1.100.1`):
- `tensor_from_vec_1024x1024_f32` (4 MiB): min `600.0 ns`, median `900.0 ns`, p95 `1600.0 ns`, max `2200.0 ns` (30 samples, 5 warmup)
- `tensor_zeros_1024x1024_f32` (4 MiB): min `520.90 µs`, median `637.35 µs`, p95 `794.10 µs`, max `877.10 µs` (30 samples, 5 warmup)
- `tensor_clone_1024x1024_f32` (0 B): min `51.0 ns`, median `97.0 ns`, p95 `110.0 ns`, max `145.0 ns` (40 samples, 10 warmup, batched 1000x)
- `tensor_transpose_zero_copy_1024x1024_f32` (0 B): min `77.0 ns`, median `79.0 ns`, p95 `114.0 ns`, max `178.0 ns` (40 samples, 10 warmup, batched 1000x)
- `tensor_narrow_slice_zero_copy_1024x1024_f32` (0 B): min `171.0 ns`, median `203.0 ns`, p95 `339.0 ns`, max `380.0 ns` (40 samples, 10 warmup, batched 1000x)
- `tensor_contiguous_transpose_1024x1024_f32` (4 MiB): min `3085.30 µs`, median `3544.40 µs`, p95 `4223.80 µs`, max `5381.50 µs` (25 samples, 5 warmup)
- `tensor_contiguous_kv_2x8x64x64_f32` (256 KiB): min `178.50 µs`, median `178.70 µs`, p95 `184.00 µs`, max `211.00 µs` (25 samples, 5 warmup)
- `memory_ledger_reserve_drop_1t_4096B`: min `46.0 ns`, median `46.0 ns`, p95 `48.0 ns`, max `147.0 ns` (40 samples, 10 warmup, batched 1000x)
- `memory_ledger_reserve_drop_4t_per_op`: min `223.18 ns`, median `275.13 ns`, p95 `303.49 ns`, max `303.65 ns` (15 samples, 3 warmup, 5000 ops/thread)
- `memory_ledger_reserve_drop_8t_per_op`: min `251.38 ns`, median `266.08 ns`, p95 `278.21 ns`, max `279.53 ns` (15 samples, 3 warmup, 5000 ops/thread)

### 6. Remaining Limitations & Environment Caveats
- **Platform verification scope:** Only Windows 11 x86-64 has been verified locally. macOS ARM64 (Apple Mac mini M4) and Linux have **not** been executed locally, and `.github/workflows/ci.yml` has **not** run on GitHub Actions yet (no remote/push performed).
- **Toolchain & Python reproducibility:** `rust-toolchain.toml` pins `channel = "stable"` (resolved locally to `1.100.1`), not an exact patch version; `reference-python/` runs against system `Python 3.14.8` without a `uv.lock`.
- **Storage scope:** `CpuStorage` guarantees natural alignment only (no 32B/64B SIMD alignment yet) and has no buffer-pool arena reuse yet (ADR 0005). `F16`/`BF16` element read/write helpers (`half` crate) are deferred until Phase 2/5.

### 7. Technical Debt
- `benchmarks/baselines/phase1_windows_x86_64.json` records `git_commit: "uncommitted", git_dirty: true` because changes are not yet committed to local `main`.
- `broadcast_shapes` helper deferred to Phase 2A alongside binary elementwise kernels.

### 8. Next Recommended Task
Begin **Phase 2B (`docs/release-0.1-plan.md`) — CPU SIMD Kernels & Batched Matmul** (now ready after Session 2).

---

## Session 2 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 2A Complete

### 1. Summary
Completed **Phase 2A (Scalar Tensor Operators)** on the Windows 11 x86-64 development machine (`Intel(R) Core(TM) i5-14600K`, 20 logical cores, 15.77 GB RAM, `rustc 1.100.1`). Implemented safe, portable FP32 scalar reference kernels (`mnemosyne_cpu::kernels::scalar`) and ledger-tracked tensor operators (`mnemosyne_cpu::ops`) for `add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope` (`RopePairing::SplitHalf`), rank-2 `matmul`, and `matvec`, backed by right-aligned `(0, 1) -> 0` broadcasting (`broadcast_shapes`, `Layout::broadcast_strides_for`), stack-inline `LayoutOdometer` strided iteration, `DType::I32` tensor support, and `Tensor::from_f32_writer` ledger-first output allocation. Verified all 50 Rust unit/integration/property tests in both debug and release builds against PyTorch `2.14.1+cpu` (39 parity cases + 18 error cases), recorded 66-row Windows x86-64 release baselines (`benchmarks/baselines/phase2a_scalar_windows_x86_64.json`), authored **ADR 0006** and `docs/learning/02-scalar-tensor-operators.md`, and pinned Rust/Python reproducibility configs.

### 2. Completed Work
- **Reproducibility Pins:**
  - `rust-toolchain.toml`: pinned exact `channel = "1.100.1"` (`components = ["rustfmt", "clippy"]`).
  - `reference-python/requirements.lock.txt` & `reference-python/README.md`: pinned `numpy==2.5.4` and `torch==2.14.1`.
  - `.github/workflows/ci.yml`: pinned `dtolnay/rust-toolchain@master` (`1.100.1`), installed from `requirements.lock.txt`, and added `python reference-python/mnemosyne_ref/phase2_oracle.py --check`.
- **Core Tensor & Layout Extensions (`crates/mnemosyne-core/src/`):**
  - `error.rs`: added `MnemosyneError::InvalidParameter { name, reason }`.
  - `layout.rs`: added `broadcast_shapes`, `Layout::broadcast_strides_for`, and stack-backed `LayoutOdometer` (inline `[usize; 8]` for rank `<= 8`, heap fallback `> 8`).
  - `storage.rs`, `tensor.rs`, `lib.rs`: added `CpuStorage::from_vec_i32`, `CpuStorage::allocate_f32_with`, `Tensor::from_vec_i32`, `Tensor::from_f32_writer`, `Tensor::storage()`, `get_i32`, `as_contiguous_i32_slice`, `to_vec_i32`; updated strided collection to reuse `LayoutOdometer`.
- **Scalar Kernels & Operator APIs (`crates/mnemosyne-cpu/src/`):**
  - `kernels/mod.rs` & `kernels/scalar.rs`: implemented `RopePairing::SplitHalf`, `RopePositions::{Offset, Ids}`, `RopeConfig`, `silu_f32`, `add_into`, `mul_into`, `silu_into`, `rmsnorm_into`, `softmax_into`, `embedding_lookup_into`, `rope_into`, `matmul_into`, `matvec_into` (allocation-free hot loops, no transposed-weight materialization, zero reads on empty outputs).
  - `ops.rs` & `lib.rs`: implemented ledger-first public operators `add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope`, `matmul`, `matvec`.
- **CLI Diagnostics (`crates/mnemosyne-cli/src/main.rs`):**
  - Updated `info` (`Phase 2A (Scalar Tensor Operators)`) and `self-check` (exercises `add`, `rmsnorm`, `softmax`, `matvec`, `matmul`, `rope` with RAII `MemoryLedger` cleanup).
- **PyTorch Oracle & Tests:**
  - `reference-python/mnemosyne_ref/phase2_oracle.py` & `tests/fixtures/phase2a_scalar_oracle.json`: 39 PyTorch parity cases + 18 PyTorch error cases (`torch 2.14.1+cpu` deterministic mode).
  - `tests/phase2a_pytorch_parity.rs` & `tests/phase2a_memory_and_properties.rs`: parity, non-finite IEEE category parity (`NaN` / `+/-inf` separated from finite `atol`/`rtol`), budget enforcement, mid-kernel rollback (out-of-range embedding ID), no transposed materialization, and 4 `proptest!` suites.
- **Benchmarks, ADRs, Learning Guide & Docs:**
  - `crates/mnemosyne-cpu/benches/phase2a_scalar.rs` & `benchmarks/baselines/phase2a_scalar_windows_x86_64.json`: 33 workloads x 2 modes (`kernel_only` vs `alloc_inclusive` = 66 measured rows) using per-case `MemoryLedger`s for observed `peak_tracked_bytes`.
  - `docs/adr/0006-phase2a-scalar-reference-numerical-policies.md`
  - `docs/learning/02-scalar-tensor-operators.md` (15 required topics, worked examples, code walkthroughs, benchmark roofline analysis, review questions, exercises).
  - Updated `ARCHITECTURE.md`, `ROADMAP.md`, `README.md`, `docs/learning/README.md`, `docs/methodology.md`, `docs/release-0.1-plan.md`, and `benchmarks/README.md` (explicitly clarifying Phase 1 `tensor_from_vec` excludes source `Vec` allocation/fill and `MemoryLedger` tracks managed backing buffers rather than process RSS).

### 3. Important Decisions (ADR 0006)
- **Four-layer separation** (`mnemosyne-core` metadata/storage -> `validate_*` -> `Tensor::from_f32_writer` ledger-first output allocation -> `kernels::scalar::*_into` slice writers), keeping `unsafe_code = "deny"` workspace-wide.
- **`(0, 1) -> 0` stride-0 broadcasting & contiguous row-major outputs:** Never materialize broadcast/transposed inputs; outputs always emit `Strides::row_major` (even where PyTorch `TensorIterator` preserves transposed strides on scalar broadcasts).
- **Exact numerical policies:** Two-branch `silu_f32`; 3-pass max-subtracted `softmax` matching PyTorch `NaN`/`+/-inf`/all-`-inf` fiber outputs; `rmsnorm` with finite `eps > 0` and optional scale; `RoPE` `SplitHalf` with `f64` `inv_freq` + `angle` trigonometry cast to `f32` `cos`/`sin`; rank-2 `matmul` in deterministic `i, j, p` `f32` order (batched rank >= 3 `matmul` deferred to Phase 2B).

### 4. Exact Tests Executed & Observed Results
All checks ran on 2026-12-11 on Windows 11 x86-64 (`Intel(R) Core(TM) i5-14600K`, `rustc 1.100.1`), all exiting with code `0`:
- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS** (0 warnings, 0 errors)
- `cargo test --workspace` (debug) & `cargo test --workspace --release`: **PASS — 50 passed, 0 failed** across all binaries:
  - `mnemosyne-core` unit tests: 20 passed
  - `mnemosyne-cpu` unit tests: 2 passed
  - `phase0_invariants`: 4 passed
  - `phase1_memory_and_properties`: 13 passed
  - `phase1_pytorch_parity`: 2 passed
  - `phase2a_memory_and_properties`: 7 passed
  - `phase2a_pytorch_parity`: 2 passed
    - Observed Phase 2A finite PyTorch parity max errors (`phase2a_pytorch_parity --nocapture`):
      - `add`, `mul`, `embedding_lookup`, `rope`: `max_abs=0e0`, `max_rel=0e0`
      - `silu`: `max_abs=2.9802322e-8`, `max_rel=1.3365371e-7`
      - `softmax`: `max_abs=5.9604645e-8`, `max_rel=1.4320909e-7`
      - `rmsnorm`: `max_abs=2.3841858e-7`, `max_rel=1.08215374e-7`
      - `matmul`: `max_abs=1.9073486e-6`, `max_rel=4.1746e-6`
      - `matvec`: `max_abs=1.9073486e-6`, `max_rel=3.4633222e-6`
- `python reference-python/mnemosyne_ref/verify_env.py`: **PASS** (`Python 3.14.8 (AMD64)`, `NumPy 2.5.4`, `PyTorch 2.14.1+cpu`)
- `python reference-python/mnemosyne_ref/phase1_oracle.py --check`: **PASS** (19 parity cases + 8 error cases)
- `python reference-python/mnemosyne_ref/phase2_oracle.py --check`: **PASS** (39 parity cases + 18 error cases)
- `cargo run -p mnemosyne-cli -- info`: **PASS** (`windows / x86_64`, 20 cores, `Active Kernel Tier: scalar-reference`, `Target SIMD Tier: x86_64-avx2-fma-f16c`, `Detected SIMD: avx, avx2, fma, f16c, avx-vnni`)
- `cargo run -p mnemosyne-cli -- self-check`: **PASS** (`peak=256 B, after_drop=0 B / limit=4096 B`)

### 5. Verified Benchmark Results (`release` profile — `phase2a_scalar`)
Executed via `cargo bench -p mnemosyne-cpu --bench phase2a_scalar -- --write-baseline "$PWD\benchmarks\baselines\phase2a_scalar_windows_x86_64.json"` on `Intel(R) Core(TM) i5-14600K` (`windows / x86_64`, `rustc 1.100.1`, 66 measured rows; representative summary below, full JSON in baseline file):
- **Elementwise (`kernel_only` vs `alloc_inclusive`):**
  - `add_256`: `0.13 us` (`23.45 GB/s`) vs `0.48 us` (`6.36 GB/s`, 1024 B)
  - `add_4096`: `0.40 us` (`121.66 GB/s`) vs `0.83 us` (`59.29 GB/s`, 16384 B)
  - `add_65536`: `4.70 us` (`167.33 GB/s`) vs `73.10 us` (`10.76 GB/s`, 262144 B)
  - `add_1048576`: `166.70 us` (`75.48 GB/s`) vs `1077.50 us` (`11.68 GB/s`, 4194304 B)
  - `mul_65536`: `4.70 us` (`167.33 GB/s`) vs `72.70 us` (`10.82 GB/s`); `mul_1048576`: `209.20 us` (`60.15 GB/s`) vs `1092.40 us` (`11.52 GB/s`)
  - `silu_256`: `0.57 us` (`3.59 GB/s`) vs `0.73 us` (`2.79 GB/s`); `silu_1048576`: `2305.50 us` (`3.64 GB/s`) vs `3215.70 us` (`2.61 GB/s`)
- **Softmax & RMSNorm (`kernel_only` vs `alloc_inclusive`):**
  - `softmax_1x128`: `0.46 us` (`2.21 GB/s`) vs `0.74 us`; `softmax_32x128`: `13.55 us` vs `13.93 us`
  - `softmax_32x2048`: `205.10 us` (`2.56 GB/s`) vs `256.55 us` (`2.04 GB/s`); `softmax_8x4096`: `103.10 us` vs `136.95 us`
  - `rmsnorm_32x256`: `3.77 us` (`17.65 GB/s`) vs `4.57 us`; `rmsnorm_32x1024`: `14.30 us` vs `22.00 us`
  - `rmsnorm_32x2048`: `29.50 us` vs `40.10 us`; `rmsnorm_32x4096`: `56.80 us` (`18.75 GB/s`) vs `91.10 us` (`11.69 GB/s`)
- **RoPE (`[1, 8, seq, hd]`, `kernel_only` vs `alloc_inclusive`):**
  - `rope_s1_d64`: `0.94 us` vs `1.25 us`; `rope_s64_d64`: `64.10 us` vs `72.90 us`
  - `rope_s1_d128`: `1.88 us` vs `2.20 us`; `rope_s64_d128`: `127.00 us` (`4.13 GB/s`) vs `133.50 us` (`3.93 GB/s`)
- **Matmul & Matvec (`kernel_only` vs `alloc_inclusive`):**
  - `matmul_64x64x64`: `114.50 us` (`4.58 GFLOP/s`) vs `106.80 us` (`4.91 GFLOP/s`)
  - `matmul_128x128x128`: `982.30 us` (`4.27 GFLOP/s`) vs `986.80 us` (`4.25 GFLOP/s`)
  - `matmul_256x256x256`: `7697.30 us` (`4.36 GFLOP/s`) vs `7766.90 us` (`4.32 GFLOP/s`)
  - `matmul_rect_16x256x512`: `975.00 us` (`4.30 GFLOP/s`) vs `980.90 us`; `matmul_rect_32x512x256`: `1918.20 us` (`4.37 GFLOP/s`) vs `1894.80 us`
  - `matmul_transposed_w_32x512x256`: `1575.60 us` (`5.32 GFLOP/s`) vs `1573.60 us` (`5.33 GFLOP/s`) *(contiguous RHS weight row traversal beats non-transposed `[K, N]` stride-`N` access in naive `i, j, p` order)*
  - `matvec_1024x1024`: `394.60 us` (`5.31 GFLOP/s`, `10.65 GB/s`) vs `396.20 us` (`5.29 GFLOP/s`, `10.61 GB/s`)
  - `matvec_2048x2048`: `1620.10 us` (`5.18 GFLOP/s`, `10.37 GB/s`) vs `1710.60 us` (`4.90 GFLOP/s`, `9.82 GB/s`)
  - `matvec_4096x4096`: `6951.00 us` (`4.83 GFLOP/s`, `9.66 GB/s`) vs `7574.20 us` (`4.43 GFLOP/s`, `8.86 GB/s`)

### 6. Known Bugs & Remaining Limitations
- **Platform verification scope:** Verified locally on **Windows 11 x86-64 only**. macOS ARM64 (Apple Mac mini M4) and Linux have **not** been tested locally, and `.github/workflows/ci.yml` has **not** executed on GitHub Actions.
- **Compiler auto-vectorization vs explicit SIMD:** Contiguous FP32 scalar loops (`add_65536` at `167 GB/s` L2, `rmsnorm` at `~18.7 GB/s`) benefit from LLVM release auto-vectorization, whereas `matmul` (`~4.3-5.3 GFLOP/s`) and `matvec` (`~4.8-5.3 GFLOP/s`) are single-threaded scalar chains; explicit runtime-dispatched AVX2+FMA / NEON + `rayon` parallelism belongs to Phase 2B.
- **Deferred operator/allocator scope:** Batched `matmul` (`rank >= 3`), additional unary/binary helpers (`sub`/`div`/`scale`/`gelu`), interleaved RoPE pairing, `F16`/`BF16` kernels, custom 64B aligned storage, and pre-allocated workspace/buffer-pool reuse remain intentionally deferred (Phase 2B/3/7/13). Note that `alloc_inclusive` measurements for 256 KB–4 MB outputs reflect Windows OS page-commit overhead (`~68 us` at `add_65536`, `~911 us` at `add_1048576`).
- **Memory accounting scope:** `MemoryLedger` tracks managed backing `Vec` capacity (`4 * cap` bytes for `F32` / `I32`), not OS process RSS, heap allocator metadata, stack frames, or `Arc` control blocks.

### 7. Technical Debt
- Baseline JSON files record `git_commit: "uncommitted", git_dirty: true` until changes are committed to local `main`.
- Add `benchmarks/baselines/phase2a_scalar_macos_arm64.json` when resuming on Apple Mac mini M4.

### 8. Next Recommended Task
Begin **Phase 2B** (completed in Session 3 below).

---

## Session 3 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 2B Complete

### 1. Current Phase & Status
- **Phase Completed:** **Phase 2B (Batched Matmul, Masking, Attention, & Operator Composition)**
- **Verification Scope:** Verified locally on Windows 11 x86-64 (`Intel(R) Core(TM) i5-14600K`, `rustc 1.100.1`, `Python 3.14.8`, `torch 2.14.1+cpu`). macOS ARM64 / Linux remain unverified locally.

### 2. Completed Work
- **Core (`crates/mnemosyne-core`):** Added zero-copy `unsqueeze`/`squeeze` (`layout.rs`, `tensor.rs`) and ledger-tracked `Tensor::cat` (`validate_cat_dims`, contiguous slice copy + non-contiguous `LayoutOdometer` path).
- **CPU Operators & Kernels (`crates/mnemosyne-cpu`):** Added `sub`, `div`, `scale`, rank >= 2 right-aligned broadcast batched `matmul`, bias-optional `linear`, `causal_mask`, contiguous head-grouping `repeat_kv`, and $O(K)$-scratch GQA `scaled_dot_product_attention` (direct `kv_head = q_head / n_rep` indexing, zero expanded KV copy, `MemoryCategory::Scratch` score buffer).
- **PyTorch Oracle & Tests:** Added `reference-python/mnemosyne_ref/phase2b_oracle.py`, `tests/fixtures/phase2b_attention_oracle.json` (20 parity + 7 error cases), `tests/phase2b_pytorch_parity.rs`, and `tests/phase2b_memory_and_properties.rs`.
- **Benchmarks, ADR, Learning Guide, & Backlog:** Created `crates/mnemosyne-cpu/benches/phase2b_attention.rs`, `benchmarks/baselines/phase2b_attention_windows_x86_64.json`, `docs/adr/0007-phase2b-batched-matmul-gqa-and-sdpa.md`, `docs/learning/02b-batched-matmul-masking-and-attention.md`, and `TASKS.md` (`T-211..T-215` Done).

### 3. Tests & Benchmarks Executed (All Exit Code 0)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace` (debug & release): **PASS — 58 passed, 0 failed** (`mnemosyne-core` 21, `mnemosyne-cpu` 2, `phase0_invariants` 4, `phase1_memory_and_properties` 13, `phase1_pytorch_parity` 2, `phase2a_memory_and_properties` 7, `phase2a_pytorch_parity` 2, `phase2b_memory_and_properties` 5, `phase2b_pytorch_parity` 2).
  - Phase 2B max parity errors: `cat`/`causal_mask`/`div`/`linear`/`matmul`/`repeat_kv`/`scale`/`sub` `max_abs=0e0`; `sdpa` `max_abs=3.8146973e-6`, `max_rel=3.5824094e-5`.
- `verify_env.py`, `phase1_oracle.py --check`, `phase2_oracle.py --check`, `phase2b_oracle.py --check`: **PASS**
- `cargo bench -p mnemosyne-cpu --bench phase2b_attention` (release):
  - `bmm_8x64x64x64`: `893.30 us` kernel (`4.70 GFLOP/s`) / `939.70 us` e2e (`Peak 393,216 B`)
  - `bmm_4x64x128x256_T`: `3672.70 us` kernel (`4.57 GFLOP/s`)
  - `sdpa_mha_prefill_h8_s64_d64`: `1278.20 us` alloc_inclusive (`6.56 GFLOP/s`, `Peak 524,544 B`)
  - `sdpa_gqa3_prefill_h9_s64_d64`: `1491.90 us` alloc_inclusive (`6.33 GFLOP/s`, `Peak 393,472 B`)
  - `sdpa_gqa7_decode_h14_k512_d64`: `487.80 us` alloc_inclusive (`3.76 GFLOP/s`, `Peak 533,504 B`)

### 4. Known Bugs, Technical Debt, & Next Executable Task
- Scalar SDPA & batched matmul still execute naive scalar loops (~3.8–6.6 GFLOP/s).
- **Next Task:** Completed in Session 4 (Phase 3A) below.

---

## Session 4 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 3A Complete

### 1. Current Phase & Status
- **Phase Completed:** **Phase 3A (Profiling, Cache-Blocked Matmul, Locality, & Safe Workspaces)**
- **Verification Scope:** Verified locally on Windows 11 x86-64 (`i5-14600K`, `rustc 1.100.1`). macOS ARM64 / Linux unverified locally.

### 2. Completed Work
- **Safe Cache-Blocked Kernels (`crates/mnemosyne-cpu/src/kernels/blocked.rs`):** Implemented 100% safe cache-blocked `(MC=64, KC=128, NC=64)` `i, p, j` `matmul_blocked_into`, 4x4 register-blocked 4-way K-unrolled transposed `matmul_2d_transposed_rhs_into`, 4-row simultaneous unrolled `matvec_blocked_into`, `linear_blocked_into`, and contiguous fast paths `rmsnorm_fast_into` / `softmax_fast_into` with transparent `scalar` fallback.
- **Managed Scratch Workspace (`crates/mnemosyne-cpu/src/workspace.rs`):** Added `ScratchWorkspace` backed by `MemoryReservation` (`MemoryCategory::Scratch`) with checked atomic capacity growth and zero reallocation on reuse.
- **Tests, Benchmarks, ADR, & Learning:** Added `tests/phase3a_blocked_equivalence.rs`, `crates/mnemosyne-cpu/benches/phase3a_blocked.rs`, `benchmarks/baselines/phase3a_blocked_windows_x86_64.json`, `docs/adr/0008-phase3a-cache-blocking-and-scratch-workspace.md`, `docs/learning/03a-profiling-cache-blocking-and-locality.md`, and updated `TASKS.md` (`T-301..T-303` Done).

### 3. Tests & Benchmarks Executed (All Exit Code 0)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace` (debug & release): **PASS — 61 passed, 0 failed** (adds 3 tests in `phase3a_blocked_equivalence`).
- `cargo bench -p mnemosyne-cpu --bench phase3a_blocked` (`i5-14600K` release):
  - `matmul_128x128x128`: `1072.35 us (3.91 GF/s)` -> `168.25 us (24.93 GF/s)` (**6.37x**)
  - `matmul_256x256x256`: `11614.10 us (2.89 GF/s)` -> `1507.65 us (22.26 GF/s)` (**7.70x**)
  - `matmul_512x512x512`: `75188.15 us (3.57 GF/s)` -> `20009.40 us (13.42 GF/s)` (**3.76x**)
  - `matmul_32x512x256_T`: `3167.20 us (2.65 GF/s)` -> `322.55 us (26.01 GF/s)` (**9.82x**)
  - `matmul_128x576x1536_T`: `75311.25 us (3.01 GF/s)` -> `12163.80 us (18.62 GF/s)` (**6.19x**)
  - `matvec_4096x4096`: `12674.80 us (2.65 GF/s)` -> `3414.50 us (9.83 GF/s)` (**3.71x**)
  - `scratch_65536_f32`: `7.26 us` (`fresh_vec_alloc`) -> `0.01 us` (`workspace_reuse`)

### 4. Known Bugs, Technical Debt, & Next Executable Task
- Safe single-core loops leave multi-core & explicit 8-wide AVX2+FMA / 4-wide NEON throughput untapped.
- **Next Task:** Completed in Session 5 (Phase 3B) below.

---

## Session 5 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 3B Complete

### 1. Current Phase & Status
- **Phase Completed:** **Phase 3B (AVX2+FMA, ARM64 NEON, Runtime Dispatch, & `rayon` Parallelism)**
- **Verification Scope:** Verified locally on Windows 11 x86-64 (`i5-14600K`, `rustc 1.100.1`, active `x86_64-avx2-fma` tier). `aarch64` NEON (`simd_arm.rs`) compiles behind `target_arch = "aarch64"` with runtime verification explicitly pending Home Apple Mac mini M4.

### 2. Completed Work
- **Isolated SIMD Leaf Modules (`crates/mnemosyne-cpu/src/kernels/`):** Added `simd_x86.rs` (`#![allow(unsafe_code)]`, `#[target_feature(enable = "avx2,fma")]` with unaligned loads/stores & `// SAFETY:` proofs for `dot`, `axpy`, `add`, `mul`, `rmsnorm`, `matvec`, contiguous & transposed `matmul` + `rayon` row parallelism) and `simd_arm.rs` (`aarch64` NEON equivalents). Workspace `[workspace.lints.rust] unsafe_code = "deny"` remains intact globally.
- **Runtime Dispatch & Config (`crates/mnemosyne-cpu/src/dispatch.rs`, `ops.rs`, `lib.rs`):** Added `KernelTier`, `ExecutionConfig`, cached `CpuFeatures`, `with_execution_pool`, `dot_f32` / `axpy_f32` helpers, and routed `ops` through active dispatch while keeping `kernels::scalar` untouched as Tier-2 reference. Updated `mnemosyne-cli info` to display the live dispatched tier.
- **Tests, Benchmarks, ADR, & Learning:** Added `tests/phase3b_simd_equivalence.rs` (edge lengths `0..1024`, multi-thread vs scalar), updated `tests/phase0_invariants.rs` for active tier reporting, added `crates/mnemosyne-cpu/benches/phase3b_simd.rs` -> `benchmarks/baselines/phase3b_simd_windows_x86_64.json`, wrote `ADR 0009` & `docs/learning/03b-simd-avx2-neon-and-dispatch.md`, and updated `TASKS.md` (`T-311..T-314`).

### 3. Tests & Benchmarks Executed (All Exit Code 0)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace` (debug & release): **PASS — 63 passed, 0 failed** (all Phase 0–3A PyTorch parity & property tests pass under active `x86_64-avx2-fma` dispatch + 2 `phase3b_simd_equivalence` suites).
- `cargo run -p mnemosyne-cli -- info`: `Active Kernel Tier: x86_64-avx2-fma`, `Target SIMD Tier: x86_64-avx2-fma-f16c`, `Detected SIMD: avx, avx2, fma, f16c, avx-vnni`.
- `cargo bench -p mnemosyne-cpu --bench phase3b_simd` (`i5-14600K` release):
  - `matmul_256x256x256`: `7993 us (4.20 GF/s)` scalar -> `1064 us (31.55 GF/s)` 1T -> `334.90 us (100.19 GF/s)` 6T
  - `matmul_512x512x512`: `71984 us (3.73 GF/s)` scalar -> `7229 us (37.13 GF/s)` 1T -> `1353.45 us (198.33 GF/s)` 20T (**53.2x**)
  - `matmul_128x576x1536_T`: `46857 us (4.83 GF/s)` scalar -> `4786 us (47.32 GF/s)` 1T -> `782.15 us (289.58 GF/s)` 20T (**59.9x**)
  - `matvec_1536x576`: `666.20 us (2.66 GF/s)` scalar -> `52.75 us (33.54 GF/s)` 1T -> `21.75 us (81.36 GF/s)` 20T (**30.6x**)
  - `matvec_4096x4096`: `7305 us (4.59 GF/s)` scalar -> `1750 us (19.18 GF/s)` 1T -> `1488.40 us (22.54 GF/s)` 20T *(~45.1 GB/s DRAM bandwidth wall)*

### 4. Known Bugs, Pending Verification, & Next Executable Task
- **Pending Hardware Verification:** `simd_arm.rs` runtime execution and benchmarks on Home Apple Mac mini M4 (`aarch64`).
- **Next Task:** Completed in Session 6 (Phase 4) below.

---

## Session 6 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 4 Complete

### 1. Current Phase & Status
- **Phase Completed:** **Phase 4 (Explicit Transformer Architecture & Managed KV Cache)**
- **Verification Scope:** Verified locally on Windows 11 x86-64 (`i5-14600K`, `rustc 1.100.1`, active `x86_64-avx2-fma` tier).

### 2. Completed Work
- **`crates/mnemosyne-nn`:** Implemented `ModelArchitecture { Llama, Qwen2 }`, `TransformerConfig`, `LayerKvCache` & `KvCache` (`[n_kv_heads, max_seq_len, head_dim]` contiguous layout backed by `MemoryCategory::KvCache`, unit-stride SIMD `sdpa_with_scratch`), explicit `Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`, `DecoderLayer`, `TransformerModel` (tied embeddings sharing `Arc<Storage>` with 0 duplication), `ForwardTrace`, `forward_prefill_all_logits`, and `forward_next_token_logits`.
- **CLI (`crates/mnemosyne-cli`):** Added `mnemosyne verify-tiny` synthetic Llama 2-layer prefill + KV decode verification command.
- **Oracle, Tests, ADR, & Learning:** Created `reference-python/mnemosyne_ref/phase4_transformer_oracle.py`, `tests/fixtures/phase4_tiny_transformer_oracle.json`, `tests/phase4_transformer_parity.rs`, `docs/adr/0010-phase4-explicit-transformer-and-kv-cache.md`, `docs/learning/04-transformer-architecture-and-kv-cache.md`, and updated `TASKS.md` (`T-401..T-404`), `ROADMAP.md`, `ARCHITECTURE.md`, and `.github/workflows/ci.yml`.

### 3. Tests Executed (All Exit Code 0)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace` (release & debug): **PASS — 65 passed, 0 failed** (`phase4_transformer_parity` adds 2 tests verifying both `llama_tiny` and `qwen2_tiny`).
  - Observed PyTorch trace & logit parity (`llama_tiny` and `qwen2_tiny`): `embed_out` `max_abs=0e0`, layer/norm/prefill/decode `max_abs <= 1.48e-6` (`KL < 1e-6`, `100%` greedy token ID agreement), KV-cache vs full-recompute `max_abs=0e0` bit-identical.
- `mnemosyne info`, `mnemosyne self-check`, `mnemosyne verify-tiny` (`max_diff=0e0`, `peak=92564 B`, `after_drop=0 B`), `phase4_transformer_oracle.py --check`: **PASS**

### 4. Known Bugs, Pending Verification, & Next Executable Task
- **Pending Hardware Verification:** Home Mac mini M4 (`aarch64` NEON + macOS run).
- **Next Task (`T-501`..`T-506`, Phase 5):** Build `mnemosyne-models` (streaming Safetensors reader, HF `config.json` loader, pure-Rust `tokenizers` BPE, autoregressive generator), extend CLI with `inspect-model` & `run`, verify `HuggingFaceTB/SmolLM2-135M-Instruct` layer activations/logits/16-token greedy generation against pinned HF `transformers`, and measure load/memory/prefill/decode throughput.

---

## Session 7 — 2026-12-11 (Work Machine: Windows 11 x86-64) — Phase 5 Complete (Milestone Reached)

### 1. Current Phase & Status
- **Phase Completed:** **Phase 5 (`mnemosyne-models`, HF Checkpoint Loading, BPE Tokenization, & Autoregressive CLI Inference)** — Autonomous Phase 2A -> Phase 5 milestone completed cleanly on Windows x86-64!
- **Verification Scope:** Verified locally on Windows 11 x86-64 (`Intel Core i5-14600K`, 20 cores, `15.77 GB RAM`, `rustc 1.100.1`, `Python 3.14.8`, `torch 2.14.1+cpu`, `transformers 5.27.0`, active `x86_64-avx2-fma` tier). `aarch64` NEON (`simd_arm.rs`) and macOS execution remain unverified until the Home Mac mini M4 session.

### 2. Completed Work
- **`crates/mnemosyne-models`:**
  - `src/safetensors.rs`: Zero-`unsafe` `SafetensorsArchive` (single-file & `model.safetensors.index.json` multi-shard discovery, header bounds checks, chunked streaming `File::seek` + `Tensor::from_f32_writer` conversion for `F32`, `BF16`, and `F16` via `half`, enforcing upfront `MemoryLedger` reservations).
  - `src/hf_loader.rs`: `parse_hf_config` + `load_hf_llama_or_qwen2` (`Llama`/`Qwen2` weight mapping with `Arc`-shared tied embeddings and `ModelLoadStats`).
  - `src/tokenizer.rs`: Pure-Rust Hugging Face `tokenizers = "0.23.2"` (`fancy-regex`) wrapper (`TextTokenizer::from_model_dir`, `encode`, `decode`).
  - `src/generate.rs`: `GenerationConfig`, `GenerationMetrics`, `select_next_token` (explicit NaN rejection, greedy `argmax`, SplitMix64 seeded top-k/top-p sampling), and `generate_tokens` (incremental UTF-8 streaming + TTFT/prefill/decode telemetry).
- **`crates/mnemosyne-cli`:** Added `mnemosyne inspect-model` and `mnemosyne run` (supporting `--prompt`, `--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`, `--max-context`, `--budget-mb`, `--threads`, `--tier auto|scalar|blocked|simd`, `--no-special-tokens`, `--verify-json`, and `--json`), plus updated `info` banner to Phase 5.
- **Verification, Tests, Benchmarks, ADR, & Learning:**
  - Added `reference-python/mnemosyne_ref/phase5_hf_verify.py` (pinned `transformers==5.27.0`, `safetensors==0.8.0`, `tokenizers==0.23.3`, `huggingface_hub==2.7.0` in `reference-python/requirements.lock.txt`).
  - Added offline integration suite `tests/phase5_model_loading.rs` (3 tests: multi-shard `F32`/`BF16`/`F16` streaming, synthetic HF Llama load/budget/greedy/seeded generation, BPE merge roundtrip).
  - Added reproducible end-to-end runner `benchmarks/run_phase5_smollm2_bench.py` and baseline `benchmarks/baselines/phase5_smollm2_135m_windows_x86_64.json`.
  - Created `docs/adr/0011-phase5-safetensors-streaming-loader-and-generation.md`, `docs/learning/05-model-loading-tokenization-and-generation.md`, and updated `TASKS.md`, `ROADMAP.md`, `ARCHITECTURE.md`, `README.md`, `docs/learning/README.md`, `benchmarks/README.md`.

### 3. Tests & Real-Model Parity Executed (All Exit Code 0)
- `cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**
- `cargo test --workspace` (debug & release): **PASS — 68 passed, 0 failed** across all crates and `phase0`..`phase5` integration suites.
- Python Reference Oracles (`verify_env.py`, `phase1_oracle.py`, `phase2_oracle.py`, `phase2b_oracle.py`, `phase4_transformer_oracle.py`): **ALL PASS**.
- CLI Diagnostics (`mnemosyne info`, `self-check`, `verify-tiny`, `inspect-model --model-dir models/SmolLM2-135M-Instruct`): **ALL PASS**.
- **Hugging Face `HuggingFaceTB/SmolLM2-135M-Instruct` Verification (`mnemosyne run --verify-json` vs `transformers 5.27.0` CPU FP32):**
  - Tokenizer IDs (`"The capital of France is"`): **100% match** (`[504, 3575, 282, 4649, 314]`).
  - `embed_out` (`len=2880`): `max_abs=0.0000e0`, `rel_l2=0.0000e0`, `cos=1.00000000`.
  - `layer_0_out` (`max|x|=30.57`): `max_abs=1.9073e-5`, `rel_l2=7.0590e-7`, `cos=1.00000000`.
  - `layer_14_out` (`max|x|=24098.02` massive activation): `max_abs=3.1250e-2`, `rel_l2=1.2933e-6`, `cos=1.00000000`.
  - `layer_29_out` (`max|x|=2982.82`): `max_abs=2.7832e-2`, `rel_l2=5.6568e-6`, `cos=1.00000000`.
  - `final_norm_out` (`max|x|=28.49`): `max_abs=1.0681e-4`, `rel_l2=2.2154e-6`, `cos=1.00000000`.
  - `prefill_last_logits` (`len=49152`): `max_abs=3.2425e-5`, `rel_l2=1.6437e-6`, `cos=1.00000000`.
  - Greedy generation (16 tokens): **100% exact match** (`" Paris. Paris is the largest city in France and the capital of the French department"`).

### 4. Verified End-to-End Benchmark Results (`SmolLM2-135M-Instruct`, Release, i5-14600K)
- `scalar_1t_short` (11 prompt, 8 gen): `load=305.5 ms`, prefill `10.88 tok/s`, decode `9.63 tok/s` (`103.83 ms/tok`), `os_rss=551.7 MiB`.
- `blocked_1t_short` (11 prompt, 32 gen): `load=301.0 ms`, prefill `52.23 tok/s`, decode `17.03 tok/s` (`58.72 ms/tok`), `os_rss=552.1 MiB`.
- `simd_1t_short` (`AVX2+FMA`, 1T): `load=327.4 ms`, prefill `74.70 tok/s`, decode `25.10 tok/s` (`39.85 ms/tok`), `os_rss=551.7 MiB`.
- `simd_6t_short` (`AVX2+FMA`, 6T): `load=226.6 ms`, prefill `119.90 tok/s`, decode `37.44 tok/s` (`26.71 ms/tok`), `os_rss=552.4 MiB`.
- `simd_auto_short` (`AVX2+FMA`, 20T): `load=241.3 ms`, prefill `113.45 tok/s`, decode **`42.42 tok/s`** (`23.57 ms/tok`), `ledger_peak=535.9 MiB` vs `os_rss=552.4 MiB` (`97.0%` coverage).
- `simd_auto_64tok` (60 prompt, 32 gen): `load=238.4 ms`, `TTFT=167.5 ms`, prefill **`358.27 tok/s`**, decode `39.95 tok/s` (`25.03 ms/tok`), `ledger_peak=537.1 MiB` vs `os_rss=554.5 MiB`.

### 5. Known Limitations, Technical Debt, & Next Recommended Task
- **Weights stored as `F32` in RAM (`513.1 MiB` vs `256.6 MiB` BF16 on disk):** Quantized weight formats (`GGUF`, `Q8_0`/`Q4_0`) are deferred to Phase 7 so FP32 SIMD/Metal parity completes cleanly first.
- **No chat-template renderer (`tokenizer_config.json` Jinja templates):** `mnemosyne run` currently consumes raw text prompts directly.
- **Pending Platform Verification (Home Mac mini M4):** `aarch64` NEON (`simd_arm.rs`) runtime execution, benchmarks, and Linux/macOS CI workflows were not run on Windows.
- **Next Recommended Task:**
  1. On Home Mac mini M4 (`aarch64`), run `cargo test --workspace --release`, `cargo bench -p mnemosyne-cpu --bench phase3b_simd`, and `mnemosyne run` on `SmolLM2-135M-Instruct` to verify ARM64 NEON (`T-312`) and end-to-end macOS parity.
  2. Begin **Phase 6 (`mnemosyne-metal`)**: Apple Metal GPU backend and MSL compute kernels (`#[cfg(all(target_os = "macos", feature = "metal"))]`).

