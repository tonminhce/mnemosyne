# ADR 0001: Rust-First, CPU-First, Dual-Platform Architecture

- **Status:** Accepted
- **Date:** 2026-12-11
- **Deciders:** Project Mnemosyne

## Context

Project Mnemosyne is developed across two disconnected 16 GB machines:
- **Home:** Apple Mac mini M4 (ARM64, 16 GB unified memory, Apple Metal GPU).
- **Work:** Windows 11 x86-64 (Intel Core i5-14600K, 15.77 GB RAM, CPU-only).

We must avoid external C++ inference engines (`llama.cpp` bindings) and Python production runtimes while keeping the codebase compilable, testable, and pleasant to iterate on across both machines.

## Decision

1. **Pure Rust Core + CPU-First Execution:** Every runtime subsystem (`mnemosyne-core`, `mnemosyne-cpu`, and future `mnemosyne-nn`) is implemented in Rust with portable scalar reference kernels before any SIMD (`AVX2`/`NEON`) or GPU (`Metal`) kernels.
2. **Platform-Agnostic Device Enum, OS-Gated GPU Crate:** `mnemosyne_core::Device` includes `Cpu` and `Metal { index }` unconditionally so higher-level configs, tests, and memory planners compile identically on Windows, Linux, and macOS. The future `mnemosyne-metal` crate will be gated behind `#[cfg(all(target_os = "macos", feature = "metal"))]`.
3. **Workspace `unsafe_code = "deny"`:** Unsafe code is forbidden across the workspace by default and may only be introduced in audited leaf modules (e.g., SIMD intrinsics in Phase 2 or Metal FFI in Phase 6) accompanied by scalar-equivalence tests.

## Consequences

- **Positive:** Identical developer workflow and CI coverage on Windows x86-64, Linux x86-64, and macOS ARM64; zero Apple SDK dependency on the work PC; every GPU/SIMD optimization always has a verified CPU scalar fallback.
- **Negative / Trade-off:** Achieving competitive Metal throughput requires writing custom MSL kernels in Phase 6 rather than relying on `llama.cpp` or `mlx` bindings, which is intentional for our learning and research mission.
