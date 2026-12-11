# AGENTS.md — Operational Guide for Coding Agents

This file enables any coding agent on either the **Work PC (Windows x86-64)** or
**Home Mac (macOS ARM64 / Apple Silicon)** to resume Project Mnemosyne seamlessly
without conversation history.

## 1. Session Startup Protocol (Mandatory)

Before proposing or writing code in a new session:
1. Read `DEVLOG.md` (latest session entries) to learn current state, known caveats, and the next recommended task.
2. Read `ROADMAP.md` and `ARCHITECTURE.md` to confirm phase boundaries and crate ownership.
3. Check `docs/adr/` for architectural decisions that constrain your changes.
4. Check `docs/methodology.md` for numerical tolerance and benchmarking requirements.
5. Inspect the local host hardware/toolchain if switching machines.

## 2. Environment & Build Commands

### Windows 11 (Work Machine — PowerShell 5.1)
- Rust is installed in `$env:USERPROFILE\.cargo\bin`, which may not be in the default non-login shell `PATH`. Always prepend it:
  ```powershell
  $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
  ```
- Do NOT use `&&` or `||` in PowerShell 5.1; use `;` and check `$LASTEXITCODE`.
- Standard verification commands:
  ```powershell
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  cargo run -p mnemosyne-cli -- info
  cargo run -p mnemosyne-cli -- self-check
  python reference-python/mnemosyne_ref/verify_env.py
  ```

### macOS (Home Mac mini M4 — zsh)
```zsh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
python3 reference-python/mnemosyne_ref/verify_env.py
```

## 3. Non-Negotiable Engineering Rules

1. **No shortcut engines:** Never link `llama.cpp`, `libtorch`, or wrap an existing inference runtime as Mnemosyne's core engine.
2. **Scalar before SIMD/GPU:** Every mathematical kernel must have a clean scalar Rust reference verified against `reference-python/` (PyTorch) BEFORE adding AVX2/NEON/Metal implementations.
3. **No silent errors:** Propagate explicit `MnemosyneError` results for shape/stride mismatches, integer overflow, unsupported devices, and budget violations. Never silently cast or ignore NaNs/Infs.
4. **Dual-platform compilation:** Every PR/session must keep x86-64 Windows/Linux and ARM64 macOS compiling cleanly. Gate Metal-only code behind `#[cfg(all(target_os = "macos", feature = "metal"))]`.
5. **No fabricated data:** Never invent benchmark numbers, test outputs, or hardware measurements. Only record observed outputs in `DEVLOG.md`.
6. **Respect phase gates:** Do not skip ahead to advanced optimizations (e.g., KV quantization, speculative decoding) before the active phase's correctness gate passes.
7. **Pedagogical requirement:** Whenever introducing a major algorithm, add or update its learning guide in `docs/learning/` covering all 8 required dimensions (math, dimensions, memory layout, numerical stability, FLOP complexity, memory bandwidth, hardware optimization, and speed/memory/accuracy trade-offs).
8. **Git safety:** Never push to remotes, force-push, rewrite shared history, or publish releases without explicit user approval.

## 4. End-of-Session Protocol (Mandatory)

At the end of every development session, append a new dated session entry to `DEVLOG.md` documenting:
- Completed work (with exact file paths and crate/symbol names)
- Important decisions (and any new ADRs)
- Exact tests executed and observed results
- Verified benchmark results (or explicit statement if none were run)
- Known bugs and environment caveats
- Technical debt
- Next recommended task (concrete, actionable starting point for the next machine/agent)
