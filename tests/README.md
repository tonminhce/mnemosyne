# Mnemosyne Test Suite

Project Mnemosyne organizes verification into three tiers:

1. **Unit Tests (per crate, e.g. `crates/mnemosyne-core/src/*.rs`)**:
   Fast, deterministic tests verifying local data structures, arithmetic bounds,
   kernel invariants, and error paths.

2. **Workspace Integration Tests (`tests/*.rs`)**:
   Cross-crate tests validating end-to-end contracts across `mnemosyne-core`,
   `mnemosyne-cpu`, and (in later phases) model execution, weight loaders, and
   hardware backends.

3. **Python Numerical Oracle Parity Tests (`reference-python/` + `tests/fixtures/`)**:
   Deterministic PyTorch reference scripts generate golden inputs/outputs or
   verify numerical agreement against Rust scalar, SIMD, and Metal kernels within
   documented tolerances (see `docs/methodology.md`).

## Running All Rust Tests

```powershell
# Windows PowerShell (ensure cargo is on PATH)
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo test --workspace
```

```zsh
# macOS / Linux
cargo test --workspace
```
