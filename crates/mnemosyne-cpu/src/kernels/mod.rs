//! CPU compute kernels.
//!
//! - `scalar`: Pure, portable scalar reference kernels (Phase 2A/2B).
//! - `blocked`: 100% safe cache-blocked and register-tiled kernels (Phase 3A).

pub mod blocked;
pub mod scalar;
