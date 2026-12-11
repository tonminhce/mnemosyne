//! Memory budget configuration, thread-safe accounting, and RAII reservations.
//!
//! A core principle of Project Mnemosyne is that memory is a first-class
//! runtime constraint, not an afterthought. Every managed backing storage buffer
//! reserves capacity in [`MemoryLedger`] via [`MemoryReservation`], ensuring
//! automatic release on drop and hard enforcement of configured memory ceilings.
//!
//! ## What `MemoryLedger` Tracks vs Does Not Track
//! - **Tracked:** Managed tensor backing buffer capacity (`Vec<T>` capacity in bytes)
//!   across `Weights`, `KvCache`, `Activations`, `Scratch`, and `Other`.
//! - **Not Tracked:** Total OS process Resident Set Size (RSS), allocator page
//!   fragmentation or heap metadata, stack frames, `Arc` control blocks, or tiny
//!   shape/stride metadata `Vec<usize>` vectors. Therefore, `MemoryLedger` is a
//!   managed allocation budget rather than a hard OS RSS sandbox.

use std::fmt;
use std::sync::{Arc, Mutex};

use crate::error::{MnemosyneError, Result};

/// Logical subsystem owning an allocation in the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryCategory {
    /// Model parameters / weight tensors.
    Weights,
    /// Key-value attention cache blocks.
    KvCache,
    /// Transient intermediate layer activations.
    Activations,
    /// Scratchpad / workspace buffers for kernels.
    Scratch,
    /// Uncategorized runtime allocations.
    Other,
}

impl fmt::Display for MemoryCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Weights => "weights",
            Self::KvCache => "kv_cache",
            Self::Activations => "activations",
            Self::Scratch => "scratch",
            Self::Other => "other",
        };
        f.write_str(label)
    }
}

/// Memory budget policy specifying a hard ceiling and optional soft targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Strict maximum total managed bytes tracked by the ledger.
    pub hard_limit_bytes: usize,
    /// Optional advisory target for model weights.
    pub weights_target_bytes: Option<usize>,
    /// Optional advisory target for KV cache storage.
    pub kv_cache_target_bytes: Option<usize>,
    /// Optional advisory target for transient activations.
    pub activations_target_bytes: Option<usize>,
    /// Optional advisory target for kernel scratch buffers.
    pub scratch_target_bytes: Option<usize>,
}

impl MemoryBudget {
    /// Creates a new memory budget with a strict hard limit and no soft targets.
    pub const fn new(hard_limit_bytes: usize) -> Self {
        Self {
            hard_limit_bytes,
            weights_target_bytes: None,
            kv_cache_target_bytes: None,
            activations_target_bytes: None,
            scratch_target_bytes: None,
        }
    }

    /// Creates an effectively unbounded managed ledger (`usize::MAX` limit).
    ///
    /// Useful for unit tests or parity harnesses that still want exact byte
    /// accounting without enforcing a tight ceiling.
    pub const fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Sets an advisory target for weight memory.
    #[must_use]
    pub const fn with_weights_target(mut self, bytes: usize) -> Self {
        self.weights_target_bytes = Some(bytes);
        self
    }

    /// Sets an advisory target for KV cache memory.
    #[must_use]
    pub const fn with_kv_cache_target(mut self, bytes: usize) -> Self {
        self.kv_cache_target_bytes = Some(bytes);
        self
    }

    /// Sets an advisory target for activation memory.
    #[must_use]
    pub const fn with_activations_target(mut self, bytes: usize) -> Self {
        self.activations_target_bytes = Some(bytes);
        self
    }

    /// Sets an advisory target for scratch buffer memory.
    #[must_use]
    pub const fn with_scratch_target(mut self, bytes: usize) -> Self {
        self.scratch_target_bytes = Some(bytes);
        self
    }
}

/// Point-in-time breakdown of tracked managed runtime memory usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Total currently allocated managed bytes across all categories.
    pub total_bytes: usize,
    /// High-water mark of `total_bytes` observed over the ledger's lifetime.
    pub peak_bytes: usize,
    /// Configured hard limit in bytes.
    pub hard_limit_bytes: usize,
    /// Current bytes attributed to model weights.
    pub weights_bytes: usize,
    /// Current bytes attributed to KV cache.
    pub kv_cache_bytes: usize,
    /// Current bytes attributed to activations.
    pub activations_bytes: usize,
    /// Current bytes attributed to scratch workspaces.
    pub scratch_bytes: usize,
    /// Current bytes attributed to other allocations.
    pub other_bytes: usize,
}

impl MemorySnapshot {
    /// Returns remaining headroom below `hard_limit_bytes`.
    pub const fn available_bytes(&self) -> usize {
        self.hard_limit_bytes.saturating_sub(self.total_bytes)
    }

    /// Returns fraction of `hard_limit_bytes` currently in use (`0.0..=1.0`).
    #[allow(clippy::cast_precision_loss)]
    pub fn utilization(&self) -> f64 {
        if self.hard_limit_bytes == 0 {
            return 0.0;
        }
        self.total_bytes as f64 / self.hard_limit_bytes as f64
    }
}

#[derive(Debug, Default)]
#[allow(clippy::struct_field_names)]
struct LedgerState {
    total_bytes: usize,
    peak_bytes: usize,
    weights_bytes: usize,
    kv_cache_bytes: usize,
    activations_bytes: usize,
    scratch_bytes: usize,
    other_bytes: usize,
}

impl LedgerState {
    fn category_mut(&mut self, category: MemoryCategory) -> &mut usize {
        match category {
            MemoryCategory::Weights => &mut self.weights_bytes,
            MemoryCategory::KvCache => &mut self.kv_cache_bytes,
            MemoryCategory::Activations => &mut self.activations_bytes,
            MemoryCategory::Scratch => &mut self.scratch_bytes,
            MemoryCategory::Other => &mut self.other_bytes,
        }
    }
}

/// Thread-safe memory accounting ledger enforcing a [`MemoryBudget`].
#[derive(Debug)]
pub struct MemoryLedger {
    budget: MemoryBudget,
    state: Mutex<LedgerState>,
}

impl MemoryLedger {
    /// Creates a new ledger enforcing `budget`.
    pub fn new(budget: MemoryBudget) -> Self {
        Self {
            budget,
            state: Mutex::new(LedgerState::default()),
        }
    }

    /// Creates a shared reference-counted [`MemoryLedger`] enforcing `budget`.
    pub fn new_shared(budget: MemoryBudget) -> Arc<Self> {
        Arc::new(Self::new(budget))
    }

    /// Returns the configured [`MemoryBudget`].
    pub const fn budget(&self) -> &MemoryBudget {
        &self.budget
    }

    /// Atomically reserves `bytes` under `category` and returns an RAII guard
    /// that automatically releases the reservation when dropped.
    pub fn try_reserve(
        self: &Arc<Self>,
        category: MemoryCategory,
        bytes: usize,
    ) -> Result<MemoryReservation> {
        self.try_allocate(category, bytes)?;
        Ok(MemoryReservation {
            ledger: Arc::clone(self),
            category,
            reserved_bytes: bytes,
        })
    }

    /// Atomically checks and records an allocation of `bytes` under `category`.
    ///
    /// Returns `Err(MnemosyneError::MemoryBudgetExceeded)` without mutating state
    /// if the request would exceed `budget.hard_limit_bytes`.
    pub fn try_allocate(&self, category: MemoryCategory, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| MnemosyneError::InternalStatePoisoned {
                context: "MemoryLedger::try_allocate",
            })?;

        let new_total =
            state
                .total_bytes
                .checked_add(bytes)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "memory ledger total bytes",
                })?;

        if new_total > self.budget.hard_limit_bytes {
            let available_bytes = self
                .budget
                .hard_limit_bytes
                .saturating_sub(state.total_bytes);
            return Err(MnemosyneError::MemoryBudgetExceeded {
                category,
                requested_bytes: bytes,
                available_bytes,
                limit_bytes: self.budget.hard_limit_bytes,
            });
        }

        let cat_slot = state.category_mut(category);
        *cat_slot = cat_slot
            .checked_add(bytes)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "memory ledger category bytes",
            })?;
        state.total_bytes = new_total;
        state.peak_bytes = state.peak_bytes.max(new_total);

        Ok(())
    }

    /// Records the release of `bytes` previously allocated under `category`.
    pub fn deallocate(&self, category: MemoryCategory, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }

        let mut state = self
            .state
            .lock()
            .map_err(|_| MnemosyneError::InternalStatePoisoned {
                context: "MemoryLedger::deallocate",
            })?;

        let current_bytes = *state.category_mut(category);
        if bytes > current_bytes {
            return Err(MnemosyneError::MemoryUnderflow {
                category,
                released_bytes: bytes,
                current_bytes,
            });
        }

        *state.category_mut(category) -= bytes;
        state.total_bytes -= bytes;
        Ok(())
    }

    /// Non-panicking release helper used exclusively by [`MemoryReservation::drop`].
    fn release_on_drop(&self, category: MemoryCategory, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cat_slot = state.category_mut(category);
        let released = bytes.min(*cat_slot);
        *cat_slot -= released;
        state.total_bytes = state.total_bytes.saturating_sub(released);
    }

    /// Returns a consistent snapshot of current and peak memory accounting.
    pub fn snapshot(&self) -> Result<MemorySnapshot> {
        let state = self
            .state
            .lock()
            .map_err(|_| MnemosyneError::InternalStatePoisoned {
                context: "MemoryLedger::snapshot",
            })?;

        Ok(MemorySnapshot {
            total_bytes: state.total_bytes,
            peak_bytes: state.peak_bytes,
            hard_limit_bytes: self.budget.hard_limit_bytes,
            weights_bytes: state.weights_bytes,
            kv_cache_bytes: state.kv_cache_bytes,
            activations_bytes: state.activations_bytes,
            scratch_bytes: state.scratch_bytes,
            other_bytes: state.other_bytes,
        })
    }
}

/// RAII reservation guard tying a backing allocation's lifetime to [`MemoryLedger`].
#[derive(Debug)]
pub struct MemoryReservation {
    ledger: Arc<MemoryLedger>,
    category: MemoryCategory,
    reserved_bytes: usize,
}

impl MemoryReservation {
    /// Returns the category billed by this reservation.
    pub const fn category(&self) -> MemoryCategory {
        self.category
    }

    /// Returns the currently reserved byte count.
    pub const fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Returns a handle to the underlying [`MemoryLedger`].
    pub const fn ledger(&self) -> &Arc<MemoryLedger> {
        &self.ledger
    }

    /// Attempts to expand this reservation by `additional_bytes` atomically.
    ///
    /// On budget failure, existing reserved bytes remain unchanged.
    pub fn try_grow(&mut self, additional_bytes: usize) -> Result<()> {
        if additional_bytes == 0 {
            return Ok(());
        }
        let new_reserved = self.reserved_bytes.checked_add(additional_bytes).ok_or(
            MnemosyneError::SizeOverflow {
                context: "memory reservation growth",
            },
        )?;
        self.ledger.try_allocate(self.category, additional_bytes)?;
        self.reserved_bytes = new_reserved;
        Ok(())
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.ledger
            .release_on_drop(self.category, self.reserved_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::{MemoryBudget, MemoryCategory, MemoryLedger};
    use crate::error::MnemosyneError;
    use std::thread;

    #[test]
    fn tracks_allocations_peak_and_rejects_over_budget() {
        let budget = MemoryBudget::new(1024)
            .with_weights_target(512)
            .with_kv_cache_target(384);
        let ledger = MemoryLedger::new(budget);

        ledger
            .try_allocate(MemoryCategory::Weights, 512)
            .expect("weights fit");
        ledger
            .try_allocate(MemoryCategory::KvCache, 384)
            .expect("kv fits");

        let err = ledger
            .try_allocate(MemoryCategory::Activations, 256)
            .expect_err("should exceed 1024 limit");
        assert_eq!(
            err,
            MnemosyneError::MemoryBudgetExceeded {
                category: MemoryCategory::Activations,
                requested_bytes: 256,
                available_bytes: 128,
                limit_bytes: 1024,
            }
        );

        let snap = ledger.snapshot().expect("snapshot");
        assert_eq!(snap.total_bytes, 896);
        assert_eq!(snap.peak_bytes, 896);
        assert_eq!(snap.available_bytes(), 128);

        ledger
            .deallocate(MemoryCategory::KvCache, 128)
            .expect("deallocate kv");
        let after = ledger.snapshot().expect("snapshot after free");
        assert_eq!(after.total_bytes, 768);
        assert_eq!(after.peak_bytes, 896);
        assert_eq!(after.kv_cache_bytes, 256);
    }

    #[test]
    fn detects_underflow_without_mutating_state() {
        let ledger = MemoryLedger::new(MemoryBudget::new(512));
        ledger
            .try_allocate(MemoryCategory::Scratch, 64)
            .expect("alloc scratch");
        let err = ledger
            .deallocate(MemoryCategory::Scratch, 128)
            .expect_err("underflow");
        assert_eq!(
            err,
            MnemosyneError::MemoryUnderflow {
                category: MemoryCategory::Scratch,
                released_bytes: 128,
                current_bytes: 64,
            }
        );
        assert_eq!(ledger.snapshot().expect("snap").scratch_bytes, 64);
    }

    #[test]
    fn reservation_raii_releases_and_try_grow_rolls_back_on_limit() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(512));
        {
            let mut res = ledger
                .try_reserve(MemoryCategory::Activations, 256)
                .expect("256 fits");
            assert_eq!(res.reserved_bytes(), 256);
            assert_eq!(ledger.snapshot().expect("snap").total_bytes, 256);

            res.try_grow(128).expect("grow to 384");
            assert_eq!(res.reserved_bytes(), 384);

            let err = res.try_grow(256).expect_err("exceeds 512");
            assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
            assert_eq!(res.reserved_bytes(), 384);
        }
        let after = ledger.snapshot().expect("after drop");
        assert_eq!(after.total_bytes, 0);
        assert_eq!(after.peak_bytes, 384);
    }

    #[test]
    fn concurrent_reservations_never_exceed_budget_and_drain_to_zero() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let l = std::sync::Arc::clone(&ledger);
            handles.push(thread::spawn(move || {
                for _ in 0..200 {
                    if let Ok(guard) = l.try_reserve(MemoryCategory::Scratch, 768) {
                        let snap = l.snapshot().expect("snap");
                        assert!(snap.total_bytes <= 4096);
                        drop(guard);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("thread joined");
        }
        let final_snap = ledger.snapshot().expect("final snap");
        assert_eq!(final_snap.total_bytes, 0);
        assert!(final_snap.peak_bytes <= 4096);
    }
}
