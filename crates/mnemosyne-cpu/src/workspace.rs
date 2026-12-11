//! Reusable `MemoryLedger`-tracked scratch workspace for CPU kernels.

use std::sync::Arc;

use mnemosyne_core::{MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result};

/// Reusable `f32` scratchpad backed by an RAII [`MemoryReservation`] in
/// [`MemoryCategory::Scratch`].
///
/// Growing the workspace charges only incremental capacity increases to the
/// ledger; subsequent calls at the same or smaller size incur **zero** OS
/// heap allocations or page faults.
#[derive(Debug)]
pub struct ScratchWorkspace {
    buf: Vec<f32>,
    reservation: MemoryReservation,
}

impl ScratchWorkspace {
    /// Creates an empty scratch workspace bound to `ledger`.
    pub fn new(ledger: &Arc<MemoryLedger>) -> Result<Self> {
        let reservation = ledger.try_reserve(MemoryCategory::Scratch, 0)?;
        Ok(Self {
            buf: Vec::new(),
            reservation,
        })
    }

    /// Creates a scratch workspace pre-allocated for at least `initial_len` `f32` elements.
    pub fn with_capacity(initial_len: usize, ledger: &Arc<MemoryLedger>) -> Result<Self> {
        let mut ws = Self::new(ledger)?;
        let _ = ws.as_mut_slice(initial_len)?;
        Ok(ws)
    }

    /// Returns the number of reserved `f32` elements tracked in [`MemoryLedger`].
    pub fn capacity_elems(&self) -> usize {
        self.buf.capacity()
    }

    /// Returns the currently tracked scratch byte reservation.
    pub const fn reserved_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }

    /// Ensures the workspace holds at least `len` zero-initialized `f32` elements
    /// and returns `&mut [f32]` of length `len`, reusing existing capacity when possible.
    pub fn as_mut_slice(&mut self, len: usize) -> Result<&mut [f32]> {
        if len > self.buf.capacity() {
            let needed_bytes = len.checked_mul(std::mem::size_of::<f32>()).ok_or(
                MnemosyneError::SizeOverflow {
                    context: "ScratchWorkspace element bytes",
                },
            )?;
            let current_reserved = self.reservation.reserved_bytes();
            if needed_bytes > current_reserved {
                self.reservation.try_grow(needed_bytes - current_reserved)?;
            }
            self.buf.clear();
            self.buf
                .try_reserve_exact(len)
                .map_err(|_| MnemosyneError::AllocationFailed {
                    requested_bytes: needed_bytes,
                    context: "ScratchWorkspace::as_mut_slice",
                })?;
            let actual_bytes = self
                .buf
                .capacity()
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "ScratchWorkspace capacity bytes",
                })?;
            if actual_bytes > self.reservation.reserved_bytes() {
                self.reservation
                    .try_grow(actual_bytes - self.reservation.reserved_bytes())?;
            }
        }

        self.buf.resize(len, 0.0);
        Ok(&mut self.buf[..len])
    }
}
