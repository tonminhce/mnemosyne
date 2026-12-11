//! Safe, owned tensor backing storage with RAII [`MemoryLedger`] accounting.
//!
//! In Phase 1, `CpuStorage` stores typed `Vec<T>` buffers in 100% safe Rust
//! (`unsafe_code = "deny"`). Buffers inherit Rust's natural alignment
//! (`align_of::<T>()`, e.g., 4 bytes for `f32`) rather than custom 32/64-byte
//! SIMD alignment (deferred to a dedicated safety-reviewed phase per ADR 0005).

use std::sync::Arc;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{MnemosyneError, Result};
use crate::layout::{Layout, LayoutOdometer};
use crate::memory::{MemoryCategory, MemoryLedger, MemoryReservation};

/// Typed safe CPU vector storage for all supported scalar [`DType`] variants.
#[derive(Debug)]
enum CpuBuffer {
    F32(Vec<f32>),
    F16Bits(Vec<u16>),
    BF16Bits(Vec<u16>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    I32(Vec<i32>),
}

impl CpuBuffer {
    const fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16Bits(_) => DType::F16,
            Self::BF16Bits(_) => DType::BF16,
            Self::I8(_) => DType::I8,
            Self::U8(_) => DType::U8,
            Self::I32(_) => DType::I32,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16Bits(v) | Self::BF16Bits(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I32(v) => v.len(),
        }
    }

    fn capacity(&self) -> usize {
        match self {
            Self::F32(v) => v.capacity(),
            Self::F16Bits(v) | Self::BF16Bits(v) => v.capacity(),
            Self::I8(v) => v.capacity(),
            Self::U8(v) => v.capacity(),
            Self::I32(v) => v.capacity(),
        }
    }

    fn data_ptr_address(&self) -> usize {
        match self {
            Self::F32(v) => v.as_ptr() as usize,
            Self::F16Bits(v) | Self::BF16Bits(v) => v.as_ptr() as usize,
            Self::I8(v) => v.as_ptr() as usize,
            Self::U8(v) => v.as_ptr() as usize,
            Self::I32(v) => v.as_ptr() as usize,
        }
    }
}

/// Safe owned CPU backing buffer tied to an RAII [`MemoryReservation`].
#[derive(Debug)]
pub struct CpuStorage {
    buffer: CpuBuffer,
    reservation: MemoryReservation,
}

impl CpuStorage {
    /// Wraps an existing `Vec<f32>` in managed storage, reserving its full
    /// heap capacity (`data.capacity() * 4`) in `ledger`.
    pub fn from_vec_f32(
        data: Vec<f32>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let cap_bytes = data.capacity().checked_mul(DType::F32.size_bytes()).ok_or(
            MnemosyneError::SizeOverflow {
                context: "CpuStorage::from_vec_f32 capacity bytes",
            },
        )?;
        let reservation = ledger.try_reserve(category, cap_bytes)?;
        Ok(Self {
            buffer: CpuBuffer::F32(data),
            reservation,
        })
    }

    /// Wraps an existing `Vec<i32>` in managed storage, reserving its full
    /// heap capacity (`data.capacity() * 4`) in `ledger`.
    pub fn from_vec_i32(
        data: Vec<i32>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let cap_bytes = data.capacity().checked_mul(DType::I32.size_bytes()).ok_or(
            MnemosyneError::SizeOverflow {
                context: "CpuStorage::from_vec_i32 capacity bytes",
            },
        )?;
        let reservation = ledger.try_reserve(category, cap_bytes)?;
        Ok(Self {
            buffer: CpuBuffer::I32(data),
            reservation,
        })
    }

    /// Reserves memory in `ledger`, fallibly allocates a dense `F32` buffer of
    /// `len` elements, reconciles capacity, and populates it via `fill`.
    ///
    /// If budget reservation, host allocation, or `fill` returns an error, any
    /// ledger reservation is rolled back automatically.
    pub fn allocate_f32_with<F>(
        len: usize,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        fill: F,
    ) -> Result<Self>
    where
        F: FnOnce(&mut [f32]) -> Result<()>,
    {
        let (mut v, reservation) = allocate_filled(
            len,
            0.0_f32,
            DType::F32,
            category,
            ledger,
            "CpuStorage::allocate_f32_with",
        )?;
        fill(&mut v)?;
        Ok(Self {
            buffer: CpuBuffer::F32(v),
            reservation,
        })
    }

    /// Allocates zero-initialized CPU storage of `len` elements of `dtype`.
    ///
    /// Checks budget before allocating, uses fallible `try_reserve_exact`,
    /// automatically rolls back the ledger reservation if host allocation
    /// fails, and reconciles any extra allocator capacity.
    pub fn zeros(
        len: usize,
        dtype: DType,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        match dtype {
            DType::F32 => {
                let (v, reservation) =
                    allocate_filled(len, 0.0_f32, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::F32(v),
                    reservation,
                })
            }
            DType::F16 => {
                let (v, reservation) =
                    allocate_filled(len, 0_u16, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::F16Bits(v),
                    reservation,
                })
            }
            DType::BF16 => {
                let (v, reservation) =
                    allocate_filled(len, 0_u16, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::BF16Bits(v),
                    reservation,
                })
            }
            DType::I8 => {
                let (v, reservation) =
                    allocate_filled(len, 0_i8, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::I8(v),
                    reservation,
                })
            }
            DType::U8 => {
                let (v, reservation) =
                    allocate_filled(len, 0_u8, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::U8(v),
                    reservation,
                })
            }
            DType::I32 => {
                let (v, reservation) =
                    allocate_filled(len, 0_i32, dtype, category, ledger, "CpuStorage::zeros")?;
                Ok(Self {
                    buffer: CpuBuffer::I32(v),
                    reservation,
                })
            }
        }
    }

    /// Allocates CPU storage of `len` `F32` elements initialized to `value`.
    pub fn full_f32(
        len: usize,
        value: f32,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let (v, reservation) = allocate_filled(
            len,
            value,
            DType::F32,
            category,
            ledger,
            "CpuStorage::full_f32",
        )?;
        Ok(Self {
            buffer: CpuBuffer::F32(v),
            reservation,
        })
    }

    /// Returns the element data type stored in this buffer.
    pub const fn dtype(&self) -> DType {
        self.buffer.dtype()
    }

    /// Returns the number of initialized logical storage elements.
    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    /// Returns the allocated element capacity of the backing `Vec`.
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `len() * dtype().size_bytes()`.
    pub fn logical_bytes(&self) -> usize {
        self.len() * self.dtype().size_bytes()
    }

    /// Returns the total managed bytes reserved in [`MemoryLedger`] (matching
    /// backing capacity).
    pub const fn allocated_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }

    /// Returns the guaranteed natural alignment in bytes for this storage type.
    ///
    /// Phase 1 uses standard safe `Vec<T>` allocation (`align_of::<T>()`),
    /// matching [`DType::alignment`]. It intentionally does not claim 32-byte
    /// or 64-byte SIMD alignment.
    pub const fn alignment_bytes(&self) -> usize {
        self.dtype().alignment()
    }

    /// Returns the numeric address of the backing buffer pointer for diagnostics.
    pub fn data_ptr_address(&self) -> usize {
        self.buffer.data_ptr_address()
    }

    /// Returns the memory category under which this storage was reserved.
    pub const fn category(&self) -> MemoryCategory {
        self.reservation.category()
    }

    /// Returns the [`MemoryLedger`] tracking this storage.
    pub const fn ledger(&self) -> &Arc<MemoryLedger> {
        self.reservation.ledger()
    }

    /// Borrows the backing `f32` slice if `dtype() == DType::F32`.
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        match &self.buffer {
            CpuBuffer::F32(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::F32,
                actual: other.dtype(),
            }),
        }
    }

    /// Borrows the backing `u16` bit slice if `dtype() == DType::F16`.
    pub fn as_f16_bits_slice(&self) -> Result<&[u16]> {
        match &self.buffer {
            CpuBuffer::F16Bits(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::F16,
                actual: other.dtype(),
            }),
        }
    }

    /// Borrows the backing `u16` bit slice if `dtype() == DType::BF16`.
    pub fn as_bf16_bits_slice(&self) -> Result<&[u16]> {
        match &self.buffer {
            CpuBuffer::BF16Bits(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::BF16,
                actual: other.dtype(),
            }),
        }
    }

    /// Borrows the backing `i8` slice if `dtype() == DType::I8`.
    pub fn as_i8_slice(&self) -> Result<&[i8]> {
        match &self.buffer {
            CpuBuffer::I8(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::I8,
                actual: other.dtype(),
            }),
        }
    }

    /// Borrows the backing `u8` slice if `dtype() == DType::U8`.
    pub fn as_u8_slice(&self) -> Result<&[u8]> {
        match &self.buffer {
            CpuBuffer::U8(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::U8,
                actual: other.dtype(),
            }),
        }
    }

    /// Borrows the backing `i32` slice if `dtype() == DType::I32`.
    pub fn as_i32_slice(&self) -> Result<&[i32]> {
        match &self.buffer {
            CpuBuffer::I32(v) => Ok(v.as_slice()),
            other => Err(MnemosyneError::DTypeMismatch {
                expected: DType::I32,
                actual: other.dtype(),
            }),
        }
    }

    /// Extracts logical row-major elements for an `F32` layout (contiguous or strided).
    pub(crate) fn extract_logical_f32(&self, layout: &Layout) -> Result<Vec<f32>> {
        if layout.dtype() != DType::F32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::F32,
                actual: layout.dtype(),
            });
        }
        let src = self.as_f32_slice()?;
        let numel = layout.num_elements()?;
        let mut out = Vec::new();
        out.try_reserve_exact(numel)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: numel.saturating_mul(DType::F32.size_bytes()),
                context: "CpuStorage::extract_logical_f32",
            })?;
        collect_strided(src, layout, &mut out)?;
        Ok(out)
    }

    /// Extracts logical row-major elements for an `I32` layout (contiguous or strided).
    pub(crate) fn extract_logical_i32(&self, layout: &Layout) -> Result<Vec<i32>> {
        if layout.dtype() != DType::I32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::I32,
                actual: layout.dtype(),
            });
        }
        let src = self.as_i32_slice()?;
        let numel = layout.num_elements()?;
        let mut out = Vec::new();
        out.try_reserve_exact(numel)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: numel.saturating_mul(DType::I32.size_bytes()),
                context: "CpuStorage::extract_logical_i32",
            })?;
        collect_strided(src, layout, &mut out)?;
        Ok(out)
    }

    /// Materializes a potentially non-contiguous view into a fresh dense
    /// [`CpuStorage`] in logical row-major order, billed to the same ledger.
    pub(crate) fn materialize_contiguous(&self, layout: &Layout) -> Result<Self> {
        if layout.dtype() != self.dtype() {
            return Err(MnemosyneError::DTypeMismatch {
                expected: self.dtype(),
                actual: layout.dtype(),
            });
        }
        let required = layout.required_storage_elements()?;
        if required > self.len() {
            return Err(MnemosyneError::StorageOutOfBounds {
                required_elements: required,
                storage_elements: self.len(),
            });
        }

        let category = self.category();
        let ledger = self.ledger();
        match &self.buffer {
            CpuBuffer::F32(src) => {
                let (v, res) = materialize_typed(src, layout, DType::F32, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::F32(v),
                    reservation: res,
                })
            }
            CpuBuffer::F16Bits(src) => {
                let (v, res) = materialize_typed(src, layout, DType::F16, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::F16Bits(v),
                    reservation: res,
                })
            }
            CpuBuffer::BF16Bits(src) => {
                let (v, res) = materialize_typed(src, layout, DType::BF16, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::BF16Bits(v),
                    reservation: res,
                })
            }
            CpuBuffer::I8(src) => {
                let (v, res) = materialize_typed(src, layout, DType::I8, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::I8(v),
                    reservation: res,
                })
            }
            CpuBuffer::U8(src) => {
                let (v, res) = materialize_typed(src, layout, DType::U8, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::U8(v),
                    reservation: res,
                })
            }
            CpuBuffer::I32(src) => {
                let (v, res) = materialize_typed(src, layout, DType::I32, category, ledger)?;
                Ok(Self {
                    buffer: CpuBuffer::I32(v),
                    reservation: res,
                })
            }
        }
    }
}

/// Device-abstracted tensor backing storage.
#[derive(Debug)]
pub enum Storage {
    /// Host CPU backing buffer.
    Cpu(CpuStorage),
}

impl Storage {
    /// Returns the execution device owning this storage.
    pub const fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    /// Returns the element data type.
    pub const fn dtype(&self) -> DType {
        match self {
            Self::Cpu(s) => s.dtype(),
        }
    }

    /// Returns the number of initialized storage elements.
    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(s) => s.len(),
        }
    }

    /// Returns the allocated element capacity.
    pub fn capacity(&self) -> usize {
        match self {
            Self::Cpu(s) => s.capacity(),
        }
    }

    /// Returns `true` if `len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns logical stored bytes (`len() * dtype().size_bytes()`).
    pub fn logical_bytes(&self) -> usize {
        match self {
            Self::Cpu(s) => s.logical_bytes(),
        }
    }

    /// Returns managed allocated bytes reserved in [`MemoryLedger`].
    pub const fn allocated_bytes(&self) -> usize {
        match self {
            Self::Cpu(s) => s.allocated_bytes(),
        }
    }

    /// Returns guaranteed natural alignment in bytes.
    pub const fn alignment_bytes(&self) -> usize {
        match self {
            Self::Cpu(s) => s.alignment_bytes(),
        }
    }

    /// Returns the memory category of this storage.
    pub const fn category(&self) -> MemoryCategory {
        match self {
            Self::Cpu(s) => s.category(),
        }
    }

    /// Returns the [`MemoryLedger`] managing this storage.
    pub const fn ledger(&self) -> &Arc<MemoryLedger> {
        match self {
            Self::Cpu(s) => s.ledger(),
        }
    }

    /// Returns the underlying [`CpuStorage`] if on CPU.
    pub const fn as_cpu(&self) -> Result<&CpuStorage> {
        match self {
            Self::Cpu(s) => Ok(s),
        }
    }
}

fn allocate_uninitialized_reserved<T>(
    len: usize,
    dtype: DType,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
    context: &'static str,
) -> Result<(Vec<T>, MemoryReservation)> {
    let requested_bytes = len
        .checked_mul(dtype.size_bytes())
        .ok_or(MnemosyneError::SizeOverflow { context })?;

    let reservation = ledger.try_reserve(category, requested_bytes)?;
    let mut vec = Vec::new();
    if vec.try_reserve_exact(len).is_err() {
        // Dropping `reservation` automatically releases `requested_bytes`.
        return Err(MnemosyneError::AllocationFailed {
            requested_bytes,
            context,
        });
    }
    Ok((vec, reservation))
}

fn reconcile_capacity<T>(
    vec: &Vec<T>,
    dtype: DType,
    reservation: &mut MemoryReservation,
    context: &'static str,
) -> Result<()> {
    let actual_cap_bytes = vec
        .capacity()
        .checked_mul(dtype.size_bytes())
        .ok_or(MnemosyneError::SizeOverflow { context })?;
    let reserved = reservation.reserved_bytes();
    if actual_cap_bytes > reserved {
        reservation.try_grow(actual_cap_bytes - reserved)?;
    }
    Ok(())
}

fn allocate_filled<T: Clone>(
    len: usize,
    value: T,
    dtype: DType,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
    context: &'static str,
) -> Result<(Vec<T>, MemoryReservation)> {
    let (mut vec, mut reservation) =
        allocate_uninitialized_reserved(len, dtype, category, ledger, context)?;
    vec.resize(len, value);
    reconcile_capacity(&vec, dtype, &mut reservation, context)?;
    Ok((vec, reservation))
}

fn materialize_typed<T: Copy>(
    src: &[T],
    layout: &Layout,
    dtype: DType,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<(Vec<T>, MemoryReservation)> {
    let numel = layout.num_elements()?;
    let (mut dst, mut reservation) = allocate_uninitialized_reserved(
        numel,
        dtype,
        category,
        ledger,
        "CpuStorage::materialize_contiguous",
    )?;
    collect_strided(src, layout, &mut dst)?;
    reconcile_capacity(
        &dst,
        dtype,
        &mut reservation,
        "CpuStorage::materialize_contiguous",
    )?;
    Ok((dst, reservation))
}

fn collect_strided<T: Copy>(src: &[T], layout: &Layout, dst: &mut Vec<T>) -> Result<()> {
    let numel = layout.num_elements()?;
    if numel == 0 {
        return Ok(());
    }
    let required = layout.required_storage_elements()?;
    if required > src.len() {
        return Err(MnemosyneError::StorageOutOfBounds {
            required_elements: required,
            storage_elements: src.len(),
        });
    }

    let rank = layout.rank();
    if rank == 0 {
        dst.push(src[layout.offset_elements()]);
        return Ok(());
    }

    let dims = layout.shape().dims();
    let strides = layout.strides().as_slice();
    let mut odometer = LayoutOdometer::new(rank);
    let mut offset = layout.offset_elements();

    loop {
        dst.push(src[offset]);
        if !odometer.advance(dims, strides, &mut offset) {
            break;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::CpuStorage;
    use crate::dtype::DType;
    use crate::error::MnemosyneError;
    use crate::memory::{MemoryBudget, MemoryCategory, MemoryLedger};

    #[test]
    fn from_vec_tracks_full_capacity_and_releases_on_drop() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(1024));
        let mut data = Vec::with_capacity(16);
        data.extend_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]);

        {
            let storage = CpuStorage::from_vec_f32(data, MemoryCategory::Weights, &ledger)
                .expect("capacity 16 * 4 = 64 bytes fits");
            assert_eq!(storage.len(), 4);
            assert_eq!(storage.capacity(), 16);
            assert_eq!(storage.logical_bytes(), 16);
            assert_eq!(storage.allocated_bytes(), 64);
            assert_eq!(storage.alignment_bytes(), 4);
            assert_eq!(ledger.snapshot().expect("snap").total_bytes, 64);
        }

        assert_eq!(ledger.snapshot().expect("snap after drop").total_bytes, 0);
        assert_eq!(ledger.snapshot().expect("peak").peak_bytes, 64);
    }

    #[test]
    fn budget_violation_and_host_alloc_failure_do_not_leak() {
        let tight = MemoryLedger::new_shared(MemoryBudget::new(32));
        let err = CpuStorage::zeros(16, DType::F32, MemoryCategory::KvCache, &tight)
            .expect_err("64 bytes exceeds 32 byte limit");
        assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
        assert_eq!(tight.snapshot().expect("snap").total_bytes, 0);

        // Request an allocation larger than Rust's max isize object size under an
        // unlimited ledger to exercise fallible Vec::try_reserve_exact rollback.
        let unlimited = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let absurd_elems = (isize::MAX as usize / DType::F32.size_bytes()) + 1;
        let alloc_err =
            CpuStorage::zeros(absurd_elems, DType::F32, MemoryCategory::Other, &unlimited)
                .expect_err("must fail host allocation gracefully");
        assert!(matches!(alloc_err, MnemosyneError::AllocationFailed { .. }));
        assert_eq!(unlimited.snapshot().expect("rollback").total_bytes, 0);
    }
}
