//! Immutable-storage `Tensor` abstraction and zero-copy views.

use std::sync::Arc;

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{MnemosyneError, Result};
use crate::layout::{Layout, LayoutOdometer, Shape, Strides};
use crate::memory::{MemoryCategory, MemoryLedger};
use crate::storage::{CpuStorage, Storage};

/// Diagnostic snapshot exposing backing storage sharing and layout bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageDiagnostics {
    /// Opaque identifier derived from the shared `Arc<Storage>` allocation address.
    pub storage_id: usize,
    /// Number of live `Tensor` handles sharing this backing storage.
    pub strong_count: usize,
    /// Element data type.
    pub dtype: DType,
    /// Execution device holding the backing storage.
    pub device: Device,
    /// Memory category billed in [`MemoryLedger`].
    pub category: MemoryCategory,
    /// Number of initialized elements in the backing storage.
    pub storage_elements: usize,
    /// Allocated capacity in elements of the backing storage.
    pub storage_capacity_elements: usize,
    /// Logical byte size of the backing storage (`storage_elements * dtype.size_bytes()`).
    pub storage_logical_bytes: usize,
    /// Total managed bytes reserved in [`MemoryLedger`] for the backing storage.
    pub storage_allocated_bytes: usize,
    /// Guaranteed alignment in bytes for the backing storage.
    pub guaranteed_alignment_bytes: usize,
    /// Starting element offset of this tensor view into backing storage.
    pub view_offset_elements: usize,
    /// Logical byte size of this tensor view (`numel * dtype.size_bytes()`).
    pub view_logical_bytes: usize,
}

/// Multi-dimensional tensor view over reference-counted immutable storage.
///
/// Cloning a `Tensor` or creating views (`transpose`, `permute`, `narrow`,
/// `slice`, `view`, and compatible `reshape`) increments the `Arc<Storage>`
/// reference count without copying data or duplicating [`MemoryLedger`]
/// accounting.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Arc<Storage>,
    layout: Layout,
}

impl Tensor {
    /// Constructs a [`Tensor`] after verifying dtype match and storage bounds.
    fn from_parts_checked(storage: Arc<Storage>, layout: Layout) -> Result<Self> {
        if layout.dtype() != storage.dtype() {
            return Err(MnemosyneError::DTypeMismatch {
                expected: storage.dtype(),
                actual: layout.dtype(),
            });
        }
        let required_elements = layout.required_storage_elements()?;
        let storage_elements = storage.len();
        if required_elements > storage_elements {
            return Err(MnemosyneError::StorageOutOfBounds {
                required_elements,
                storage_elements,
            });
        }
        Ok(Self { storage, layout })
    }

    /// Creates a contiguous `F32` tensor from an owned `Vec<f32>`.
    pub fn from_vec(
        data: Vec<f32>,
        shape: impl Into<Shape>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected_numel = shape.checked_num_elements()?;
        if data.len() != expected_numel {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![data.len()],
                to: shape.dims().to_vec(),
                reason: format!(
                    "vector length {} does not match target element count {expected_numel}",
                    data.len()
                ),
            });
        }

        let layout = Layout::contiguous(DType::F32, shape)?;
        let cpu_storage = CpuStorage::from_vec_f32(data, category, ledger)?;
        let storage = Arc::new(Storage::Cpu(cpu_storage));
        Self::from_parts_checked(storage, layout)
    }

    /// Creates a contiguous `I32` tensor from an owned `Vec<i32>`.
    pub fn from_vec_i32(
        data: Vec<i32>,
        shape: impl Into<Shape>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected_numel = shape.checked_num_elements()?;
        if data.len() != expected_numel {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![data.len()],
                to: shape.dims().to_vec(),
                reason: format!(
                    "vector length {} does not match target element count {expected_numel}",
                    data.len()
                ),
            });
        }

        let layout = Layout::contiguous(DType::I32, shape)?;
        let cpu_storage = CpuStorage::from_vec_i32(data, category, ledger)?;
        let storage = Arc::new(Storage::Cpu(cpu_storage));
        Self::from_parts_checked(storage, layout)
    }

    /// Allocates a contiguous `F32` tensor directly inside `ledger` and populates
    /// it via `fill`, avoiding untracked temporary `Vec<f32>` allocations.
    pub fn from_f32_writer<F>(
        shape: impl Into<Shape>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        fill: F,
    ) -> Result<Self>
    where
        F: FnOnce(&mut [f32]) -> Result<()>,
    {
        let layout = Layout::contiguous(DType::F32, shape)?;
        let numel = layout.num_elements()?;
        let cpu_storage = CpuStorage::allocate_f32_with(numel, category, ledger, fill)?;
        let storage = Arc::new(Storage::Cpu(cpu_storage));
        Self::from_parts_checked(storage, layout)
    }

    /// Creates a zero-initialized contiguous tensor of the given `shape` and `dtype`.
    pub fn zeros(
        shape: impl Into<Shape>,
        dtype: DType,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let layout = Layout::contiguous(dtype, shape)?;
        let numel = layout.num_elements()?;
        let cpu_storage = CpuStorage::zeros(numel, dtype, category, ledger)?;
        let storage = Arc::new(Storage::Cpu(cpu_storage));
        Self::from_parts_checked(storage, layout)
    }

    /// Creates a contiguous `F32` tensor filled with `value`.
    pub fn full(
        shape: impl Into<Shape>,
        value: f32,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let layout = Layout::contiguous(DType::F32, shape)?;
        let numel = layout.num_elements()?;
        let cpu_storage = CpuStorage::full_f32(numel, value, category, ledger)?;
        let storage = Arc::new(Storage::Cpu(cpu_storage));
        Self::from_parts_checked(storage, layout)
    }

    /// Returns the tensor shape.
    pub const fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Returns the tensor element strides.
    pub const fn strides(&self) -> &Strides {
        self.layout.strides()
    }

    /// Returns the full tensor [`Layout`].
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Returns a read-only borrow of the backing [`Storage`].
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Returns the starting element offset into the backing storage.
    pub const fn storage_offset(&self) -> usize {
        self.layout.offset_elements()
    }

    /// Returns the element data type.
    pub const fn dtype(&self) -> DType {
        self.layout.dtype()
    }

    /// Returns the device holding this tensor's storage.
    pub fn device(&self) -> Device {
        self.storage.device()
    }

    /// Returns the number of dimensions (rank).
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Returns the total logical number of elements.
    pub fn numel(&self) -> usize {
        self.layout
            .num_elements()
            .expect("validated Layout element count cannot overflow")
    }

    /// Returns the logical byte size (`numel() * dtype().size_bytes()`).
    pub fn logical_bytes(&self) -> usize {
        self.layout
            .size_bytes()
            .expect("validated Layout byte size cannot overflow")
    }

    /// Returns `true` if elements are laid out contiguously in row-major order.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Returns the number of live `Tensor` handles sharing this backing storage.
    pub fn storage_ref_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Returns `true` if `self` and `other` point to the exact same backing storage allocation.
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Returns an opaque identifier for the shared backing storage allocation.
    pub fn storage_id(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    /// Returns detailed storage sharing, capacity, alignment, and view diagnostics.
    pub fn storage_diagnostics(&self) -> StorageDiagnostics {
        StorageDiagnostics {
            storage_id: self.storage_id(),
            strong_count: self.storage_ref_count(),
            dtype: self.dtype(),
            device: self.device(),
            category: self.storage.category(),
            storage_elements: self.storage.len(),
            storage_capacity_elements: self.storage.capacity(),
            storage_logical_bytes: self.storage.logical_bytes(),
            storage_allocated_bytes: self.storage.allocated_bytes(),
            guaranteed_alignment_bytes: self.storage.alignment_bytes(),
            view_offset_elements: self.storage_offset(),
            view_logical_bytes: self.logical_bytes(),
        }
    }

    /// Checked single-element read for `F32` tensors.
    pub fn get_f32(&self, indices: &[usize]) -> Result<f32> {
        if self.dtype() != DType::F32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype(),
            });
        }
        let elem_offset = self.layout.element_offset(indices)?;
        let cpu = self.storage.as_cpu()?;
        let data = cpu.as_f32_slice()?;
        data.get(elem_offset)
            .copied()
            .ok_or(MnemosyneError::StorageOutOfBounds {
                required_elements: elem_offset + 1,
                storage_elements: data.len(),
            })
    }

    /// Returns a zero-copy slice of the logical elements if `self` is an `F32`
    /// contiguous tensor.
    pub fn as_contiguous_f32_slice(&self) -> Result<&[f32]> {
        if self.dtype() != DType::F32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::F32,
                actual: self.dtype(),
            });
        }
        if !self.is_contiguous() {
            let dims = self.shape().dims().to_vec();
            return Err(MnemosyneError::IncompatibleShape {
                from: dims.clone(),
                to: dims,
                reason: "tensor view is non-contiguous; call contiguous() first".to_string(),
            });
        }
        let numel = self.numel();
        if numel == 0 {
            return Ok(&[]);
        }
        let offset = self.storage_offset();
        let cpu = self.storage.as_cpu()?;
        let data = cpu.as_f32_slice()?;
        let end = offset
            .checked_add(numel)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "contiguous slice end",
            })?;
        data.get(offset..end)
            .ok_or(MnemosyneError::StorageOutOfBounds {
                required_elements: end,
                storage_elements: data.len(),
            })
    }

    /// Extracts all logical elements in row-major order into a new `Vec<f32>`.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let cpu = self.storage.as_cpu()?;
        cpu.extract_logical_f32(&self.layout)
    }

    /// Checked single-element read for `I32` tensors.
    pub fn get_i32(&self, indices: &[usize]) -> Result<i32> {
        if self.dtype() != DType::I32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::I32,
                actual: self.dtype(),
            });
        }
        let elem_offset = self.layout.element_offset(indices)?;
        let cpu = self.storage.as_cpu()?;
        let data = cpu.as_i32_slice()?;
        data.get(elem_offset)
            .copied()
            .ok_or(MnemosyneError::StorageOutOfBounds {
                required_elements: elem_offset + 1,
                storage_elements: data.len(),
            })
    }

    /// Returns a zero-copy slice of the logical elements if `self` is an `I32`
    /// contiguous tensor.
    pub fn as_contiguous_i32_slice(&self) -> Result<&[i32]> {
        if self.dtype() != DType::I32 {
            return Err(MnemosyneError::DTypeMismatch {
                expected: DType::I32,
                actual: self.dtype(),
            });
        }
        if !self.is_contiguous() {
            let dims = self.shape().dims().to_vec();
            return Err(MnemosyneError::IncompatibleShape {
                from: dims.clone(),
                to: dims,
                reason: "tensor view is non-contiguous; call contiguous() first".to_string(),
            });
        }
        let numel = self.numel();
        if numel == 0 {
            return Ok(&[]);
        }
        let offset = self.storage_offset();
        let cpu = self.storage.as_cpu()?;
        let data = cpu.as_i32_slice()?;
        let end = offset
            .checked_add(numel)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "contiguous i32 slice end",
            })?;
        data.get(offset..end)
            .ok_or(MnemosyneError::StorageOutOfBounds {
                required_elements: end,
                storage_elements: data.len(),
            })
    }

    /// Extracts all logical elements in row-major order into a new `Vec<i32>`.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        let cpu = self.storage.as_cpu()?;
        cpu.extract_logical_i32(&self.layout)
    }

    /// Returns a zero-copy transposed view swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let new_layout = self.layout.transpose(dim0, dim1)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy view with dimensions reordered by `axes`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let new_layout = self.layout.permute(axes)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy narrowed view along `axis` over `[start..start + len]`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        let new_layout = self.layout.narrow(axis, start, len)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy strided slice along `axis` over `start..end` with positive `step`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let new_layout = self.layout.slice(axis, start, end, step)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy reshaped view if `shape` is stride-compatible.
    ///
    /// Rejects stride-incompatible shapes with [`MnemosyneError::IncompatibleShape`]
    /// without allocating. Use [`Tensor::reshape`] when materialization on
    /// incompatible strides is desired.
    pub fn view(&self, shape: impl Into<Shape>) -> Result<Self> {
        let new_layout = self.layout.view(shape)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Reshapes the tensor to `shape`, returning a zero-copy view whenever
    /// stride-compatible and materializing a contiguous copy only when required.
    pub fn reshape(&self, shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = shape.into();
        let old_numel = self.numel();
        let new_numel = new_shape.checked_num_elements()?;
        if old_numel != new_numel {
            return Err(MnemosyneError::IncompatibleShape {
                from: self.shape().dims().to_vec(),
                to: new_shape.dims().to_vec(),
                reason: format!("element count mismatch ({old_numel} != {new_numel})"),
            });
        }

        match self.view(new_shape.clone()) {
            Ok(viewed) => Ok(viewed),
            Err(MnemosyneError::IncompatibleShape { .. }) => {
                let contig = self.contiguous()?;
                contig.view(new_shape)
            }
            Err(other) => Err(other),
        }
    }

    /// Returns a zero-copy view with a size-1 dimension inserted at `dim`.
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let new_layout = self.layout.unsqueeze(dim)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Returns a zero-copy view with the size-1 dimension at `dim` removed.
    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let new_layout = self.layout.squeeze(dim)?;
        Self::from_parts_checked(Arc::clone(&self.storage), new_layout)
    }

    /// Concatenates `F32` CPU tensors along `axis` into a new ledger-backed contiguous tensor.
    pub fn cat(
        tensors: &[&Self],
        axis: usize,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let out_dims = validate_cat_dims(tensors, axis)?;
        let rank = out_dims.len();
        let outer_count: usize = out_dims[..axis].iter().product();
        let inner_count: usize = out_dims[axis + 1..].iter().product();
        let out_axis_stride = out_dims[axis] * inner_count;

        Self::from_f32_writer(Shape::new(out_dims), category, ledger, |out| {
            if out.is_empty() {
                return Ok(());
            }
            let mut axis_cursor = 0_usize;
            for &t in tensors {
                let t_dims = t.shape().dims();
                let t_axis = t_dims[axis];
                if t_axis == 0 {
                    continue;
                }
                let src = t.storage().as_cpu()?.as_f32_slice()?;
                if t.is_contiguous() {
                    let src_off = t.storage_offset();
                    let chunk = t_axis * inner_count;
                    for outer in 0..outer_count {
                        let s0 = src_off + outer * chunk;
                        let d0 = outer * out_axis_stride + axis_cursor * inner_count;
                        out[d0..d0 + chunk].copy_from_slice(&src[s0..s0 + chunk]);
                    }
                } else {
                    let t_strides = t.strides().as_slice();
                    let mut in_off = t.storage_offset();
                    let mut odom = LayoutOdometer::new(rank);
                    for outer in 0..outer_count {
                        for a in 0..t_axis {
                            for inner in 0..inner_count {
                                let out_idx = outer * out_axis_stride
                                    + (axis_cursor + a) * inner_count
                                    + inner;
                                out[out_idx] = src[in_off];
                                let _ = odom.advance(t_dims, t_strides, &mut in_off);
                            }
                        }
                    }
                }
                axis_cursor += t_axis;
            }
            Ok(())
        })
    }

    /// Returns a contiguous tensor with identical logical elements.
    ///
    /// When `self.is_contiguous()` is already `true`, this returns a zero-copy
    /// clone sharing the same backing storage (`shares_storage_with == true`).
    /// Otherwise, it allocates fresh dense storage in [`MemoryLedger`] and
    /// copies elements in logical row-major order.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        let cpu = self.storage.as_cpu()?;
        let dense_cpu = cpu.materialize_contiguous(&self.layout)?;
        let dense_layout = Layout::contiguous(self.dtype(), self.shape().clone())?;
        let storage = Arc::new(Storage::Cpu(dense_cpu));
        Self::from_parts_checked(storage, dense_layout)
    }
}

fn validate_cat_dims(tensors: &[&Tensor], axis: usize) -> Result<Vec<usize>> {
    if tensors.is_empty() {
        return Err(MnemosyneError::InvalidShape {
            reason: "cat requires at least one input tensor".to_string(),
        });
    }
    let first = tensors[0];
    if first.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: first.device(),
            reason: "Tensor::cat only supports Device::Cpu",
        });
    }
    if first.dtype() != DType::F32 {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: first.dtype(),
            operation: "cat",
        });
    }
    let rank = first.rank();
    if axis >= rank {
        return Err(MnemosyneError::AxisOutOfBounds { axis, rank });
    }

    let base_dims = first.shape().dims();
    let mut total_axis = 0_usize;
    for &t in tensors {
        if t.device() != Device::Cpu {
            return Err(MnemosyneError::UnsupportedDevice {
                device: t.device(),
                reason: "Tensor::cat only supports Device::Cpu",
            });
        }
        if t.dtype() != first.dtype() {
            return Err(MnemosyneError::DTypeMismatch {
                expected: first.dtype(),
                actual: t.dtype(),
            });
        }
        if t.rank() != rank {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: rank,
                actual: t.rank(),
            });
        }
        let dims = t.shape().dims();
        for i in 0..rank {
            if i != axis && dims[i] != base_dims[i] {
                return Err(MnemosyneError::IncompatibleShape {
                    from: dims.to_vec(),
                    to: base_dims.to_vec(),
                    reason: format!(
                        "cat non-concatenated axis {i} mismatch ({} != {})",
                        dims[i], base_dims[i]
                    ),
                });
            }
        }
        total_axis = total_axis
            .checked_add(dims[axis])
            .ok_or(MnemosyneError::SizeOverflow {
                context: "cat axis sum",
            })?;
    }

    let mut out_dims = base_dims.to_vec();
    out_dims[axis] = total_axis;
    Ok(out_dims)
}

#[cfg(test)]
mod tests {
    use super::Tensor;
    use crate::dtype::DType;
    use crate::error::MnemosyneError;
    use crate::memory::{MemoryBudget, MemoryCategory, MemoryLedger};

    #[test]
    fn constructors_views_and_zero_copy_sharing() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
        let data: Vec<f32> = (0..24_u16).map(f32::from).collect();
        let t = Tensor::from_vec(data, [2, 3, 4], MemoryCategory::Activations, &ledger)
            .expect("create 2x3x4");

        assert_eq!(t.shape().dims(), &[2, 3, 4]);
        assert_eq!(t.strides().as_slice(), &[12, 4, 1]);
        assert_eq!(t.storage_offset(), 0);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(t.numel(), 24);
        assert!(t.is_contiguous());
        assert_eq!(t.storage_ref_count(), 1);
        assert_eq!(t.get_f32(&[1, 2, 3]).expect("get"), 23.0);

        let t_t = t.transpose(1, 2).expect("transpose");
        assert!(t.shares_storage_with(&t_t));
        assert_eq!(t.storage_ref_count(), 2);
        assert!(!t_t.is_contiguous());
        assert_eq!(t_t.get_f32(&[1, 3, 2]).expect("transposed get"), 23.0);

        // view() must reject incompatible non-contiguous shape without allocating.
        let err = t_t.view([2, 12]).expect_err("incompatible view");
        assert!(matches!(err, MnemosyneError::IncompatibleShape { .. }));
        assert_eq!(ledger.snapshot().expect("snap").total_bytes, 96);

        // reshape() materializes a fresh contiguous buffer.
        let reshaped = t_t.reshape([2, 12]).expect("reshape materializes");
        assert!(!t.shares_storage_with(&reshaped));
        assert!(reshaped.is_contiguous());
        assert_eq!(ledger.snapshot().expect("snap").total_bytes, 192);
        assert_eq!(
            reshaped.to_vec_f32().expect("logical"),
            t_t.to_vec_f32().expect("logical")
        );

        drop(t);
        drop(t_t);
        assert_eq!(ledger.snapshot().expect("snap").total_bytes, 96);
        drop(reshaped);
        assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
    }

    #[test]
    fn contiguous_is_noop_when_already_contiguous() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let t = Tensor::full([2, 2], 3.5, MemoryCategory::Weights, &ledger).expect("full");
        let n = t.narrow(0, 1, 1).expect("narrow");
        assert!(n.is_contiguous());
        let c = n.contiguous().expect("already contiguous");
        assert!(c.shares_storage_with(&t));
        assert_eq!(c.as_contiguous_f32_slice().expect("slice"), &[3.5, 3.5]);
    }

    #[test]
    fn writer_rolls_back_on_error_and_i32_tensor_works() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(1024));
        let err = Tensor::from_f32_writer([4, 4], MemoryCategory::Activations, &ledger, |_buf| {
            Err(MnemosyneError::InvalidParameter {
                name: "test",
                reason: "simulated kernel error".to_string(),
            })
        })
        .expect_err("writer error should propagate");
        assert!(matches!(err, MnemosyneError::InvalidParameter { .. }));
        assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);

        let ids = Tensor::from_vec_i32(vec![3, 1, 4, 1], [2, 2], MemoryCategory::Other, &ledger)
            .expect("i32 tensor");
        assert_eq!(ids.dtype(), DType::I32);
        assert_eq!(ids.get_i32(&[1, 0]).expect("get"), 4);
        assert_eq!(
            ids.transpose(0, 1).expect("t").to_vec_i32().expect("vec"),
            vec![3, 4, 1, 1]
        );
    }

    #[test]
    fn unsqueeze_squeeze_and_cat_preserve_layouts_and_data() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
        let a = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0],
            [2, 2],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("a");
        let u0 = a.unsqueeze(0).expect("u0");
        assert_eq!(u0.shape().dims(), &[1, 2, 2]);
        assert_eq!(u0.strides().as_slice(), &[4, 2, 1]);
        assert!(u0.shares_storage_with(&a));

        let u2 = a.unsqueeze(2).expect("u2");
        assert_eq!(u2.shape().dims(), &[2, 2, 1]);
        assert_eq!(u2.strides().as_slice(), &[2, 1, 1]);

        let sq = u0.squeeze(0).expect("sq");
        assert_eq!(sq.shape().dims(), &[2, 2]);
        assert_eq!(sq.to_vec_f32().expect("v"), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(matches!(
            a.squeeze(0),
            Err(MnemosyneError::IncompatibleShape { .. })
        ));

        // Non-contiguous cat on axis 1 alongside empty slice on axis 1.
        let b_t = Tensor::from_vec(
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            [3, 2],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("b")
        .transpose(0, 1)
        .expect("b_t");
        let empty =
            Tensor::zeros([2, 0], DType::F32, MemoryCategory::Activations, &ledger).expect("empty");
        let c =
            Tensor::cat(&[&a, &empty, &b_t], 1, MemoryCategory::Activations, &ledger).expect("cat");
        assert_eq!(c.shape().dims(), &[2, 5]);
        assert_eq!(
            c.to_vec_f32().expect("c_vec"),
            vec![1.0, 2.0, 10.0, 30.0, 50.0, 3.0, 4.0, 20.0, 40.0, 60.0]
        );
    }
}
