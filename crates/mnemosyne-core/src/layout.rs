//! Explicit tensor shapes, element strides, and memory layouts.

use std::fmt;

use crate::dtype::DType;
use crate::error::{MnemosyneError, Result};

/// Ordered list of dimension sizes describing a tensor's logical geometry.
///
/// An empty `Shape` (`[]`) denotes a 0-dimensional scalar with 1 element.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Creates a new `Shape` from dimension sizes.
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Self(dims.into())
    }

    /// Returns the number of dimensions (rank) of the tensor.
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Returns the dimension sizes as a slice.
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Computes total logical element count using checked multiplication.
    ///
    /// A rank-0 scalar (`[]`) has 1 element. Any shape containing a `0`
    /// dimension has `0` elements regardless of dimension ordering.
    pub fn checked_num_elements(&self) -> Result<usize> {
        if self.0.contains(&0) {
            return Ok(0);
        }
        self.0.iter().try_fold(1_usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or(MnemosyneError::SizeOverflow {
                context: "shape element count",
            })
        })
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self(value)
    }
}

impl From<&[usize]> for Shape {
    fn from(value: &[usize]) -> Self {
        Self(value.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(value: [usize; N]) -> Self {
        Self(value.to_vec())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

/// Element strides along each tensor dimension.
///
/// Strides are expressed in **elements** (not bytes) so layout geometry is
/// cleanly decoupled from element width until byte offset calculation.
/// Negative strides are deliberately excluded from the type system.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides(Vec<usize>);

impl Strides {
    /// Creates `Strides` from explicit element stride values.
    pub fn new(strides: impl Into<Vec<usize>>) -> Self {
        Self(strides.into())
    }

    /// Computes standard C-order (row-major) contiguous element strides for `shape`.
    ///
    /// Matches `PyTorch`'s zero-dimension stride convention where each axis update
    /// multiplies the running stride by `dim.max(1)` so e.g. `[2, 0, 4]` has
    /// strides `[4, 4, 1]` rather than `[0, 4, 1]`.
    pub fn row_major(shape: &Shape) -> Result<Self> {
        let dims = shape.dims();
        if dims.is_empty() {
            return Ok(Self(Vec::new()));
        }

        let mut strides = vec![0_usize; dims.len()];
        let mut running = 1_usize;
        for (idx, &dim) in dims.iter().enumerate().rev() {
            strides[idx] = running;
            // Only grow running stride when there are previous dimensions to multiply for.
            if idx > 0 {
                running = running
                    .checked_mul(dim.max(1))
                    .ok_or(MnemosyneError::SizeOverflow {
                        context: "row-major stride calculation",
                    })?;
            }
        }
        Ok(Self(strides))
    }

    /// Returns the element strides as a slice.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }
}

impl From<Vec<usize>> for Strides {
    fn from(value: Vec<usize>) -> Self {
        Self(value)
    }
}

impl<const N: usize> From<[usize; N]> for Strides {
    fn from(value: [usize; N]) -> Self {
        Self(value.to_vec())
    }
}

/// Complete physical and logical descriptor of a strided tensor buffer view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    dtype: DType,
    shape: Shape,
    strides: Strides,
    offset_elements: usize,
}

impl Layout {
    /// Creates a contiguous row-major layout starting at element offset `0`.
    pub fn contiguous(dtype: DType, shape: impl Into<Shape>) -> Result<Self> {
        let shape = shape.into();
        let strides = Strides::row_major(&shape)?;
        Self::from_parts(dtype, shape, strides, 0)
    }

    /// Creates a layout from explicit `dtype`, `shape`, `strides`, and `offset_elements`.
    ///
    /// Validates that `shape.rank() == strides.as_slice().len()` and verifies
    /// that element counts and storage spans do not overflow `usize`.
    pub fn from_parts(
        dtype: DType,
        shape: impl Into<Shape>,
        strides: impl Into<Strides>,
        offset_elements: usize,
    ) -> Result<Self> {
        let shape = shape.into();
        let strides = strides.into();
        if shape.rank() != strides.as_slice().len() {
            return Err(MnemosyneError::StrideLengthMismatch {
                dims: shape.rank(),
                strides: strides.as_slice().len(),
            });
        }

        let layout = Self {
            dtype,
            shape,
            strides,
            offset_elements,
        };
        // Eagerly verify arithmetic bounds so invalid layouts fail immediately.
        let _ = layout.num_elements()?;
        let _ = layout.required_storage_bytes()?;
        Ok(layout)
    }

    /// Returns the element data type.
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the tensor shape.
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the element strides.
    pub const fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Returns the starting element offset into the underlying storage buffer.
    pub const fn offset_elements(&self) -> usize {
        self.offset_elements
    }

    /// Returns the tensor rank (number of dimensions).
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Returns the logical element count.
    pub fn num_elements(&self) -> Result<usize> {
        self.shape.checked_num_elements()
    }

    /// Returns the logical byte size (`num_elements * dtype.size_bytes()`).
    ///
    /// For non-contiguous or sliced views, this is the size of the logical
    /// elements only; use [`Layout::required_storage_bytes`] for the backing
    /// buffer span required from index 0.
    pub fn size_bytes(&self) -> Result<usize> {
        let count = self.num_elements()?;
        count
            .checked_mul(self.dtype.size_bytes())
            .ok_or(MnemosyneError::SizeOverflow {
                context: "logical layout byte size",
            })
    }

    /// Computes the minimum backing buffer length in **elements** needed from
    /// index `0` to safely address every element in this layout.
    ///
    /// Returns `0` for empty tensors (`num_elements == 0`), while still
    /// validating that `offset_elements * dtype.size_bytes()` does not overflow.
    pub fn required_storage_elements(&self) -> Result<usize> {
        let num_elements = self.num_elements()?;
        if num_elements == 0 {
            self.offset_elements
                .checked_mul(self.dtype.size_bytes())
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "empty layout offset byte span",
                })?;
            return Ok(0);
        }

        let mut max_element_index = self.offset_elements;
        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides.as_slice()) {
            // Checked because `num_elements > 0` guarantees `dim >= 1`.
            let dim_span = (dim - 1)
                .checked_mul(stride)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "layout dimension span",
                })?;
            max_element_index =
                max_element_index
                    .checked_add(dim_span)
                    .ok_or(MnemosyneError::SizeOverflow {
                        context: "layout maximum element index",
                    })?;
        }

        max_element_index
            .checked_add(1)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "layout required elements",
            })
    }

    /// Computes the minimum backing buffer size in bytes needed to safely
    /// address every element in this layout (including `offset_elements`).
    pub fn required_storage_bytes(&self) -> Result<usize> {
        let required_elements = self.required_storage_elements()?;
        required_elements
            .checked_mul(self.dtype.size_bytes())
            .ok_or(MnemosyneError::SizeOverflow {
                context: "layout required storage bytes",
            })
    }

    /// Returns `true` if elements are laid out densely in row-major order.
    ///
    /// Follows standard strided tensor semantics: size-1 dimensions impose no
    /// stride constraint, and empty tensors (containing a 0-length dimension)
    /// are trivially contiguous.
    pub fn is_contiguous(&self) -> bool {
        let dims = self.shape.dims();
        if dims.contains(&0) {
            return true;
        }

        let mut expected_stride = 1_usize;
        for (&dim, &stride) in dims.iter().zip(self.strides.as_slice()).rev() {
            if dim == 1 {
                continue;
            }
            if stride != expected_stride {
                return false;
            }
            let Some(next) = expected_stride.checked_mul(dim) else {
                return false;
            };
            expected_stride = next;
        }
        true
    }

    /// Computes the flat element offset into backing storage for `indices`.
    pub fn element_offset(&self, indices: &[usize]) -> Result<usize> {
        let dims = self.shape.dims();
        if indices.len() != dims.len() {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: dims.len(),
                actual: indices.len(),
            });
        }

        let mut offset = self.offset_elements;
        for ((&idx, &dim), &stride) in indices.iter().zip(dims).zip(self.strides.as_slice()) {
            if idx >= dim {
                return Err(MnemosyneError::IndexOutOfBounds {
                    index: indices.to_vec(),
                    shape: dims.to_vec(),
                });
            }
            let term = idx
                .checked_mul(stride)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "element offset term",
                })?;
            offset = offset
                .checked_add(term)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "element offset sum",
                })?;
        }
        Ok(offset)
    }

    /// Computes the byte offset into backing storage for `indices`.
    pub fn byte_offset(&self, indices: &[usize]) -> Result<usize> {
        let elem_offset = self.element_offset(indices)?;
        elem_offset
            .checked_mul(self.dtype.size_bytes())
            .ok_or(MnemosyneError::SizeOverflow {
                context: "byte offset",
            })
    }

    /// Returns a zero-copy transposed layout swapping `dim0` and `dim1`.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let rank = self.rank();
        if dim0 >= rank {
            return Err(MnemosyneError::AxisOutOfBounds { axis: dim0, rank });
        }
        if dim1 >= rank {
            return Err(MnemosyneError::AxisOutOfBounds { axis: dim1, rank });
        }

        let mut new_dims = self.shape.dims().to_vec();
        let mut new_strides = self.strides.as_slice().to_vec();
        new_dims.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            Strides::new(new_strides),
            self.offset_elements,
        )
    }

    /// Returns a zero-copy permuted layout reordering dimensions according to `axes`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if axes.len() != rank {
            return Err(MnemosyneError::InvalidPermutation {
                permutation: axes.to_vec(),
                rank,
            });
        }

        let mut seen = vec![false; rank];
        let old_dims = self.shape.dims();
        let old_strides = self.strides.as_slice();
        let mut new_dims = Vec::with_capacity(rank);
        let mut new_strides = Vec::with_capacity(rank);

        for &axis in axes {
            if axis >= rank || seen[axis] {
                return Err(MnemosyneError::InvalidPermutation {
                    permutation: axes.to_vec(),
                    rank,
                });
            }
            seen[axis] = true;
            new_dims.push(old_dims[axis]);
            new_strides.push(old_strides[axis]);
        }

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            Strides::new(new_strides),
            self.offset_elements,
        )
    }

    /// Returns a zero-copy narrowed layout taking `[start..start + len]` along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Self> {
        let rank = self.rank();
        if axis >= rank {
            return Err(MnemosyneError::AxisOutOfBounds { axis, rank });
        }
        let dim_size = self.shape.dims()[axis];
        let end = start.checked_add(len).ok_or(MnemosyneError::SizeOverflow {
            context: "narrow end index",
        })?;
        if end > dim_size {
            return Err(MnemosyneError::InvalidSlice {
                axis,
                start,
                len,
                step: 1,
                dim_size,
            });
        }

        let delta = start.checked_mul(self.strides.as_slice()[axis]).ok_or(
            MnemosyneError::SizeOverflow {
                context: "narrow offset delta",
            },
        )?;
        let new_offset =
            self.offset_elements
                .checked_add(delta)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "narrow storage offset",
                })?;

        let mut new_dims = self.shape.dims().to_vec();
        new_dims[axis] = len;

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            self.strides.clone(),
            new_offset,
        )
    }

    /// Returns a zero-copy strided slice along `axis` over `start..end` with positive `step`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let rank = self.rank();
        if axis >= rank {
            return Err(MnemosyneError::AxisOutOfBounds { axis, rank });
        }
        let dim_size = self.shape.dims()[axis];
        if step == 0 || start > end || end > dim_size {
            return Err(MnemosyneError::InvalidSlice {
                axis,
                start,
                len: end.saturating_sub(start),
                step,
                dim_size,
            });
        }

        let new_len = if start == end {
            0
        } else {
            (end - start).div_ceil(step)
        };

        let delta = start.checked_mul(self.strides.as_slice()[axis]).ok_or(
            MnemosyneError::SizeOverflow {
                context: "slice offset delta",
            },
        )?;
        let new_offset =
            self.offset_elements
                .checked_add(delta)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "slice storage offset",
                })?;

        let new_axis_stride = self.strides.as_slice()[axis].checked_mul(step).ok_or(
            MnemosyneError::SizeOverflow {
                context: "slice axis stride",
            },
        )?;

        let mut new_dims = self.shape.dims().to_vec();
        let mut new_strides = self.strides.as_slice().to_vec();
        new_dims[axis] = new_len;
        new_strides[axis] = new_axis_stride;

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            Strides::new(new_strides),
            new_offset,
        )
    }

    /// Computes a zero-copy reshaped view if `new_shape` is compatible with the
    /// existing strided layout, matching `PyTorch`'s `view` semantics.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        let old_numel = self.num_elements()?;
        let new_numel = new_shape.checked_num_elements()?;
        if old_numel != new_numel {
            return Err(MnemosyneError::IncompatibleShape {
                from: self.shape.dims().to_vec(),
                to: new_shape.dims().to_vec(),
                reason: format!("element count mismatch ({old_numel} != {new_numel})"),
            });
        }

        if old_numel == 0 || self.is_contiguous() {
            let strides = Strides::row_major(&new_shape)?;
            return Self::from_parts(self.dtype, new_shape, strides, self.offset_elements);
        }

        let new_strides = compute_view_strides(&self.shape, &self.strides, &new_shape)?;
        Self::from_parts(self.dtype, new_shape, new_strides, self.offset_elements)
    }

    /// Returns a zero-copy layout with a size-1 dimension inserted at `dim`.
    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        let rank = self.rank();
        if dim > rank {
            return Err(MnemosyneError::AxisOutOfBounds {
                axis: dim,
                rank: rank + 1,
            });
        }

        let old_dims = self.shape.dims();
        let old_strides = self.strides.as_slice();
        let inserted_stride = if dim == rank {
            1
        } else {
            old_dims[dim].saturating_mul(old_strides[dim])
        };

        let mut new_dims = Vec::with_capacity(rank + 1);
        new_dims.extend_from_slice(&old_dims[..dim]);
        new_dims.push(1);
        new_dims.extend_from_slice(&old_dims[dim..]);

        let mut new_strides = Vec::with_capacity(rank + 1);
        new_strides.extend_from_slice(&old_strides[..dim]);
        new_strides.push(inserted_stride);
        new_strides.extend_from_slice(&old_strides[dim..]);

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            Strides::new(new_strides),
            self.offset_elements,
        )
    }

    /// Returns a zero-copy layout with the size-1 dimension at `dim` removed.
    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        let rank = self.rank();
        if dim >= rank {
            return Err(MnemosyneError::AxisOutOfBounds { axis: dim, rank });
        }
        let old_dims = self.shape.dims();
        if old_dims[dim] != 1 {
            return Err(MnemosyneError::IncompatibleShape {
                from: old_dims.to_vec(),
                to: old_dims.to_vec(),
                reason: format!("cannot squeeze axis {dim} with size {} != 1", old_dims[dim]),
            });
        }

        let old_strides = self.strides.as_slice();
        let mut new_dims = Vec::with_capacity(rank - 1);
        new_dims.extend_from_slice(&old_dims[..dim]);
        new_dims.extend_from_slice(&old_dims[dim + 1..]);

        let mut new_strides = Vec::with_capacity(rank - 1);
        new_strides.extend_from_slice(&old_strides[..dim]);
        new_strides.extend_from_slice(&old_strides[dim + 1..]);

        Self::from_parts(
            self.dtype,
            Shape::new(new_dims),
            Strides::new(new_strides),
            self.offset_elements,
        )
    }

    /// Computes element strides of length `target_shape.rank()` for reading
    /// `self` under right-aligned broadcasting rules.
    ///
    /// Leading padded dimensions and singleton dimensions (`in_dim == 1` when
    /// `out_dim != 1`) receive stride `0`, enabling zero-expansion broadcast reads.
    pub fn broadcast_strides_for(&self, target_shape: &Shape) -> Result<Strides> {
        let in_dims = self.shape.dims();
        let in_strides = self.strides.as_slice();
        let out_dims = target_shape.dims();

        if in_dims.len() > out_dims.len() {
            return Err(MnemosyneError::IncompatibleShape {
                from: in_dims.to_vec(),
                to: out_dims.to_vec(),
                reason: format!(
                    "cannot broadcast rank-{} tensor to lower rank-{}",
                    in_dims.len(),
                    out_dims.len()
                ),
            });
        }

        let pad = out_dims.len() - in_dims.len();
        let mut out_strides = vec![0_usize; out_dims.len()];
        for (i, &in_dim) in in_dims.iter().enumerate() {
            let out_dim = out_dims[pad + i];
            if in_dim == out_dim {
                // Keep stride (if out_dim == 1, stride 0 or original stride both read offset 0;
                // preserving original stride keeps Layout invariants clean, and when in_dim == 0,
                // out_dim == 0 so no element is ever read).
                out_strides[pad + i] = if out_dim == 1 { 0 } else { in_strides[i] };
            } else if in_dim == 1 {
                out_strides[pad + i] = 0;
            } else {
                return Err(MnemosyneError::IncompatibleShape {
                    from: in_dims.to_vec(),
                    to: out_dims.to_vec(),
                    reason: format!(
                        "dimension mismatch at axis {}: {} cannot broadcast to {}",
                        pad + i,
                        in_dim,
                        out_dim
                    ),
                });
            }
        }

        Ok(Strides::new(out_strides))
    }
}

/// Computes the right-aligned `NumPy`/`PyTorch`-compatible broadcast shape of
/// `lhs` and `rhs`.
///
/// Zero-sized dimensions broadcast with singleton `1` dimensions to produce `0`
/// (never `max(a, b)`), and rank-0 scalars broadcast cleanly with any shape.
pub fn broadcast_shapes(lhs: &Shape, rhs: &Shape) -> Result<Shape> {
    let a = lhs.dims();
    let b = rhs.dims();
    let out_rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(out_rank);

    for idx in 0..out_rank {
        let da = if idx < out_rank - a.len() {
            1
        } else {
            a[idx - (out_rank - a.len())]
        };
        let db = if idx < out_rank - b.len() {
            1
        } else {
            b[idx - (out_rank - b.len())]
        };
        let dim = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(MnemosyneError::IncompatibleShape {
                from: a.to_vec(),
                to: b.to_vec(),
                reason: format!("cannot broadcast dimensions {da} and {db} at axis {idx}"),
            });
        };
        out.push(dim);
    }

    let shape = Shape::new(out);
    let _ = shape.checked_num_elements()?;
    let _ = Strides::row_major(&shape)?;
    Ok(shape)
}

#[derive(Debug, Clone)]
enum CoordBuf {
    Inline([usize; 8]),
    Heap(Vec<usize>),
}

impl CoordBuf {
    fn as_mut_slice(&mut self, rank: usize) -> &mut [usize] {
        match self {
            Self::Inline(arr) => &mut arr[..rank],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// Reusable, stack-backed (for rank `<= 8`) row-major coordinate odometer for
/// allocation-free strided tensor iteration in hot loops.
#[derive(Debug, Clone)]
pub struct LayoutOdometer {
    rank: usize,
    coords: CoordBuf,
}

impl LayoutOdometer {
    /// Creates an odometer initialized to all zeros for `rank` dimensions.
    ///
    /// Performs zero heap allocations when `rank <= 8`.
    pub fn new(rank: usize) -> Self {
        let coords = if rank <= 8 {
            CoordBuf::Inline([0_usize; 8])
        } else {
            CoordBuf::Heap(vec![0_usize; rank])
        };
        Self { rank, coords }
    }

    /// Resets all coordinates back to `0`.
    pub fn reset(&mut self) {
        self.coords.as_mut_slice(self.rank).fill(0);
    }

    /// Advances one strided offset in row-major order, returning `false` once
    /// all elements have been visited.
    ///
    /// Callers must ensure `dims` has length `self.rank`, `strides` has length
    /// `self.rank`, and all `dims[i] >= 1` (i.e., `numel > 0`).
    #[inline]
    pub fn advance(&mut self, dims: &[usize], strides: &[usize], offset: &mut usize) -> bool {
        let coords = self.coords.as_mut_slice(self.rank);
        for axis in (0..self.rank).rev() {
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                *offset += strides[axis];
                return true;
            }
            *offset -= (dims[axis] - 1) * strides[axis];
            coords[axis] = 0;
        }
        false
    }

    /// Advances two aligned strided offsets in lockstep (e.g., for binary
    /// broadcast operators), returning `false` after the final coordinate.
    #[inline]
    pub fn advance_pair(
        &mut self,
        dims: &[usize],
        strides_a: &[usize],
        off_a: &mut usize,
        strides_b: &[usize],
        off_b: &mut usize,
    ) -> bool {
        let coords = self.coords.as_mut_slice(self.rank);
        for axis in (0..self.rank).rev() {
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                *off_a += strides_a[axis];
                *off_b += strides_b[axis];
                return true;
            }
            *off_a -= (dims[axis] - 1) * strides_a[axis];
            *off_b -= (dims[axis] - 1) * strides_b[axis];
            coords[axis] = 0;
        }
        false
    }
}

/// Computes strides for a zero-copy `view` over a non-empty, non-contiguous layout.
///
/// Adjacent non-unit source dimensions `(d, s)` are merged from right to left
/// into maximal contiguous chunks `(size, base_stride)` whenever
/// `prev_stride == curr_size * curr_stride`. Target dimensions are then matched
/// right-to-left against these chunks without crossing non-contiguous boundaries.
fn compute_view_strides(
    old_shape: &Shape,
    old_strides: &Strides,
    new_shape: &Shape,
) -> Result<Strides> {
    let old_dims = old_shape.dims();
    let old_st = old_strides.as_slice();

    // Collect merged chunks in right-to-left order: (chunk_size, chunk_base_stride).
    let mut chunks_rtl: Vec<(usize, usize)> = Vec::new();
    for (&dim, &stride) in old_dims.iter().zip(old_st).rev() {
        if dim == 1 {
            continue;
        }
        if let Some((last_size, last_stride)) = chunks_rtl.last_mut() {
            let expected_next_stride =
                last_size
                    .checked_mul(*last_stride)
                    .ok_or(MnemosyneError::SizeOverflow {
                        context: "view chunk stride product",
                    })?;
            if stride == expected_next_stride {
                *last_size = last_size
                    .checked_mul(dim)
                    .ok_or(MnemosyneError::SizeOverflow {
                        context: "view chunk size product",
                    })?;
                continue;
            }
        }
        chunks_rtl.push((dim, stride));
    }

    let new_dims = new_shape.dims();
    let mut new_strides = vec![0_usize; new_dims.len()];
    let mut chunk_idx = 0_usize;
    let (mut chunk_rem, mut curr_stride) = chunks_rtl.first().copied().unwrap_or((1, 1));

    for (pos, &nd) in new_dims.iter().enumerate().rev() {
        if nd == 1 {
            new_strides[pos] = curr_stride;
            continue;
        }

        if chunk_rem == 1 {
            chunk_idx += 1;
            let Some(&(next_size, next_stride)) = chunks_rtl.get(chunk_idx) else {
                return Err(MnemosyneError::IncompatibleShape {
                    from: old_dims.to_vec(),
                    to: new_dims.to_vec(),
                    reason: "target shape exhausted compatible stride chunks".to_string(),
                });
            };
            chunk_rem = next_size;
            curr_stride = next_stride;
        }

        if chunk_rem % nd != 0 {
            return Err(MnemosyneError::IncompatibleShape {
                from: old_dims.to_vec(),
                to: new_dims.to_vec(),
                reason: "target dimension spans across non-contiguous stride boundary".to_string(),
            });
        }

        new_strides[pos] = curr_stride;
        chunk_rem /= nd;
        curr_stride = curr_stride
            .checked_mul(nd)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "view target stride product",
            })?;
    }

    Ok(Strides::new(new_strides))
}

#[cfg(test)]
mod tests {
    use super::{Layout, LayoutOdometer, Shape, Strides, broadcast_shapes};
    use crate::dtype::DType;
    use crate::error::MnemosyneError;

    #[test]
    fn scalar_and_empty_layouts() {
        let scalar = Layout::contiguous(DType::F32, []).expect("scalar layout should succeed");
        assert_eq!(scalar.rank(), 0);
        assert_eq!(scalar.num_elements().expect("elements"), 1);
        assert_eq!(scalar.size_bytes().expect("bytes"), 4);
        assert_eq!(scalar.required_storage_bytes().expect("storage"), 4);
        assert!(scalar.is_contiguous());
        assert_eq!(scalar.element_offset(&[]).expect("offset"), 0);
        assert_eq!(scalar.byte_offset(&[]).expect("byte offset"), 0);

        let empty = Layout::contiguous(DType::F16, [2, 0, 4]).expect("empty layout");
        assert_eq!(empty.num_elements().expect("elements"), 0);
        assert_eq!(empty.strides().as_slice(), &[4, 4, 1]);
        assert_eq!(empty.size_bytes().expect("bytes"), 0);
        assert_eq!(empty.required_storage_bytes().expect("storage"), 0);
        assert!(empty.is_contiguous());

        // Zero-element shape overflow check must be order-independent.
        let symmetric_empty = Shape::from([usize::MAX, 2, 0]);
        assert_eq!(symmetric_empty.checked_num_elements().expect("zero"), 0);
    }

    #[test]
    fn contiguous_row_major_strides_and_offsets() {
        let layout = Layout::contiguous(DType::F32, [2, 3, 4]).expect("3D layout");
        assert_eq!(layout.strides().as_slice(), &[12, 4, 1]);
        assert!(layout.is_contiguous());
        assert_eq!(layout.num_elements().expect("elements"), 24);
        assert_eq!(layout.size_bytes().expect("bytes"), 96);
        assert_eq!(layout.required_storage_bytes().expect("storage"), 96);

        assert_eq!(layout.element_offset(&[1, 2, 3]).expect("offset"), 23);
        assert_eq!(layout.byte_offset(&[1, 2, 3]).expect("byte offset"), 92);
    }

    #[test]
    fn transpose_and_permute_produce_non_contiguous_views() {
        let layout = Layout::contiguous(DType::BF16, [2, 8, 16, 64]).expect("kv cache layout");
        let transposed = layout.transpose(1, 2).expect("transpose heads and seq");
        assert_eq!(transposed.shape().dims(), &[2, 16, 8, 64]);
        assert_eq!(transposed.strides().as_slice(), &[8192, 64, 1024, 1]);
        assert!(!transposed.is_contiguous());
        assert_eq!(
            layout.byte_offset(&[1, 3, 5, 7]).expect("orig"),
            transposed.byte_offset(&[1, 5, 3, 7]).expect("transposed")
        );

        let permuted = layout.permute(&[0, 2, 1, 3]).expect("permute");
        assert_eq!(permuted, transposed);
        assert!(matches!(
            layout.permute(&[0, 1, 1, 3]),
            Err(MnemosyneError::InvalidPermutation { .. })
        ));
    }

    #[test]
    fn narrow_slice_and_view_semantics() {
        let layout = Layout::contiguous(DType::F32, [2, 3, 4]).expect("2x3x4");
        let narrowed = layout.narrow(0, 1, 1).expect("narrow");
        assert_eq!(narrowed.offset_elements(), 12);
        assert!(narrowed.is_contiguous());
        let viewed = narrowed.view([3, 4]).expect("view [3, 4]");
        assert_eq!(viewed.offset_elements(), 12);
        assert_eq!(viewed.strides().as_slice(), &[4, 1]);

        let sliced = layout.slice(2, 0, 4, 2).expect("step 2");
        assert_eq!(sliced.shape().dims(), &[2, 3, 2]);
        assert_eq!(sliced.strides().as_slice(), &[12, 4, 2]);
        assert!(!sliced.is_contiguous());
        let sv = sliced.view([6, 2]).expect("compatible non-contiguous view");
        assert_eq!(sv.strides().as_slice(), &[4, 2]);

        let mt = layout.transpose(1, 2).expect("transpose");
        assert!(matches!(
            mt.view([2, 12]),
            Err(MnemosyneError::IncompatibleShape { .. })
        ));
        assert_eq!(
            mt.view([2, 4, 1, 3])
                .expect("view with 1")
                .strides()
                .as_slice(),
            &[12, 1, 12, 4]
        );
        assert_eq!(
            mt.view([2, 4, 3, 1])
                .expect("view trailing 1")
                .strides()
                .as_slice(),
            &[12, 1, 4, 4]
        );
    }

    #[test]
    fn unit_dimension_does_not_break_contiguity() {
        let layout = Layout::from_parts(DType::F32, [2, 1, 4], [4, 99, 1], 0)
            .expect("unit dim with arbitrary stride");
        assert!(layout.is_contiguous());
    }

    #[test]
    fn sliced_offset_layout_accounts_for_storage_span() {
        let layout = Layout::from_parts(DType::F32, [2, 2], [4, 1], 2).expect("strided slice");
        assert!(!layout.is_contiguous());
        assert_eq!(layout.size_bytes().expect("logical bytes"), 16);
        // Max element index = 2 + (1*4 + 1*1) = 7 -> 8 elements -> 32 bytes.
        assert_eq!(layout.required_storage_bytes().expect("span bytes"), 32);
    }

    #[test]
    fn rejects_overflow_and_bounds_errors() {
        let overflow = Layout::contiguous(DType::F32, [usize::MAX, 2]);
        assert!(matches!(overflow, Err(MnemosyneError::SizeOverflow { .. })));

        let empty_offset_overflow = Layout::from_parts(DType::F32, [0], [1], usize::MAX);
        assert!(matches!(
            empty_offset_overflow,
            Err(MnemosyneError::SizeOverflow { .. })
        ));

        let mismatch = Layout::from_parts(DType::F32, Shape::from([2, 3]), Strides::from([3]), 0);
        assert_eq!(
            mismatch,
            Err(MnemosyneError::StrideLengthMismatch {
                dims: 2,
                strides: 1
            })
        );

        let layout = Layout::contiguous(DType::F32, [2, 3]).expect("2x3");
        assert!(matches!(
            layout.element_offset(&[2, 0]),
            Err(MnemosyneError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            layout.transpose(0, 2),
            Err(MnemosyneError::AxisOutOfBounds { axis: 2, rank: 2 })
        ));
        assert!(matches!(
            layout.slice(0, 0, 2, 0),
            Err(MnemosyneError::InvalidSlice { .. })
        ));
    }

    #[test]
    fn broadcast_shapes_and_strides_handle_zero_singleton_and_scalar() {
        assert_eq!(
            broadcast_shapes(&Shape::from([0]), &Shape::from([1])).expect("0 vs 1"),
            Shape::from([0])
        );
        assert_eq!(
            broadcast_shapes(&Shape::from([1]), &Shape::from([0])).expect("1 vs 0"),
            Shape::from([0])
        );
        assert_eq!(
            broadcast_shapes(&Shape::from([2, 0, 4]), &Shape::from([1, 1, 4]))
                .expect("2x0x4 vs 1x1x4"),
            Shape::from([2, 0, 4])
        );
        assert_eq!(
            broadcast_shapes(&Shape::from([]), &Shape::from([2, 3])).expect("scalar"),
            Shape::from([2, 3])
        );
        assert_eq!(
            broadcast_shapes(&Shape::from([2, 1, 3]), &Shape::from([3])).expect("right-aligned"),
            Shape::from([2, 1, 3])
        );
        assert!(matches!(
            broadcast_shapes(&Shape::from([2, 3]), &Shape::from([2, 4])),
            Err(MnemosyneError::IncompatibleShape { .. })
        ));

        let lhs = Layout::contiguous(DType::F32, [2, 1, 3]).expect("lhs");
        let target = Shape::from([2, 4, 3]);
        assert_eq!(
            lhs.broadcast_strides_for(&target)
                .expect("broadcast strides")
                .as_slice(),
            &[3, 0, 1]
        );

        let mut odom = LayoutOdometer::new(2);
        let mut off = 5_usize;
        let mut visited = vec![off];
        while odom.advance(&[2, 2], &[4, 2], &mut off) {
            visited.push(off);
        }
        assert_eq!(visited, vec![5, 7, 9, 11]);
    }
}
