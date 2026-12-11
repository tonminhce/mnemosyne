//! Pre-allocated contiguous Key-Value cache tracked in `MemoryLedger`.

use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
    Tensor,
};
use mnemosyne_cpu::{ScratchWorkspace, axpy_f32, dot_f32};

use crate::config::TransformerConfig;

/// Per-layer pre-allocated K/V buffers in `[n_kv_heads, max_seq_len, head_dim]`
/// row-major layout so each head's historical key and value vectors sit
/// contiguously in DRAM for unit-stride SIMD `dot_f32` / `axpy_f32`.
#[derive(Debug)]
pub struct LayerKvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    seq_len: usize,
    reservation: MemoryReservation,
}

impl LayerKvCache {
    /// Allocates fixed capacity for `[n_kv_heads, max_seq_len, head_dim]` K and V
    /// buffers backed by `MemoryCategory::KvCache` in `ledger`.
    pub fn new(
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let per_buf_elems = n_kv_heads
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or(MnemosyneError::SizeOverflow {
                context: "LayerKvCache element count",
            })?;
        let total_elems = per_buf_elems
            .checked_mul(2)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "LayerKvCache K+V elements",
            })?;
        let bytes = total_elems.checked_mul(std::mem::size_of::<f32>()).ok_or(
            MnemosyneError::SizeOverflow {
                context: "LayerKvCache bytes",
            },
        )?;

        let reservation = ledger.try_reserve(MemoryCategory::KvCache, bytes)?;
        let mut k = Vec::new();
        let mut v = Vec::new();
        k.try_reserve_exact(per_buf_elems)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: bytes / 2,
                context: "LayerKvCache K buffer",
            })?;
        v.try_reserve_exact(per_buf_elems)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: bytes / 2,
                context: "LayerKvCache V buffer",
            })?;
        k.resize(per_buf_elems, 0.0);
        v.resize(per_buf_elems, 0.0);

        Ok(Self {
            k,
            v,
            n_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
            reservation,
        })
    }

    /// Number of tokens currently populated (`0..=max_seq_len`).
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum sequence capacity in tokens.
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Total reserved KV cache bytes held by this layer.
    pub const fn reserved_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }

    /// Resets the logical sequence cursor to `0` without releasing allocated capacity.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Appends `k_new` and `v_new` of shape `[1, n_kv_heads, new_len, head_dim]`
    /// and returns the previous sequence length (`past_len`).
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<usize> {
        for (t, name) in [(k_new, "k_new"), (v_new, "v_new")] {
            if t.device() != Device::Cpu {
                return Err(MnemosyneError::UnsupportedDevice {
                    device: t.device(),
                    reason: "LayerKvCache::append requires Device::Cpu",
                });
            }
            if t.dtype() != DType::F32 {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "kv_cache_append",
                });
            }
            let d = t.shape().dims();
            if d.len() != 4 || d[0] != 1 || d[1] != self.n_kv_heads || d[3] != self.head_dim {
                return Err(MnemosyneError::IncompatibleShape {
                    from: d.to_vec(),
                    to: vec![
                        1,
                        self.n_kv_heads,
                        d.get(2).copied().unwrap_or(0),
                        self.head_dim,
                    ],
                    reason: format!(
                        "{name} must have shape [1, {}, new_len, {}]",
                        self.n_kv_heads, self.head_dim
                    ),
                });
            }
        }
        let new_len = k_new.shape().dims()[2];
        if v_new.shape().dims()[2] != new_len {
            return Err(MnemosyneError::IncompatibleShape {
                from: k_new.shape().dims().to_vec(),
                to: v_new.shape().dims().to_vec(),
                reason: "k_new and v_new sequence lengths differ".to_string(),
            });
        }
        let end_len = self
            .seq_len
            .checked_add(new_len)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "kv cache seq_len",
            })?;
        if end_len > self.max_seq_len {
            return Err(MnemosyneError::InvalidParameter {
                name: "max_seq_len",
                reason: format!(
                    "KV cache capacity exceeded: need {end_len} tokens > max_seq_len {}",
                    self.max_seq_len
                ),
            });
        }

        let past_len = self.seq_len;
        if new_len == 0 {
            return Ok(past_len);
        }

        let k_src = k_new.storage().as_cpu()?.as_f32_slice()?;
        let v_src = v_new.storage().as_cpu()?.as_f32_slice()?;
        let head_cap = self.max_seq_len * self.head_dim;

        if k_new.is_contiguous() && v_new.is_contiguous() {
            let k_off = k_new.storage_offset();
            let v_off = v_new.storage_offset();
            let head_chunk = new_len * self.head_dim;
            let dst_off = past_len * self.head_dim;
            for h in 0..self.n_kv_heads {
                let s0 = h * head_chunk;
                let d0 = h * head_cap + dst_off;
                self.k[d0..d0 + head_chunk]
                    .copy_from_slice(&k_src[k_off + s0..k_off + s0 + head_chunk]);
                self.v[d0..d0 + head_chunk]
                    .copy_from_slice(&v_src[v_off + s0..v_off + s0 + head_chunk]);
            }
        } else {
            let ks = k_new.strides().as_slice();
            let vs = v_new.strides().as_slice();
            let ko = k_new.storage_offset();
            let vo = v_new.storage_offset();
            for h in 0..self.n_kv_heads {
                for s in 0..new_len {
                    let dst_base = h * head_cap + (past_len + s) * self.head_dim;
                    for d in 0..self.head_dim {
                        self.k[dst_base + d] = k_src[ko + h * ks[1] + s * ks[2] + d * ks[3]];
                        self.v[dst_base + d] = v_src[vo + h * vs[1] + s * vs[2] + d * vs[3]];
                    }
                }
            }
        }

        self.seq_len = end_len;
        Ok(past_len)
    }

    /// Executes causal GQA scaled dot-product attention directly against the cached
    /// `[0..self.seq_len]` K and V slices using `dot_f32` / `axpy_f32` SIMD primitives
    /// and a reusable `ScratchWorkspace`, avoiding KV head expansion.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn sdpa_with_scratch(
        &self,
        q: &Tensor,
        past_len: usize,
        scale: Option<f32>,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        if q.device() != Device::Cpu {
            return Err(MnemosyneError::UnsupportedDevice {
                device: q.device(),
                reason: "LayerKvCache::sdpa requires Device::Cpu",
            });
        }
        if q.dtype() != DType::F32 {
            return Err(MnemosyneError::UnsupportedDType {
                dtype: q.dtype(),
                operation: "kv_cache_sdpa",
            });
        }
        let qd = q.shape().dims();
        if qd.len() != 4 || qd[0] != 1 || qd[3] != self.head_dim {
            return Err(MnemosyneError::IncompatibleShape {
                from: qd.to_vec(),
                to: vec![
                    1,
                    qd.get(1).copied().unwrap_or(0),
                    qd.get(2).copied().unwrap_or(0),
                    self.head_dim,
                ],
                reason: "sdpa Q must have shape [1, n_q_heads, q_len, head_dim]".to_string(),
            });
        }
        let n_q_heads = qd[1];
        let q_len = qd[2];
        if n_q_heads == 0 || n_q_heads % self.n_kv_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "n_q_heads",
                reason: format!(
                    "n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({})",
                    self.n_kv_heads
                ),
            });
        }

        let total_kv = self.seq_len;
        let attn_scale = scale.unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt());
        let n_rep = n_q_heads / self.n_kv_heads;
        let q_contig = q.contiguous()?;
        let q_data = q_contig.as_contiguous_f32_slice()?;
        let scores = scratch.as_mut_slice(total_kv)?;
        let head_cap = self.max_seq_len * self.head_dim;

        Tensor::from_f32_writer(
            Shape::from([1, n_q_heads, q_len, self.head_dim]),
            category,
            ledger,
            |out| {
                if out.is_empty() {
                    return Ok(());
                }
                if total_kv == 0 {
                    out.fill(f32::NAN);
                    return Ok(());
                }

                for q_h in 0..n_q_heads {
                    let kv_h = q_h / n_rep;
                    let kv_head_base = kv_h * head_cap;
                    for q_pos in 0..q_len {
                        let q_vec_off = (q_h * q_len + q_pos) * self.head_dim;
                        let q_vec = &q_data[q_vec_off..q_vec_off + self.head_dim];
                        let valid_keys = past_len
                            .saturating_add(q_pos)
                            .saturating_add(1)
                            .min(total_kv);

                        let mut max_score = f32::NEG_INFINITY;
                        let mut has_nan = false;
                        for (k_pos, slot) in scores[..valid_keys].iter_mut().enumerate() {
                            let k_off = kv_head_base + k_pos * self.head_dim;
                            let s =
                                dot_f32(q_vec, &self.k[k_off..k_off + self.head_dim]) * attn_scale;
                            *slot = s;
                            if s.is_nan() {
                                has_nan = true;
                            } else if s > max_score {
                                max_score = s;
                            }
                        }

                        let out_off = (q_h * q_len + q_pos) * self.head_dim;
                        let out_row = &mut out[out_off..out_off + self.head_dim];
                        if has_nan || max_score == f32::INFINITY {
                            out_row.fill(f32::NAN);
                            continue;
                        }
                        if max_score == f32::NEG_INFINITY {
                            out_row.fill(0.0);
                            continue;
                        }

                        let mut exp_sum = 0.0_f32;
                        for slot in &mut scores[..valid_keys] {
                            let e = (*slot - max_score).exp();
                            *slot = e;
                            exp_sum += e;
                        }
                        let inv_sum = 1.0_f32 / exp_sum;
                        out_row.fill(0.0);

                        for (k_pos, &weight) in scores[..valid_keys].iter().enumerate() {
                            let prob = weight * inv_sum;
                            if prob == 0.0 {
                                continue;
                            }
                            let v_off = kv_head_base + k_pos * self.head_dim;
                            axpy_f32(prob, &self.v[v_off..v_off + self.head_dim], out_row);
                        }
                    }
                }

                Ok(())
            },
        )
    }
}

/// Multi-layer Key-Value cache owned by a Transformer decoding session.
#[derive(Debug)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
}

impl KvCache {
    /// Pre-allocates KV cache storage for all `config.num_hidden_layers` layers up to `max_seq_len`.
    pub fn new(
        config: &TransformerConfig,
        max_seq_len: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        config.validate()?;
        if max_seq_len == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "max_seq_len",
                reason: "KvCache max_seq_len must be > 0".to_string(),
            });
        }
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            layers.push(LayerKvCache::new(
                config.num_key_value_heads,
                max_seq_len,
                config.head_dim,
                ledger,
            )?);
        }
        Ok(Self { layers })
    }

    /// Number of Transformer layers.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Current populated sequence length across layers.
    pub fn current_len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::seq_len)
    }

    /// Configured maximum sequence capacity in tokens.
    pub fn max_seq_len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::max_seq_len)
    }

    /// Sum of reserved KV cache bytes across all layers.
    pub fn total_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::reserved_bytes).sum()
    }

    /// Resets sequence lengths to `0` across all layers while keeping capacity.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }

    /// Mutable borrow of a single layer's cache.
    pub fn layer_mut(&mut self, layer_idx: usize) -> Option<&mut LayerKvCache> {
        self.layers.get_mut(layer_idx)
    }
}
