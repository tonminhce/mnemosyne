//! Zero-`unsafe` streaming `Safetensors` reader (single-file and sharded).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Shape, Tensor};
use serde::Deserialize;

const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 65_536;

/// Scalar element representation inside a `.safetensors` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsDType {
    /// 32-bit IEEE float (`F32`).
    F32,
    /// 16-bit brain float (`BF16`), upcast losslessly to `F32` on load.
    BF16,
    /// 16-bit IEEE half float (`F16`), upcast losslessly to `F32` on load.
    F16,
    /// Other/unsupported dtype tag.
    Other(String),
}

impl SafetensorsDType {
    fn from_tag(tag: &str) -> Self {
        match tag {
            "F32" => Self::F32,
            "BF16" => Self::BF16,
            "F16" => Self::F16,
            other => Self::Other(other.to_string()),
        }
    }

    const fn byte_width(&self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::BF16 | Self::F16 => Some(2),
            Self::Other(_) => None,
        }
    }
}

/// Metadata descriptor for a single tensor in a `.safetensors` shard.
#[derive(Debug, Clone)]
pub struct SafetensorsEntry {
    /// Shard index into `SafetensorsArchive::shard_paths`.
    pub shard_idx: usize,
    /// Element data type inside the file.
    pub dtype: SafetensorsDType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset in shard file where tensor payload begins.
    pub byte_start: u64,
    /// Absolute byte offset in shard file where tensor payload ends.
    pub byte_end: u64,
}

#[derive(Debug, Deserialize)]
struct RawTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Indexed collection of one or more `.safetensors` files supporting streaming reads.
#[derive(Debug, Clone)]
pub struct SafetensorsArchive {
    shard_paths: Vec<PathBuf>,
    entries: HashMap<String, SafetensorsEntry>,
}

fn io_err(context: &'static str, err: &std::io::Error) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: context,
        reason: format!("{context}: {err}"),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_shard_header(
    shard_path: &Path,
    shard_idx: usize,
    entries: &mut HashMap<String, SafetensorsEntry>,
    filter_names: Option<&std::collections::HashSet<String>>,
) -> Result<()> {
    let file = File::open(shard_path).map_err(|e| io_err("open_safetensors", &e))?;
    let file_len = file
        .metadata()
        .map_err(|e| io_err("stat_safetensors", &e))?
        .len();
    if file_len < 8 {
        return Err(MnemosyneError::InvalidParameter {
            name: "safetensors_header",
            reason: format!(
                "{} is too small ({file_len} bytes) to contain a safetensors header",
                shard_path.display()
            ),
        });
    }

    let mut reader = BufReader::new(file);
    let mut len_buf = [0_u8; 8];
    reader
        .read_exact(&mut len_buf)
        .map_err(|e| io_err("read_safetensors_header_len", &e))?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len_u64).map_err(|_| MnemosyneError::SizeOverflow {
        context: "safetensors header length",
    })?;
    if header_len > MAX_HEADER_BYTES || 8_u64.saturating_add(header_len_u64) > file_len {
        return Err(MnemosyneError::InvalidParameter {
            name: "safetensors_header",
            reason: format!(
                "invalid header length {header_len} for {} ({file_len} bytes)",
                shard_path.display()
            ),
        });
    }

    let mut header_bytes = vec![0_u8; header_len];
    reader
        .read_exact(&mut header_bytes)
        .map_err(|e| io_err("read_safetensors_header", &e))?;
    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "safetensors_header",
            reason: format!("invalid JSON header in {}: {e}", shard_path.display()),
        })?;

    let payload_base = 8_u64 + header_len_u64;
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        if let Some(allowed) = filter_names
            && !allowed.contains(&name)
        {
            continue;
        }
        let meta: RawTensorMeta =
            serde_json::from_value(val).map_err(|e| MnemosyneError::InvalidParameter {
                name: "safetensors_tensor",
                reason: format!("invalid tensor metadata for `{name}`: {e}"),
            })?;
        let dtype = SafetensorsDType::from_tag(&meta.dtype);
        let elem_width = dtype
            .byte_width()
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "safetensors_dtype",
                reason: format!(
                    "unsupported safetensors dtype {:?} for `{name}`",
                    meta.dtype
                ),
            })?;
        let shape = Shape::new(meta.shape.clone());
        let numel = shape.checked_num_elements()?;
        let expected_bytes = numel
            .checked_mul(elem_width)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "safetensors tensor byte length",
            })?;
        let start = meta.data_offsets[0];
        let end = meta.data_offsets[1];
        if end < start || end - start != u64::try_from(expected_bytes).unwrap_or(u64::MAX) {
            return Err(MnemosyneError::InvalidParameter {
                name: "safetensors_offsets",
                reason: format!(
                    "tensor `{name}` offsets [{start}, {end}] do not match expected {expected_bytes} bytes"
                ),
            });
        }
        let abs_start = payload_base
            .checked_add(start)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "safetensors payload start",
            })?;
        let abs_end = payload_base
            .checked_add(end)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "safetensors payload end",
            })?;
        if abs_end > file_len {
            return Err(MnemosyneError::InvalidParameter {
                name: "safetensors_offsets",
                reason: format!("tensor `{name}` payload exceeds file length {file_len}"),
            });
        }

        entries.insert(
            name,
            SafetensorsEntry {
                shard_idx,
                dtype,
                shape: meta.shape,
                byte_start: abs_start,
                byte_end: abs_end,
            },
        );
    }

    Ok(())
}

impl SafetensorsArchive {
    /// Opens either `model.safetensors` or sharded `model.safetensors.index.json` inside `dir`.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let single_path = dir.join("model.safetensors");
        if single_path.is_file() {
            return Self::open_file(&single_path);
        }
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            return Self::open_sharded_index(&index_path);
        }
        Err(MnemosyneError::InvalidParameter {
            name: "model_dir",
            reason: format!(
                "neither model.safetensors nor model.safetensors.index.json found in {}",
                dir.display()
            ),
        })
    }

    /// Opens a single `.safetensors` file.
    pub fn open_file(path: &Path) -> Result<Self> {
        let mut entries = HashMap::new();
        parse_shard_header(path, 0, &mut entries, None)?;
        Ok(Self {
            shard_paths: vec![path.to_path_buf()],
            entries,
        })
    }

    /// Opens a sharded `model.safetensors.index.json` archive.
    pub fn open_sharded_index(index_path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(index_path).map_err(|e| io_err("read_index_json", &e))?;
        let index: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
                name: "safetensors_index",
                reason: format!("invalid JSON in {}: {e}", index_path.display()),
            })?;
        let base_dir = index_path.parent().unwrap_or_else(|| Path::new("."));

        let mut shard_map: BTreeMap<String, std::collections::HashSet<String>> = BTreeMap::new();
        for (tensor_name, shard_file) in index.weight_map {
            shard_map.entry(shard_file).or_default().insert(tensor_name);
        }

        let mut shard_paths = Vec::with_capacity(shard_map.len());
        let mut entries = HashMap::new();
        for (idx, (shard_rel, allowed)) in shard_map.into_iter().enumerate() {
            let full = base_dir.join(&shard_rel);
            parse_shard_header(&full, idx, &mut entries, Some(&allowed))?;
            shard_paths.push(full);
        }
        Ok(Self {
            shard_paths,
            entries,
        })
    }

    /// Returns `true` if `name` exists in the archive.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Number of indexed tensors across all shards.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero tensors are indexed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns metadata for tensor `name`.
    pub fn entry(&self, name: &str) -> Option<&SafetensorsEntry> {
        self.entries.get(name)
    }

    /// Iterates over all indexed `(tensor_name, entry)` pairs across shards.
    pub fn entries(&self) -> impl Iterator<Item = (&str, &SafetensorsEntry)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Number of safetensors shard files backing this archive.
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Streams tensor `name` directly into an `F32` [`Tensor`] tracked in `ledger`,
    /// converting `BF16`/`F16` on the fly in fixed-size chunks without reading the
    /// whole shard into heap memory.
    pub fn load_f32_tensor(
        &self,
        name: &str,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "tensor_name",
                reason: format!("missing tensor `{name}` in safetensors archive"),
            })?;

        let shard_path = &self.shard_paths[entry.shard_idx];
        let shape = Shape::new(entry.shape.clone());
        let dtype = entry.dtype.clone();
        let byte_start = entry.byte_start;
        let byte_end = entry.byte_end;

        Tensor::from_f32_writer(shape, category, ledger, |out| {
            if out.is_empty() {
                return Ok(());
            }
            let mut file = File::open(shard_path).map_err(|e| io_err("open_shard", &e))?;
            file.seek(SeekFrom::Start(byte_start))
                .map_err(|e| io_err("seek_tensor", &e))?;

            let total_bytes = usize::try_from(byte_end - byte_start).map_err(|_| {
                MnemosyneError::SizeOverflow {
                    context: "tensor payload size",
                }
            })?;
            let width = dtype.byte_width().unwrap_or(4);
            let max_chunk_bytes = (STREAM_CHUNK_BYTES / width) * width;
            let mut raw_buf = vec![0_u8; max_chunk_bytes.min(total_bytes)];

            let mut remaining = total_bytes;
            let mut out_cursor = 0_usize;
            while remaining > 0 {
                let to_read = remaining.min(raw_buf.len());
                file.read_exact(&mut raw_buf[..to_read])
                    .map_err(|e| io_err("read_tensor_chunk", &e))?;
                match dtype {
                    SafetensorsDType::F32 => {
                        for bytes in raw_buf[..to_read].chunks_exact(4) {
                            out[out_cursor] =
                                f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                            out_cursor += 1;
                        }
                    }
                    SafetensorsDType::BF16 => {
                        for bytes in raw_buf[..to_read].chunks_exact(2) {
                            out[out_cursor] = bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                            out_cursor += 1;
                        }
                    }
                    SafetensorsDType::F16 => {
                        for bytes in raw_buf[..to_read].chunks_exact(2) {
                            out[out_cursor] = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
                            out_cursor += 1;
                        }
                    }
                    SafetensorsDType::Other(ref tag) => {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "safetensors_dtype",
                            reason: format!("unsupported dtype {tag}"),
                        });
                    }
                }
                remaining -= to_read;
            }
            Ok(())
        })
    }
}
