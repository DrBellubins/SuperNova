//! A safetensors checkpoint directory, read without a dependency.
//!
//! The format is small enough to state here (`Docs/awq-plan.md` §4.2):
//!
//! ```text
//! u64 header_len | JSON header (data_start = 8 + header_len) | tensor bytes
//! ```
//!
//! The header maps every tensor name to `{dtype, shape, data_offsets}`, and `data_offsets` are
//! relative to `data_start`. A checkpoint too big for one file is split into `model-0000k.safetensors`
//! shards plus a `model.safetensors.index.json` that says which shard holds what; the index is a
//! convenience, not a requirement — every shard's own header is authoritative, and this reader works
//! from the shards.
//!
//! There is no mmap here on purpose. The converter that uses this module holds one tensor's bytes at
//! a time and writes its repacked output straight to the destination file: a 5.6 GB checkpoint mapped
//! next to a 4.8 GB output slab does not fit on the card this engine targets (§9).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::json::Json;
use crate::{require, Error, Result};

/// Element sizes for the dtypes this format defines. `bits` in the JSON header are ASCII names.
pub fn elem_size(dtype: &str) -> Option<usize> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "F16" | "BF16" => Some(2),
        "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    pub name: String,
    pub dtype: String,
    /// The shape as the file writes it. HF writes torch order, `[out, in]`, i.e. the *input*
    /// dimension contiguous — the opposite of this engine's `TensorInfo.ne`, which puts the
    /// contiguous dimension first. Converting a shape is part of the name map, not an accident.
    pub shape: Vec<u64>,
    /// Offset within this shard's data section.
    pub off: u64,
    pub len: u64,
    pub shard: usize,
}

impl Info {
    pub fn n_elts(&self) -> u64 {
        self.shape.iter().product()
    }
    pub fn elem_size(&self) -> Result<usize> {
        elem_size(&self.dtype).ok_or_else(|| {
            Error::msg(format!("{}: unsupported safetensors dtype {}", self.name, self.dtype))
        })
    }
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    data_start: u64,
}

/// An opened checkpoint: every tensor in every `*.safetensors` under `dir`, by name.
#[derive(Debug)]
pub struct Checkpoint {
    dir: PathBuf,
    shards: Vec<Shard>,
    index: HashMap<String, Info>,
    /// Tensor names in a deterministic order (sorted), for reporting.
    order: Vec<String>,
    bytes: u64,
    /// Bytes read out of each shard, for `SN_LOAD_TRACE`. A converter reads a 2 GiB tensor in row
    /// chunks, so "how many bytes did this file actually give up" is a question the report should
    /// answer without re-reading (`Docs/custom-quant-plan.md` §1.1's host-cost budget).
    reads: Mutex<BTreeMap<usize, u64>>,
}

impl Checkpoint {
    /// Open `dir`, reading the header of every `*.safetensors` file in it. Sub-directories (the MTP
    /// block lives in `mtp/`) are separate checkpoints and are *not* pulled in: the draft block has
    /// its own `config.json`, and reading it is a decision, not a discovery (§10).
    pub fn open<P: AsRef<Path>>(dir: P) -> Result<Checkpoint> {
        let dir = dir.as_ref();
        let mut files: Vec<PathBuf> = Vec::new();
        let rd = std::fs::read_dir(dir).map_err(|e| Error::msg(format!("open {}: {e}", dir.display())))?;
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && p.extension().map(|x| x == "safetensors").unwrap_or(false) {
                files.push(p);
            }
        }
        files.sort();
        require!(
            !files.is_empty(),
            Error::msg(format!("{}: no .safetensors files found", dir.display()))
        );
        let mut ck = Checkpoint {
            dir: dir.to_path_buf(),
            shards: Vec::new(),
            index: HashMap::new(),
            order: Vec::new(),
            bytes: 0,
            reads: Mutex::new(BTreeMap::new()),
        };
        for path in files {
            let shard = ck.shards.len();
            let header = read_header(&path)?;
            ck.shards.push(Shard { path: path.clone(), data_start: header.1 });
            for (name, v) in header.0 {
                require!(
                    !ck.index.contains_key(&name),
                    Error::msg(format!(
                        "{name}: appears in {} and in another shard - a sharded checkpoint may not repeat a tensor",
                        path.display()
                    ))
                );
                let shape: Vec<u64> = v
                    .get("shape")
                    .and_then(|s| s.as_arr())
                    .map(|a| a.iter().filter_map(|e| e.as_i64().map(|v| v as u64)).collect())
                    .unwrap_or_default();
                let offs = v
                    .get("data_offsets")
                    .and_then(|o| o.as_arr())
                    .and_then(|a| {
                        if a.len() == 2 {
                            Some((a[0].as_i64()? as u64, a[1].as_i64()? as u64))
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| Error::msg(format!("{}: header has no data_offsets", name)))?;
                let dtype = v
                    .get("dtype")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let esz = elem_size(&dtype).ok_or_else(|| {
                    Error::msg(format!("{name}: unsupported safetensors dtype {dtype:?}"))
                })?;
                let n: u64 = shape.iter().product();
                require!(
                    offs.1 - offs.0 == n * esz as u64,
                    Error::msg(format!(
                        "{name}: data_offsets cover {} bytes, {} x {dtype} needs {}",
                        offs.1 - offs.0,
                        n,
                        n * esz as u64
                    ))
                );
                ck.index.insert(
                    name.clone(),
                    Info { name, dtype, shape, off: offs.0, len: offs.1 - offs.0, shard },
                );
                ck.bytes += offs.1 - offs.0;
            }
        }
        ck.order = ck.index.keys().cloned().collect();
        ck.order.sort();
        Ok(ck)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
    pub fn shard_paths(&self) -> Vec<&Path> {
        self.shards.iter().map(|s| s.path.as_path()).collect()
    }
    /// Every tensor name, sorted.
    pub fn names(&self) -> &[String] {
        &self.order
    }
    pub fn info(&self, name: &str) -> Result<&Info> {
        self.index.get(name).ok_or_else(|| {
            Error::msg(format!(
                "{}: no tensor {name} in this checkpoint ({} tensors)",
                self.dir.display(),
                self.index.len()
            ))
        })
    }
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    /// Total bytes of tensor data across all shards (the header sizes, not the file sizes).
    pub fn data_bytes(&self) -> u64 {
        self.bytes
    }
    pub fn n_tensors(&self) -> usize {
        self.index.len()
    }

    /// Read one tensor's bytes into `buf`, which must already be the right length: one `pread`, so
    /// peak host memory is the largest tensor.
    pub fn read_into(&self, name: &str, buf: &mut [u8]) -> Result<()> {
        self.read_window_into(name, 0, buf)
    }

    /// Read a byte *window* of one tensor: `buf.len()` bytes starting `byte_off` bytes into the
    /// tensor's data. Offsets are byte-exact, which is the property a row-chunked encode needs — a
    /// safetensors header is `8 + len(json)` bytes and rarely aligned, so anything that reaches a
    /// tensor through an item-sized offset reads the wrong bytes.
    pub fn read_window_into(&self, name: &str, byte_off: u64, buf: &mut [u8]) -> Result<()> {
        let t = self.info(name)?;
        require!(
            byte_off.checked_add(buf.len() as u64).map(|e| e <= t.len).unwrap_or(false),
            Error::msg(format!(
                "{name}: window {byte_off}..{} is outside a {}-byte tensor",
                byte_off.saturating_add(buf.len() as u64),
                t.len
            ))
        );
        let path = &self.shards[t.shard].path;
        let f = File::open(path).map_err(|e| Error::msg(format!("open {}: {e}", path.display())))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let start = self.shards[t.shard].data_start + t.off + byte_off;
            f.read_exact_at(buf, start).map_err(Error::Io)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::Seek;
            let mut f = f;
            f.seek(std::io::SeekFrom::Start(self.shards[t.shard].data_start + t.off + byte_off))
                .map_err(Error::Io)?;
            f.read_exact(buf).map_err(Error::Io)?;
        }
        *self.reads.lock().unwrap().entry(t.shard).or_insert(0) += buf.len() as u64;
        Ok(())
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.info(name)?;
        let mut b = vec![0u8; t.len as usize];
        self.read_into(name, &mut b)?;
        Ok(b)
    }

    /// Bytes read out of each shard so far, paired with the shard's path, in shard order.
    pub fn read_stats(&self) -> Vec<(PathBuf, u64)> {
        let m = self.reads.lock().unwrap();
        m.iter()
            .map(|(s, b)| (self.shards[*s].path.clone(), *b))
            .collect()
    }
}

/// Returns the header's tensor entries (metadata `__metadata__` excluded) and `data_start`.
fn read_header(path: &Path) -> Result<(Vec<(String, Json)>, u64)> {
    let mut f = File::open(path).map_err(|e| Error::msg(format!("open {}: {e}", path.display())))?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(Error::Io)?;
    let hlen = u64::from_le_bytes(n);
    require!(
        hlen < 1 << 28,
        Error::msg(format!("{}: implausible safetensors header length {hlen}", path.display()))
    );
    let mut hb = vec![0u8; hlen as usize];
    f.read_exact(&mut hb).map_err(Error::Io)?;
    let text = String::from_utf8_lossy(&hb);
    let j = Json::parse(&text)
        .map_err(|e| Error::msg(format!("{}: bad safetensors header: {e}", path.display())))?;
    let obj = j
        .as_obj()
        .ok_or_else(|| Error::msg(format!("{}: header is not a JSON object", path.display())))?;
    let mut out = Vec::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        out.push((k.clone(), v.clone()));
    }
    Ok((out, 8 + hlen))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_written_checkpoint_reads_back_and_sizes_match() {
        let dir = std::env::temp_dir().join(format!("sn-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Two "shards", deliberately with a tensor in each, and one whose shape is torch order.
        write_shard(&dir.join("model-00001.safetensors"), &[("a.weight", "F32", &[2, 3], 0)]);
        write_shard(&dir.join("model-00002.safetensors"), &[("b.weight", "BF16", &[4, 2], 1)]);
        let ck = Checkpoint::open(&dir).unwrap();
        assert_eq!(ck.n_tensors(), 2);
        assert_eq!(ck.names(), vec!["a.weight", "b.weight"]);
        assert_eq!(ck.info("b.weight").unwrap().shape, vec![4, 2]);
        assert_eq!(ck.info("b.weight").unwrap().len, 16);
        assert_eq!(ck.data_bytes(), 24 + 16);
        let mut buf = vec![0u8; 24];
        ck.read_into("a.weight", &mut buf).unwrap();
        assert_eq!(buf, (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect::<Vec<u8>>());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_shard(path: &Path, tensors: &[(&str, &str, &[u64], u8)]) {
        let mut header = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (i, (name, dtype, shape, base)) in tensors.iter().enumerate() {
            let n: u64 = shape.iter().product();
            let esz = elem_size(dtype).unwrap() as u64;
            let start = data.len() as u64;
            for k in 0..(n * esz) as u32 {
                match *dtype {
                    "F32" => data.extend_from_slice(&((k + *base as u32) as f32).to_le_bytes()),
                    _ => data.extend_from_slice(&[k as u8, 0x80]),
                }
            }
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
                shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                start + n * esz
            ));
        }
        header.push('}');
        let mut f = std::fs::File::create(path).unwrap();
        use std::io::Write;
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(&data).unwrap();
    }
}
