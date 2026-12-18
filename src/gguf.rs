//! GGUF (GGML Universal File) writer + reader, implemented from scratch.
//!
//! Format version 3:
//!   magic "GGUF" | version u32 | tensor_count u64 | metadata_kv_count u64
//!   metadata KVs: key (u64 len + bytes), value_type u32, value
//!   tensor infos: name (u64 len + bytes), n_dims u32, dims u64[], type u32, offset u64
//!   padding to alignment (32), then tensor data (little-endian f32 here)
//!
//! Tensor dimension order follows GGML convention: dim 0 is the fastest
//! (contiguous) dimension, so a weight matrix is stored as [in, out]
//! while its bytes are the same row-major data our network uses.
//! Note: the architecture name is custom ("ilyanphoto"), so this is a
//! structurally standard GGUF file readable by GGUF/GGML tools and
//! Python's `gguf` library, but llama.cpp will not run it as a language
//! model (it has no LLM tensors/architecture support for this net).

use crate::nn::EpsNet;
use crate::rng::Rng;
use crate::trainer::INPUT_DIM;
use crate::image::DIM;
use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

const ALIGNMENT: u64 = 32;
const TYPE_F32: u32 = 0;
const KV_STRING: u32 = 8;
const KV_UINT32: u32 = 4;

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}
fn kv_string(out: &mut Vec<u8>, key: &str, val: &str) {
    put_str(out, key);
    put_u32(out, KV_STRING);
    put_str(out, val);
}
fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    put_str(out, key);
    put_u32(out, KV_UINT32);
    put_u32(out, val);
}

struct Tensor<'a> {
    name: &'a str,
    dims_ggml: Vec<u64>, // dim0 = contiguous
    data: &'a [f32],
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Number of metadata pairs written below; keep in sync in save_gguf.
const KV_COUNT: u64 = 7;
const TENSOR_COUNT: u64 = 6; // l1.weight, l1.bias, l2.weight, l2.bias, l3.weight, l3.bias

/// Write `net` to `path` in GGUF format.
pub fn save_gguf(path: &Path, net: &EpsNet, timesteps: usize) -> io::Result<()> {
    let tensors = [
        Tensor { name: "l1.weight", dims_ggml: vec![net.l1.in_dim as u64, net.l1.out_dim as u64], data: &net.l1.w },
        Tensor { name: "l1.bias", dims_ggml: vec![net.l1.out_dim as u64], data: &net.l1.b },
        Tensor { name: "l2.weight", dims_ggml: vec![net.l2.in_dim as u64, net.l2.out_dim as u64], data: &net.l2.w },
        Tensor { name: "l2.bias", dims_ggml: vec![net.l2.out_dim as u64], data: &net.l2.b },
        Tensor { name: "l3.weight", dims_ggml: vec![net.l3.in_dim as u64, net.l3.out_dim as u64], data: &net.l3.w },
        Tensor { name: "l3.bias", dims_ggml: vec![net.l3.out_dim as u64], data: &net.l3.b },
    ];
    for t in &tensors {
        assert_eq!(t.dims_ggml.iter().product::<u64>() as usize, t.data.len(), "tensor {} size mismatch", t.name);
    }

    // --- compute offsets up front (offsets live inside the header) ---
    let meta_size = |s: &str| 8 + s.len() as u64;
    let kv_str_size = |k: &str, v: &str| meta_size(k) + 4 + meta_size(v);
    let kv_u32_size = |k: &str| meta_size(k) + 4 + 4;
    let metadata_bytes: u64 = kv_str_size("general.architecture", "ilyanphoto")
        + kv_str_size("general.name", "ilyan-photo")
        + kv_u32_size("general.file_type")
        + kv_u32_size("general.alignment")
        + kv_u32_size("ilyanphoto.hidden_size")
        + kv_u32_size("ilyanphoto.timesteps")
        + kv_u32_size("ilyanphoto.num_classes");
    let info_size: u64 = tensors
        .iter()
        .map(|t| meta_size(t.name) + 4 + 8 * t.dims_ggml.len() as u64 + 4 + 8)
        .sum();
    let header_bytes = 4 + 4 + 8 + 8 + metadata_bytes + info_size;
    let data_start = align_up(header_bytes, ALIGNMENT);

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in &tensors {
        cursor = align_up(cursor, ALIGNMENT);
        offsets.push(cursor);
        cursor += (t.data.len() * 4) as u64;
    }

    // --- header ---
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GGUF");
    put_u32(&mut out, 3); // version
    put_u64(&mut out, TENSOR_COUNT);
    put_u64(&mut out, KV_COUNT);
    kv_string(&mut out, "general.architecture", "ilyanphoto");
    kv_string(&mut out, "general.name", "ilyan-photo");
    kv_u32(&mut out, "general.file_type", 0); // 0 = F32 (unquantized)
    kv_u32(&mut out, "general.alignment", ALIGNMENT as u32);
    kv_u32(&mut out, "ilyanphoto.hidden_size", net.l1.out_dim as u32);
    kv_u32(&mut out, "ilyanphoto.timesteps", timesteps as u32);
    kv_u32(&mut out, "ilyanphoto.num_classes", crate::trainer::NUM_CLASSES as u32);

    // --- tensor infos ---
    for (t, off) in tensors.iter().zip(&offsets) {
        put_str(&mut out, t.name);
        put_u32(&mut out, t.dims_ggml.len() as u32);
        for d in &t.dims_ggml {
            put_u64(&mut out, *d);
        }
        put_u32(&mut out, TYPE_F32);
        put_u64(&mut out, *off);
    }
    assert_eq!(out.len() as u64, header_bytes);
    while (out.len() as u64) < data_start {
        out.push(0);
    }

    // --- tensor data ---
    for (t, off) in tensors.iter().zip(&offsets) {
        let target = data_start + off;
        while (out.len() as u64) < target {
            out.push(0);
        }
        for f in t.data {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    let mut file = fs::File::create(path)?;
    file.write_all(&out)
}

// ---------------- reader ----------------

struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let s = self.p;
        self.p += n;
        self.d.get(s..s + n).ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "GGUF truncated"))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("GGUF string: {e}")))
    }
    fn skip_value(&mut self, ty: u32, meta: &mut HashMap<String, u64>, key: &str) -> io::Result<()> {
        match ty {
            0 | 1 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4 | 5 => { let v = self.u32()?; if ty == 4 { meta.insert(key.into(), v as u64); } }
            7 => { self.take(1)?; }
            8 => { let _ = self.string()?; }
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.skip_value(et, &mut HashMap::new(), "")?;
                }
            }
            10 => { let v = self.u64()?; meta.insert(key.into(), v); }
            11 => { self.take(8)?; }
            6 => { self.take(4)?; }
            12 => { self.take(8)?; }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: unknown kv type {ty}"))),
        }
        Ok(())
    }
}

/// Load a GGUF file written by save_gguf back into (net, timesteps).
pub fn load_gguf(path: &Path) -> io::Result<(EpsNet, usize)> {
    let data = fs::read(path)?;
    let mut c = Cur { d: &data, p: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: unsupported version {version} (expected 3)")));
    }
    let tensor_count = c.u64()? as usize;
    let kv_count = c.u64()?;
    let mut meta: HashMap<String, u64> = HashMap::new();
    for _ in 0..kv_count {
        let key = c.string()?;
        let ty = c.u32()?;
        c.skip_value(ty, &mut meta, &key)?;
    }
    let alignment = meta.get("general.alignment").copied().unwrap_or(ALIGNMENT).max(1);

    struct Info { name: String, dims: Vec<u64>, ty: u32, offset: u64 }
    let mut infos = Vec::new();
    for _ in 0..tensor_count {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(c.u64()?);
        }
        let ty = c.u32()?;
        let offset = c.u64()?;
        infos.push(Info { name, dims, ty, offset });
    }
    let data_start = align_up(c.p as u64, alignment) as usize;

    let hidden = meta.get("ilyanphoto.hidden_size").copied().unwrap_or(0) as usize;
    let timesteps = meta.get("ilyanphoto.timesteps").copied().unwrap_or(1000) as usize;
    if hidden == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "GGUF: missing ilyanphoto.hidden_size"));
    }
    let mut rng = Rng::new(0);
    let mut net = EpsNet::new(INPUT_DIM, hidden, DIM, &mut rng);
    for info in &infos {
        if info.ty != TYPE_F32 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: tensor {} type {} unsupported (only F32)", info.name, info.ty)));
        }
        let n: usize = info.dims.iter().product::<u64>() as usize;
        let start = data_start + info.offset as usize;
        let bytes = data.get(start..start + n * 4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "GGUF tensor data truncated"))?;
        let vals: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let expected = match info.name.as_str() {
            "l1.weight" => net.l1.w.len(),
            "l1.bias" => net.l1.b.len(),
            "l2.weight" => net.l2.w.len(),
            "l2.bias" => net.l2.b.len(),
            "l3.weight" => net.l3.w.len(),
            "l3.bias" => net.l3.b.len(),
            _ => usize::MAX, // reported as unknown tensor below
        };
        if vals.len() != expected {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: tensor {} has {} values, expected {expected} — retrain with the current code", info.name, vals.len())));
        }
        match info.name.as_str() {
            "l1.weight" => net.l1.w = vals,
            "l1.bias" => net.l1.b = vals,
            "l2.weight" => net.l2.w = vals,
            "l2.bias" => net.l2.b = vals,
            "l3.weight" => net.l3.w = vals,
            "l3.bias" => net.l3.b = vals,
            other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: unknown tensor {other}"))),
        }
    }
    Ok((net, timesteps))
}

/// True if the file starts with the GGUF magic.
pub fn is_gguf(path: &Path) -> bool {
    fs::read(path).map(|d| d.len() >= 4 && &d[0..4] == b"GGUF").unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_roundtrip() {
        let mut rng = Rng::new(9);
        let net = EpsNet::new(INPUT_DIM, 32, DIM, &mut rng);
        let p = std::env::temp_dir().join("ilyan_photo_test.gguf");
        save_gguf(&p, &net, 1000).unwrap();
        let bytes = fs::read(&p).unwrap();
        assert_eq!(&bytes[0..4], b"GGUF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
        assert!(is_gguf(&p));
        let (loaded, ts) = load_gguf(&p).unwrap();
        assert_eq!(ts, 1000);
        assert_eq!(loaded.l1.w, net.l1.w);
        assert_eq!(loaded.l2.b, net.l2.b);
        assert_eq!(loaded.l3.w, net.l3.w);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn gguf_rejects_bad_magic() {
        let p = std::env::temp_dir().join("ilyan_photo_bad.gguf");
        fs::write(&p, b"NOPE1234").unwrap();
        assert!(load_gguf(&p).is_err());
        let _ = fs::remove_file(p);
    }
}
