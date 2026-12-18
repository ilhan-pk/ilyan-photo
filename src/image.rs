//! Image output written from scratch: binary PPM (P6) plus a minimal PNG
//! encoder. The PNG uses stored (uncompressed) DEFLATE blocks inside a
//! zlib stream, which is valid PNG that any viewer can read.

use std::fs;
use std::path::Path;

pub const W: usize = 32;
pub const H: usize = 32;
pub const CHANNELS: usize = 3;
pub const DIM: usize = W * H * CHANNELS;

/// Convert a model image in [-1, 1] (length DIM) to RGB bytes.
pub fn to_rgb_bytes(img: &[f32]) -> Vec<u8> {
    img.iter()
        .map(|&v| (((v.clamp(-1.0, 1.0) + 1.0) * 0.5) * 255.0).round() as u8)
        .collect()
}

/// Build a grid of `n` images (each W x H), `cols` tiles wide, each tile
/// scaled by bilinear interpolation with factor `scale`, with `pad` pixels between tiles.
/// Returns (rgb_bytes, width, height).
pub fn make_grid(images: &[Vec<f32>], cols: usize, scale: usize, pad: usize) -> (Vec<u8>, usize, usize) {
    let n = images.len();
    let rows = n.div_ceil(cols);
    let tw = W * scale;
    let th = H * scale;
    let width = cols * tw + (cols + 1) * pad;
    let height = rows * th + (rows + 1) * pad;
    let mut out = vec![18u8; width * height * 3];
    for (idx, img) in images.iter().enumerate() {
        let rgb = to_rgb_bytes(img);
        let gx = pad + (idx % cols) * (tw + pad);
        let gy = pad + (idx / cols) * (th + pad);
        // Bilinear upscale (smooth) instead of blocky nearest-neighbour.
        for sy in 0..th {
            for sx in 0..tw {
                let fx = ((sx as f32 + 0.5) / scale as f32 - 0.5).clamp(0.0, (W - 1) as f32);
                let fy = ((sy as f32 + 0.5) / scale as f32 - 0.5).clamp(0.0, (H - 1) as f32);
                let x0 = fx.floor() as usize;
                let y0 = fy.floor() as usize;
                let x1 = (x0 + 1).min(W - 1);
                let y1 = (y0 + 1).min(H - 1);
                let tx = fx - x0 as f32;
                let ty = fy - y0 as f32;
                let ox = gx + sx;
                let oy = gy + sy;
                let o = (oy * width + ox) * 3;
                for c in 0..3 {
                    let v00 = rgb[(y0 * W + x0) * 3 + c] as f32;
                    let v10 = rgb[(y0 * W + x1) * 3 + c] as f32;
                    let v01 = rgb[(y1 * W + x0) * 3 + c] as f32;
                    let v11 = rgb[(y1 * W + x1) * 3 + c] as f32;
                    let v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty)
                        + (v01 * (1.0 - tx) + v11 * tx) * ty;
                    out[o + c] = v.round() as u8;
                }
            }
        }
    }
    (out, width, height)
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, e) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

pub fn write_png(path: &Path, rgb: &[u8], width: usize, height: usize) -> std::io::Result<()> {
    assert_eq!(rgb.len(), width * height * 3);
    // Raw scanlines, filter type 0 (None) on every row.
    let stride = width * 3;
    let mut raw = Vec::with_capacity((stride + 1) * height);
    for y in 0..height {
        raw.push(0u8);
        raw.extend_from_slice(&rgb[y * stride..(y + 1) * stride]);
    }
    // zlib stream of stored DEFLATE blocks (max 65535 bytes each).
    let mut zlib = Vec::new();
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut off = 0;
    loop {
        let end = (off + 65_535).min(raw.len());
        let last = end == raw.len();
        zlib.push(if last { 1 } else { 0 }); // BFINAL, BTYPE=00 (stored)
        let len = (end - off) as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[off..end]);
        off = end;
        if last {
            break;
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 77, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &zlib);
    png_chunk(&mut png, b"IEND", &[]);
    fs::write(path, png)
}

pub fn write_ppm(path: &Path, rgb: &[u8], width: usize, height: usize) -> std::io::Result<()> {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(rgb);
    fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_has_signature_and_chunks() {
        let rgb = vec![128u8; 4 * 4 * 3];
        let p = std::env::temp_dir().join("ilyan_photo_test.png");
        write_png(&p, &rgb, 4, 4).unwrap();
        let bytes = fs::read(&p).unwrap();
        assert_eq!(&bytes[0..8], &[137, 80, 77, 71, 13, 10, 26, 10]);
        assert_eq!(&bytes[12..16], b"IHDR");
        assert!(bytes.windows(4).any(|w| w == b"IEND"));
        let _ = fs::remove_file(p);
    }

    #[test]
    fn grid_dimensions() {
        let imgs = vec![vec![0f32; DIM]; 16];
        let (rgb, w, h) = make_grid(&imgs, 4, 8, 4);
        assert_eq!(rgb.len(), w * h * 3);
        assert!(w > 0 && h > 0);
    }
}
