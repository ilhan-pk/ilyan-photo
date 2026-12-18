//! Procedural training data generated in code (no downloads, so training
//! works identically locally and in GitHub Actions): simple bright shapes
//! on a dark gradient background, model-size RGB, values in [-1, 1].

use crate::image::{H, W};
use crate::rng::Rng;
use std::fs;
use std::path::Path;

/// Horizontally flip one model-size RGB image (data augmentation).
pub fn flip_horizontal(img: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; img.len()];
    for y in 0..H {
        for x in 0..W {
            for c in 0..3 {
                out[(y * W + (W - 1 - x)) * 3 + c] = img[(y * W + x) * 3 + c];
            }
        }
    }
    out
}

/// Load CIFAR-10 (binary batches) from `dir` and resize 32x32 -> model size
/// by block averaging (native copy at the current 32x32 model size). Returns up to `max_images` images in [-1, 1],
/// deterministically shuffled with `seed` so a cap samples all classes.
///
/// Expected files (from cifar-10-binary.tar.gz, see scripts/download_cifar10.sh):
///   data_batch_1.bin .. data_batch_5.bin
/// Each record: 1 label byte + 3072 bytes (R plane, then G, then B).
pub fn load_cifar10(dir: &Path, max_images: usize, seed: u64) -> Result<(Vec<f32>, Vec<u8>), String> {
    const REC: usize = 3073;
    const CIFAR_DIM: usize = 32;
    let mut raw: Vec<u8> = Vec::new();
    let mut found = 0;
    for i in 1..=5 {
        let p = dir.join(format!("data_batch_{i}.bin"));
        match fs::read(&p) {
            Ok(bytes) => {
                if bytes.len() % REC != 0 {
                    return Err(format!("{}: size {} is not a multiple of {REC}", p.display(), bytes.len()));
                }
                raw.extend(bytes);
                found += 1;
            }
            Err(e) => return Err(format!("cannot read {}: {e} (download it first with scripts/download_cifar10.sh)", p.display())),
        }
    }
    let total = raw.len() / REC;
    let take = max_images.min(total);

    // Deterministic shuffle of record indices (Fisher-Yates).
    let mut rng = Rng::new(seed ^ 0xC1FA_10);
    let mut order: Vec<usize> = (0..total).collect();
    for i in (1..total).rev() {
        let j = rng.range_usize(i + 1);
        order.swap(i, j);
    }

    // Block-average CIFAR 32x32 down to the model size W x H.
    // With the current W=H=32 the factor is 1 (native resolution, no loss).
    let factor = CIFAR_DIM / W;
    let mut data = Vec::with_capacity(take * W * H * 3);
    let mut labels = Vec::with_capacity(take);
    for &idx in order.iter().take(take) {
        labels.push(raw[idx * REC]); // class label byte (0..9), used for prompts
        let rec = &raw[idx * REC + 1..(idx + 1) * REC]; // skip label byte
        for y in 0..H {
            for x in 0..W {
                for c in 0..3 {
                    let plane = &rec[c * CIFAR_DIM * CIFAR_DIM..(c + 1) * CIFAR_DIM * CIFAR_DIM];
                    let mut sum = 0f32;
                    for dy in 0..factor {
                        for dx in 0..factor {
                            sum += plane[(y * factor + dy) * CIFAR_DIM + (x * factor + dx)] as f32;
                        }
                    }
                    data.push((sum / (factor * factor) as f32) / 127.5 - 1.0);
                }
            }
        }
    }
    println!("Loaded CIFAR-10: {found} batch files, {total} images available, using {take} (resized 32x32 -> {W}x{H})");
    Ok((data, labels))
}

pub fn generate_dataset(n: usize, seed: u64) -> Vec<f32> {
    generate_dataset_labeled(n, seed).0
}

/// Same procedural data, with the shape type (0..4) as the class label.
pub fn generate_dataset_labeled(n: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut data = Vec::with_capacity(n * W * H * 3);
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let mut rng = Rng::new(seed.wrapping_add(i as u64 * 1_000_003));
        let shape = rng.range_usize(5);
        labels.push(shape as u8);
        let fg = [rng.range(0.55, 1.0), rng.range(0.35, 1.0), rng.range(0.35, 1.0)];
        let s = W as f32 / 16.0; // shapes scale with the image size
        let cx = rng.range(4.0 * s, 11.0 * s);
        let cy = rng.range(4.0 * s, 11.0 * s);
        let radius = rng.range(2.2 * s, 4.2 * s);
        let half = rng.range(1.8 * s, 3.4 * s);
        let bg_a = [rng.range(0.0, 0.10), rng.range(0.0, 0.08), rng.range(0.03, 0.14)];
        let bg_b = [rng.range(0.0, 0.10), rng.range(0.0, 0.14), rng.range(0.0, 0.08)];

        for y in 0..H {
            for x in 0..W {
                let fx = x as f32;
                let fy = y as f32;
                let t = (x + y) as f32 / (W + H - 2) as f32;
                let mut px = [
                    bg_a[0] + (bg_b[0] - bg_a[0]) * t,
                    bg_a[1] + (bg_b[1] - bg_a[1]) * t,
                    bg_a[2] + (bg_b[2] - bg_a[2]) * t,
                ];
                let inside = match shape {
                    0 => (fx - cx).powi(2) + (fy - cy).powi(2) <= radius * radius, // circle
                    1 => (fx - cx).abs() <= half && (fy - cy).abs() <= half * 0.75, // rectangle
                    2 => {
                        // plus / cross
                        ((fx - cx).abs() <= 1.2 * s && (fy - cy).abs() <= half + 0.8 * s)
                            || ((fy - cy).abs() <= 1.2 * s && (fx - cx).abs() <= half + 0.8 * s)
                    }
                    3 => ((x + y) as i32 - (cx + cy) as i32).abs() <= (2.0 * s) as i32, // diagonal band
                    _ => (fx - cx).powi(2) + (fy - cy).powi(2) <= radius * radius * 1.8
                        && (fx - cx).powi(2) + (fy - cy).powi(2) > radius * 0.8, // ring
                };
                if inside {
                    px = fg;
                }
                for c in 0..3 {
                    let v = px[c] + rng.range(-0.015, 0.015);
                    data.push(v.clamp(0.0, 1.0) * 2.0 - 1.0);
                }
            }
        }
    }
    (data, labels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::DIM;

    #[test]
    fn dataset_shape_and_range() {
        let d = generate_dataset(8, 1);
        assert_eq!(d.len(), 8 * DIM);
        assert!(d.iter().all(|v| (-1.0..=1.0).contains(v)));
    }

    #[test]
    fn dataset_is_deterministic() {
        assert_eq!(generate_dataset(4, 9), generate_dataset(4, 9));
    }

    #[test]
    fn flip_works() {
        let img = generate_dataset(1, 3);
        let f = flip_horizontal(&img);
        assert_eq!(f[(0 * W + 0) * 3], img[(0 * W + W - 1) * 3]);
        assert_eq!(flip_horizontal(&f), img);
    }

    #[test]
    fn cifar10_downscale() {
        // One fake record: R=255, G=128, B=0 everywhere -> [1, ~0.004, -1]
        let dir = std::env::temp_dir().join("ilyan_cifar_test");
        fs::create_dir_all(&dir).unwrap();
        for i in 1..=5 {
            let mut rec = vec![7u8; 3073];
            for v in &mut rec[1..1025] { *v = 255; }
            for v in &mut rec[1025..2049] { *v = 128; }
            for v in &mut rec[2049..3073] { *v = 0; }
            let n = if i == 1 { 3 } else { 0 };
            let mut bytes = Vec::new();
            for _ in 0..n { bytes.extend_from_slice(&rec); }
            fs::write(dir.join(format!("data_batch_{i}.bin")), bytes).unwrap();
        }
        let (d, labels) = load_cifar10(&dir, 10, 1).unwrap();
        assert_eq!(labels, vec![7u8, 7, 7]); // label byte preserved for prompts
        assert_eq!(d.len(), 3 * DIM);
        assert!((d[0] - 1.0).abs() < 1e-6);
        assert!((d[2] + 1.0).abs() < 1e-6);
        let _ = fs::remove_dir_all(&dir);
    }
}
