//! Training loop + DDPM sampling + checkpoint save/load.

use crate::dataset::{flip_horizontal, generate_dataset, load_cifar10};
use crate::diffusion::{timestep_embedding, Diffusion};
use crate::image::DIM;
use crate::nn::EpsNet;
use crate::rng::Rng;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

pub const EMB_DIM: usize = 16;

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch: usize,
    pub hidden: usize,
    pub timesteps: usize,
    pub lr: f32,
    pub seed: u64,
    pub dataset_size: usize,
    pub log_every: usize,
    /// If set, train on CIFAR-10 binary batches in this directory
    /// (real images, downloaded online). Otherwise use the built-in
    /// procedural shape dataset.
    pub data_dir: Option<PathBuf>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 3000,
            batch: 32,
            hidden: 128,
            timesteps: 1000,
            lr: 0.002,
            seed: 42,
            dataset_size: 1024,
            log_every: 100,
            data_dir: None,
        }
    }
}

fn build_input(x: &[f32], t: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(DIM + EMB_DIM);
    v.extend_from_slice(x);
    v.extend_from_slice(&timestep_embedding(t, EMB_DIM));
    v
}

/// Returns (net, diffusion, loss_history, preview_images_from_training_data).
pub fn train(cfg: &TrainConfig) -> (EpsNet, Diffusion, Vec<(usize, f32)>, Vec<Vec<f32>>) {
    let data: Vec<f32> = match &cfg.data_dir {
        Some(dir) => {
            println!("Loading CIFAR-10 dataset from {} ...", dir.display());
            match load_cifar10(dir, cfg.dataset_size, cfg.seed) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        None => {
            println!(
                "Generating {} procedural {}-pixel images (seed {})...",
                cfg.dataset_size,
                crate::image::W,
                cfg.seed
            );
            generate_dataset(cfg.dataset_size, cfg.seed)
        }
    };
    let dataset_n = data.len() / DIM;
    let preview: Vec<Vec<f32>> = (0..16.min(dataset_n))
        .map(|i| data[i * DIM..(i + 1) * DIM].to_vec())
        .collect();
    let diffusion = Diffusion::new(cfg.timesteps);
    let mut rng = Rng::new(cfg.seed);
    let mut net = EpsNet::new(DIM + EMB_DIM, cfg.hidden, DIM, &mut rng);
    println!(
        "Model: input={} hidden={} output={} params={} diffusion_steps={}",
        DIM + EMB_DIM,
        cfg.hidden,
        DIM,
        net.num_params(),
        cfg.timesteps
    );

    let mut history = Vec::new();
    let mut running = 0f32;
    let mut running_n = 0usize;

    for step in 1..=cfg.steps {
        // Assemble a batch of (x_t, t, eps).
        let mut input = Vec::with_capacity(cfg.batch * (DIM + EMB_DIM));
        let mut target = Vec::with_capacity(cfg.batch * DIM);
        for _ in 0..cfg.batch {
            let idx = rng.range_usize(dataset_n);
            let raw = &data[idx * DIM..(idx + 1) * DIM];
            // Random horizontal-flip augmentation (helps on real photos).
            let owned: Vec<f32>;
            let x0: &[f32] = if rng.next_f32() < 0.5 {
                owned = flip_horizontal(raw);
                &owned
            } else {
                raw
            };
            let t = rng.range_usize(cfg.timesteps);
            let eps: Vec<f32> = (0..DIM).map(|_| rng.gaussian()).collect();
            let xt = diffusion.add_noise(x0, &eps, t);
            input.extend(build_input(&xt, t));
            // Train the net to predict the clean image x0 (instead of eps).
            // For a small MLP trained for a few thousand steps this learns
            // far better: the x0 target is predictable at low/moderate noise
            // levels where the image structure is visible. Sampling converts
            // x0 predictions back to implied eps (see sample()).
            target.extend_from_slice(x0);
        }

        let pred = net.forward(&input, cfg.batch);
        let mut loss = 0f32;
        let mut dy = vec![0f32; pred.len()];
        let scale = 2.0 / pred.len() as f32;
        for i in 0..pred.len() {
            let d = pred[i] - target[i];
            loss += d * d;
            dy[i] = scale * d;
        }
        loss /= pred.len() as f32;

        net.zero_grad();
        let _ = net.backward(&dy, cfg.batch);
        net.adam_step(cfg.lr);

        running += loss;
        running_n += 1;
        if step % cfg.log_every == 0 || step == cfg.steps {
            let avg = running / running_n.max(1) as f32;
            history.push((step, avg));
            println!("step {step:>6} / {:>6}  loss {avg:.5}", cfg.steps);
            running = 0.0;
            running_n = 0;
        }
    }
    (net, diffusion, history, preview)
}

/// Reverse-diffusion sampling: start from Gaussian noise, run all
/// timesteps backwards, return `n` images in [-1, 1].
pub fn sample(net: &mut EpsNet, diffusion: &Diffusion, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed);
    let mut x: Vec<f32> = (0..n * DIM).map(|_| rng.gaussian()).collect();

    for t in (0..diffusion.timesteps).rev() {
        let mut input = Vec::with_capacity(n * (DIM + EMB_DIM));
        for b in 0..n {
            let xb = &x[b * DIM..(b + 1) * DIM];
            input.extend(build_input(xb, t));
        }
        let x0_pred = net.forward(&input, n);
        // Convert predicted x0 to the implied noise:
        //   eps = (x_t - sqrt(alpha_bar_t) * x0) / sqrt(1 - alpha_bar_t)
        let ab = diffusion.alpha_bars[t];
        let eps_pred: Vec<f32> = x0_pred
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let b = i / DIM;
                ((x[b * DIM + i % DIM] - ab.sqrt() * p.clamp(-1.0, 1.0))
                    / (1.0 - ab).sqrt().max(1e-3))
                .clamp(-10.0, 10.0)
            })
            .collect();
        for b in 0..n {
            let xb = &x[b * DIM..(b + 1) * DIM];
            let eb = &eps_pred[b * DIM..(b + 1) * DIM];
            let (mean, std) = diffusion.reverse_mean_std(xb, eb, t);
            for i in 0..DIM {
                let noise = if t > 0 { rng.gaussian() * std } else { 0.0 };
                x[b * DIM + i] = (mean[i] + noise).clamp(-1.0, 1.0);
            }
        }
    }

    (0..n)
        .map(|b| x[b * DIM..(b + 1) * DIM].to_vec())
        .collect()
}

// ---------- checkpoint (tiny binary format, from scratch) ----------

const MAGIC: &[u8; 8] = b"ILPHOTO1";

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32s(out: &mut Vec<u8>, v: &[f32]) {
    put_u32(out, v.len() as u32);
    for f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
}

pub fn save_checkpoint(path: &Path, net: &EpsNet, timesteps: usize) -> io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    put_u32(&mut out, net.l1.out_dim as u32);
    put_u32(&mut out, timesteps as u32);
    for lin in [&net.l1, &net.l2, &net.l3] {
        put_f32s(&mut out, &lin.w);
        put_f32s(&mut out, &lin.b);
    }
    fs::write(path, out)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn u32(&mut self) -> io::Result<u32> {
        let s = self.pos;
        if s + 4 > self.data.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "checkpoint truncated"));
        }
        let v = u32::from_le_bytes(self.data[s..s + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f32s(&mut self) -> io::Result<Vec<f32>> {
        let n = self.u32()? as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let s = self.pos;
            if s + 4 > self.data.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "checkpoint truncated"));
            }
            v.push(f32::from_le_bytes(self.data[s..s + 4].try_into().unwrap()));
            self.pos += 4;
        }
        Ok(v)
    }
}

pub fn load_checkpoint(path: &Path) -> io::Result<(EpsNet, usize)> {
    // Auto-detect GGUF (.gguf) vs our native binary checkpoint format.
    if crate::gguf::is_gguf(path) {
        return crate::gguf::load_gguf(path);
    }
    let data = fs::read(path)?;
    if data.len() < 16 || &data[0..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad checkpoint magic"));
    }
    let mut r = Reader { data: &data, pos: 8 };
    let hidden = r.u32()? as usize;
    let timesteps = r.u32()? as usize;
    let mut rng = Rng::new(0);
    let mut net = EpsNet::new(DIM + EMB_DIM, hidden, DIM, &mut rng);
    for lin in [&mut net.l1, &mut net.l2, &mut net.l3] {
        lin.w = r.f32s()?;
        lin.b = r.f32s()?;
    }
    Ok((net, timesteps))
}

pub fn write_metrics(path: &Path, history: &[(usize, f32)]) -> io::Result<()> {
    let mut s = String::from("step,loss\n");
    for (step, loss) in history {
        s.push_str(&format!("{step},{loss:.6}\n"));
    }
    let mut f = fs::File::create(path)?;
    f.write_all(s.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip() {
        let mut rng = Rng::new(5);
        let net = EpsNet::new(DIM + EMB_DIM, 32, DIM, &mut rng);
        let p = std::env::temp_dir().join("ilyan_photo_ckpt.bin");
        save_checkpoint(&p, &net, 100).unwrap();
        let (loaded, ts) = load_checkpoint(&p).unwrap();
        assert_eq!(ts, 100);
        assert_eq!(loaded.l1.w, net.l1.w);
        assert_eq!(loaded.l3.b, net.l3.b);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn short_training_reduces_loss() {
        let cfg = TrainConfig {
            steps: 60,
            batch: 16,
            hidden: 64,
            timesteps: 20,
            lr: 0.003,
            seed: 1,
            dataset_size: 128,
            log_every: 20,
            data_dir: None,
        };
        let (_, _, hist, _) = train(&cfg);
        assert!(hist.len() >= 2);
        assert!(
            hist.last().unwrap().1 < hist.first().unwrap().1,
            "first={} last={}",
            hist.first().unwrap().1,
            hist.last().unwrap().1
        );
    }
}
