//! A tiny feed-forward network written from scratch: batched `Linear`
//! layers with manual back-propagation, SiLU activations and an Adam
//! optimiser. No external crates.

use crate::rng::Rng;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s + x * s * (1.0 - s)
}

pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>, // [out][in]
    pub b: Vec<f32>, // [out]
    gw: Vec<f32>,
    gb: Vec<f32>,
    // Adam moments
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    adam_t: u32,
    input_cache: Vec<f32>,
    // Exponential moving average of the weights (used for sampling/checkpoints:
    // EMA weights consistently give cleaner diffusion samples than raw weights).
    ema_w: Vec<f32>,
    ema_b: Vec<f32>,
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt(); // He-style init
        let w: Vec<f32> = (0..in_dim * out_dim).map(|_| rng.gaussian() * scale).collect();
        let ema_w = w.clone();
        Self {
            in_dim,
            out_dim,
            ema_w,
            ema_b: vec![0.0; out_dim],
            b: vec![0.0; out_dim],
            gw: vec![0.0; in_dim * out_dim],
            gb: vec![0.0; out_dim],
            mw: vec![0.0; in_dim * out_dim],
            vw: vec![0.0; in_dim * out_dim],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
            adam_t: 0,
            input_cache: Vec::new(),
            w,
        }
    }

    pub fn zero_grad(&mut self) {
        self.gw.iter_mut().for_each(|g| *g = 0.0);
        self.gb.iter_mut().for_each(|g| *g = 0.0);
    }

    /// x: [batch][in] -> y: [batch][out]
    pub fn forward(&mut self, x: &[f32], batch: usize) -> Vec<f32> {
        self.input_cache.clear();
        self.input_cache.extend_from_slice(x);
        let mut y = vec![0f32; batch * self.out_dim];
        for b in 0..batch {
            let xb = &x[b * self.in_dim..(b + 1) * self.in_dim];
            for j in 0..self.out_dim {
                let wrow = &self.w[j * self.in_dim..(j + 1) * self.in_dim];
                let mut s = self.b[j];
                for i in 0..self.in_dim {
                    s += xb[i] * wrow[i];
                }
                y[b * self.out_dim + j] = s;
            }
        }
        y
    }

    /// dy: [batch][out] -> dx: [batch][in]; accumulates weight gradients.
    pub fn backward(&mut self, dy: &[f32], batch: usize) -> Vec<f32> {
        let mut dx = vec![0f32; batch * self.in_dim];
        let input = self.input_cache.clone();
        for b in 0..batch {
            for j in 0..self.out_dim {
                let g = dy[b * self.out_dim + j];
                if g == 0.0 {
                    continue;
                }
                self.gb[j] += g;
                let base = j * self.in_dim;
                for i in 0..self.in_dim {
                    self.gw[base + i] += g * input[b * self.in_dim + i];
                    dx[b * self.in_dim + i] += g * self.w[base + i];
                }
            }
        }
        dx
    }

    pub fn adam_step(&mut self, lr: f32) {
        self.adam_t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.adam_t as i32);
        let bc2 = 1.0 - b2.powi(self.adam_t as i32);
        let upd = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
            *m = b1 * *m + (1.0 - b1) * g;
            *v = b2 * *v + (1.0 - b2) * g * g;
            let mh = *m / bc1;
            let vh = *v / bc2;
            *p -= lr * mh / (vh.sqrt() + eps);
        };
        for i in 0..self.w.len() {
            let g = self.gw[i];
            upd(&mut self.w[i], g, &mut self.mw[i], &mut self.vw[i]);
        }
        for i in 0..self.b.len() {
            let g = self.gb[i];
            upd(&mut self.b[i], g, &mut self.mb[i], &mut self.vb[i]);
        }
        // EMA shadow update (decay 0.999).
        const DECAY: f32 = 0.999;
        for i in 0..self.w.len() {
            self.ema_w[i] = DECAY * self.ema_w[i] + (1.0 - DECAY) * self.w[i];
        }
        for i in 0..self.b.len() {
            self.ema_b[i] = DECAY * self.ema_b[i] + (1.0 - DECAY) * self.b[i];
        }
    }

    /// Copy EMA weights into the live weights (call once after training).
    pub fn apply_ema(&mut self) {
        self.w.clone_from(&self.ema_w);
        self.b.clone_from(&self.ema_b);
    }

    pub fn num_params(&self) -> usize {
        self.w.len() + self.b.len()
    }
}

/// Denoising network theta(x_t, t) predicting the clean image x0:
/// (image_dim + 16 timestep features) -> hidden -> hidden -> image_dim
pub struct EpsNet {
    pub l1: Linear,
    pub l2: Linear,
    pub l3: Linear,
    pre1: Vec<f32>,
    pre2: Vec<f32>,
}

impl EpsNet {
    pub fn new(in_dim: usize, hidden: usize, out_dim: usize, rng: &mut Rng) -> Self {
        Self {
            l1: Linear::new(in_dim, hidden, rng),
            l2: Linear::new(hidden, hidden, rng),
            l3: Linear::new(hidden, out_dim, rng),
            pre1: Vec::new(),
            pre2: Vec::new(),
        }
    }

    pub fn num_params(&self) -> usize {
        self.l1.num_params() + self.l2.num_params() + self.l3.num_params()
    }

    pub fn zero_grad(&mut self) {
        self.l1.zero_grad();
        self.l2.zero_grad();
        self.l3.zero_grad();
    }

    pub fn adam_step(&mut self, lr: f32) {
        self.l1.adam_step(lr);
        self.l2.adam_step(lr);
        self.l3.adam_step(lr);
    }

    /// Replace weights with their EMA averages (call once after training,
    /// before saving/sampling — this is what gets checkpointed).
    pub fn apply_ema(&mut self) {
        self.l1.apply_ema();
        self.l2.apply_ema();
        self.l3.apply_ema();
    }

    /// x: [batch][in] -> [batch][out]; caches activations for backward.
    pub fn forward(&mut self, x: &[f32], batch: usize) -> Vec<f32> {
        self.pre1 = self.l1.forward(x, batch);
        let mut a1 = self.pre1.clone();
        a1.iter_mut().for_each(|v| *v = silu(*v));
        self.pre2 = self.l2.forward(&a1, batch);
        let mut a2 = self.pre2.clone();
        a2.iter_mut().for_each(|v| *v = silu(*v));
        self.l3.forward(&a2, batch)
    }

    /// dy: [batch][out] -> dx: [batch][in]
    pub fn backward(&mut self, dy: &[f32], batch: usize) -> Vec<f32> {
        let da2 = self.l3.backward(dy, batch);
        let mut dpre2 = da2.clone();
        for i in 0..dpre2.len() {
            dpre2[i] *= silu_grad(self.pre2[i]);
        }
        let da1 = self.l2.backward(&dpre2, batch);
        let mut dpre1 = da1.clone();
        for i in 0..dpre1.len() {
            dpre1[i] *= silu_grad(self.pre1[i]);
        }
        self.l1.backward(&dpre1, batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_grad_matches_numeric() {
        for &x in &[-2.0f32, -0.3, 0.0, 0.7, 2.5] {
            let e = 1e-3;
            let numeric = (silu(x + e) - silu(x - e)) / (2.0 * e);
            assert!((numeric - silu_grad(x)).abs() < 1e-3, "x={x}");
        }
    }

    #[test]
    fn linear_backward_decreases_loss() {
        // One Linear layer trained on y = 2*x1 - x2 must fit.
        let mut rng = Rng::new(3);
        let mut lin = Linear::new(2, 1, &mut rng);
        let xs = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0];
        let ys = vec![2.0f32, -1.0, 1.0, 5.0];
        let mut first = f32::MAX;
        for step in 0..300 {
            let y = lin.forward(&xs, 4);
            let mse: f32 = y.iter().zip(&ys).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / 4.0;
            if step == 0 {
                first = mse;
            }
            let dy: Vec<f32> = y.iter().zip(&ys).map(|(p, t)| 2.0 * (p - t) / 4.0).collect();
            lin.zero_grad();
            let _ = lin.backward(&dy, 4);
            lin.adam_step(0.05);
        }
        let y = lin.forward(&xs, 4);
        let mse: f32 = y.iter().zip(&ys).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / 4.0;
        assert!(mse < first * 0.05, "first={first} final={mse} y={y:?}");
    }
}
