//! Denoising Diffusion Probabilistic Model (DDPM) basics, from scratch:
//! linear beta schedule, forward noising q(x_t | x_0), sinusoidal timestep
//! embedding, and the reverse step used for sampling.

pub struct Diffusion {
    pub timesteps: usize,
    pub betas: Vec<f32>,
    pub alphas: Vec<f32>,
    pub alpha_bars: Vec<f32>,
}

impl Diffusion {
    pub fn new(timesteps: usize) -> Self {
        let (b0, b1) = (0.0001f32, 0.02f32);
        let betas: Vec<f32> = (0..timesteps)
            .map(|t| {
                if timesteps == 1 {
                    b0
                } else {
                    b0 + (b1 - b0) * t as f32 / (timesteps - 1) as f32
                }
            })
            .collect();
        let alphas: Vec<f32> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alpha_bars = Vec::with_capacity(timesteps);
        let mut prod = 1.0f32;
        for a in &alphas {
            prod *= a;
            alpha_bars.push(prod);
        }
        Self {
            timesteps,
            betas,
            alphas,
            alpha_bars,
        }
    }

    /// x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
    pub fn add_noise(&self, x0: &[f32], eps: &[f32], t: usize) -> Vec<f32> {
        let ab = self.alpha_bars[t];
        let (sa, se) = (ab.sqrt(), (1.0 - ab).sqrt());
        x0.iter().zip(eps).map(|(x, e)| sa * x + se * e).collect()
    }

    /// One reverse (denoising) step. Returns (mean, std) for p(x_{t-1}|x_t).
    pub fn reverse_mean_std(&self, x: &[f32], eps_pred: &[f32], t: usize) -> (Vec<f32>, f32) {
        let beta = self.betas[t];
        let alpha = self.alphas[t];
        let ab = self.alpha_bars[t];
        let coef = beta / (1.0 - ab).sqrt();
        let mean: Vec<f32> = x
            .iter()
            .zip(eps_pred.iter())
            .map(|(x, e)| (x - coef * e) / alpha.sqrt())
            .collect();
        let std = if t == 0 { 0.0 } else { beta.sqrt() };
        (mean, std)
    }
}

/// Sinusoidal embedding of the diffusion timestep, `dim` features
/// (dim must be even). t is scaled to [0, 1] internally by callers via
/// passing the raw step; frequencies follow the Transformer convention.
pub fn timestep_embedding(t: usize, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for i in 0..half {
        let freq = (-(i as f32) * (2.0f32.ln() / half as f32)).exp();
        let angle = t as f32 * freq * 0.05;
        out[2 * i] = angle.sin();
        out[2 * i + 1] = angle.cos();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_bar_decreases_to_near_zero() {
        // Standard DDPM setting: 1000 steps, beta 1e-4 -> 0.02.
        let d = Diffusion::new(1000);
        assert!(d.alpha_bars[0] > 0.99);
        assert!(d.alpha_bars.windows(2).all(|w| w[1] < w[0]));
        assert!(d.alpha_bars[999] < 0.01, "ab999={}", d.alpha_bars[999]);
    }

    #[test]
    fn no_noise_at_t0_is_mostly_signal() {
        let d = Diffusion::new(100);
        let x0 = vec![1.0f32; 4];
        let eps = vec![0.0f32; 4];
        let xt = d.add_noise(&x0, &eps, 0);
        assert!(xt.iter().all(|v| (*v - 0.99995).abs() < 1e-4));
    }

    #[test]
    fn embedding_shape() {
        assert_eq!(timestep_embedding(5, 16).len(), 16);
    }
}
