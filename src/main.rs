mod dataset;
mod diffusion;
mod gguf;
mod image;
mod nn;
mod rng;
mod trainer;

use diffusion::Diffusion;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use trainer::{load_checkpoint, sample, save_checkpoint, train, write_metrics, TrainConfig};

fn get_arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

fn parse_usize(args: &[String], name: &str, default: usize) -> usize {
    get_arg(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn parse_u64(args: &[String], name: &str, default: u64) -> u64 {
    get_arg(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn parse_f32(args: &[String], name: &str, default: f32) -> f32 {
    get_arg(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn usage() {
    println!(
        "ilyan-photo - a from-scratch Rust image diffusion model\n\n\
         USAGE:\n  \
         ilyan-photo train [--steps N] [--batch N] [--hidden N] [--timesteps N] \
         [--lr F] [--seed N] [--dataset N] [--data-dir DIR] [--out DIR]\n  \
         --data-dir: CIFAR-10 binary batches dir (real images, see scripts/download_cifar10.sh).\n  \
         Without it, the built-in procedural shape dataset is used.\n  \
         ilyan-photo sample [--checkpoint PATH] [--out FILE.png] [--num N] [--seed N]\n  \
         ilyan-photo prompt \"a cat sitting on grass\" [--checkpoint PATH] [--out FILE.png] [--num N] [--seed N]\n  \
         (prompt: your own model generates the CIFAR-10 class named in the text:\n  \
          airplane, car, bird, cat, deer, dog, frog, horse, ship, truck)\n  \
         ilyan-photo export-gguf [--checkpoint PATH] [--out FILE.gguf]\n\n\
         With no arguments it trains (short default run) and writes samples.\n\
         Outputs: checkpoint.bin, metrics.csv, dataset.png, generated.png, generated.ppm"
    );
}

fn do_sample(checkpoint: &Path, out_png: &Path, labels: &[u8], seed: u64) -> Result<(), Box<dyn std::error::Error>> {
    let num = labels.len();
    let (mut net, timesteps) = load_checkpoint(checkpoint)?;
    let diffusion = Diffusion::new(timesteps);
    println!("Sampling {num} image(s) from {checkpoint:?} ({timesteps} diffusion steps)...");
    let images = sample(&mut net, &diffusion, labels, seed);
    let cols = (num as f64).sqrt().ceil() as usize;
    let (rgb, w, h) = image::make_grid(&images, cols.max(1), 8, 4);
    image::write_png(out_png, &rgb, w, h)?;
    let ppm = out_png.with_extension("ppm");
    image::write_ppm(&ppm, &rgb, w, h)?;
    println!("Wrote {out_png:?} and {ppm:?} ({w}x{h}, {num} images)");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "train" | "train-sample" | "" => {
            let defaults = TrainConfig::default();
            let data_dir = get_arg(&args, "--data-dir").map(PathBuf::from);
            // With CIFAR-10, default to using up to 32768 real images.
            let default_n = if data_dir.is_some() { 32768 } else { defaults.dataset_size };
            let cfg = TrainConfig {
                steps: if cmd.is_empty() { 1200 } else { parse_usize(&args, "--steps", defaults.steps) },
                batch: parse_usize(&args, "--batch", defaults.batch),
                hidden: parse_usize(&args, "--hidden", defaults.hidden),
                timesteps: parse_usize(&args, "--timesteps", defaults.timesteps),
                lr: parse_f32(&args, "--lr", defaults.lr),
                seed: parse_u64(&args, "--seed", defaults.seed),
                dataset_size: parse_usize(&args, "--dataset", default_n),
                data_dir,
                ..defaults
            };
            let out_dir = PathBuf::from(get_arg(&args, "--out").unwrap_or_else(|| "artifacts".into()));
            if let Err(e) = std::fs::create_dir_all(&out_dir) {
                eprintln!("error: cannot create {}: {e}", out_dir.display());
                return ExitCode::FAILURE;
            }

            let (mut net, diffusion, history, preview) = train(&cfg);

            let ckpt = out_dir.join("checkpoint.bin");
            if let Err(e) = save_checkpoint(&ckpt, &net, cfg.timesteps) {
                eprintln!("error: cannot save checkpoint: {e}");
                return ExitCode::FAILURE;
            }
            println!("Saved checkpoint {ckpt:?}");
            let gguf_path = out_dir.join("model.gguf");
            if let Err(e) = gguf::save_gguf(&gguf_path, &net, cfg.timesteps) {
                eprintln!("error: cannot save GGUF model: {e}");
                return ExitCode::FAILURE;
            }
            println!("Saved GGUF model {gguf_path:?}");
            if let Err(e) = write_metrics(&out_dir.join("metrics.csv"), &history) {
                eprintln!("error: cannot write metrics: {e}");
                return ExitCode::FAILURE;
            }

            // Training-data grid, for side-by-side comparison.
            let (rgb, w, h) = image::make_grid(&preview, 4, 8, 4);
            let dataset_png = out_dir.join("dataset.png");
            if let Err(e) = image::write_png(&dataset_png, &rgb, w, h) {
                eprintln!("error: cannot write dataset.png: {e}");
                return ExitCode::FAILURE;
            }
            println!("Wrote {dataset_png:?}");

            // Generated images: a mix of all classes (0..9, then repeats).
            let gen_png = out_dir.join("generated.png");
            let mixed: Vec<u8> = (0..16).map(|i| (i % trainer::NUM_CLASSES) as u8).collect();
            if let Err(e) = do_sample(&ckpt, &gen_png, &mixed, cfg.seed.wrapping_add(999)) {
                eprintln!("error: sampling failed: {e}");
                return ExitCode::FAILURE;
            }
            let _ = &mut net;
            let _ = &diffusion;
            println!("Done. Losses: {:.5} -> {:.5}", history.first().map(|h| h.1).unwrap_or(0.0), history.last().map(|h| h.1).unwrap_or(0.0));
            ExitCode::SUCCESS
        }
        "sample" => {
            let ckpt = PathBuf::from(get_arg(&args, "--checkpoint").unwrap_or_else(|| "artifacts/checkpoint.bin".into()));
            let out = PathBuf::from(get_arg(&args, "--out").unwrap_or_else(|| "artifacts/generated.png".into()));
            let num = parse_usize(&args, "--num", 16);
            let seed = parse_u64(&args, "--seed", 1234);
            let mixed: Vec<u8> = (0..num).map(|i| (i % trainer::NUM_CLASSES) as u8).collect();
            match do_sample(&ckpt, &out, &mixed, seed) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "prompt" => {
            // Our OWN model responding to text: the class word in the
            // prompt selects the CIFAR-10 class conditioning.
            let prompt_text = get_arg(&args, "--prompt")
                .or_else(|| args.get(2).cloned())
                .unwrap_or_default();
            if prompt_text.is_empty() || prompt_text.starts_with("--") {
                eprintln!("error: usage: ilyan-photo prompt \"a cat sitting on grass\" [--checkpoint PATH] [--out FILE.png] [--num N] [--seed N]\n");
                usage();
                return ExitCode::FAILURE;
            }
            let (label, class_name) = trainer::class_from_prompt(&prompt_text);
            println!("Prompt: \"{prompt_text}\" -> class {label} ({class_name}) [your own Rust model]");
            let ckpt = PathBuf::from(get_arg(&args, "--checkpoint").unwrap_or_else(|| "artifacts/model.gguf".into()));
            let out = PathBuf::from(get_arg(&args, "--out").unwrap_or_else(|| "artifacts/prompt-generated.png".into()));
            let num = parse_usize(&args, "--num", 16);
            let seed = parse_u64(&args, "--seed", 42);
            let labels: Vec<u8> = vec![label; num];
            match do_sample(&ckpt, &out, &labels, seed) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "export-gguf" => {
            let ckpt = PathBuf::from(get_arg(&args, "--checkpoint").unwrap_or_else(|| "artifacts/checkpoint.bin".into()));
            let out = PathBuf::from(get_arg(&args, "--out").unwrap_or_else(|| "artifacts/model.gguf".into()));
            match load_checkpoint(&ckpt) {
                Ok((net, timesteps)) => match gguf::save_gguf(&out, &net, timesteps) {
                    Ok(()) => {
                        println!("Wrote GGUF model {out:?} (architecture=ilyanphoto, F32, {timesteps} diffusion steps)");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                },
                Err(e) => {
                    eprintln!("error: cannot load {ckpt:?}: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "-h" | "--help" | "help" => {
            usage();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown command '{other}'\n");
            usage();
            ExitCode::FAILURE
        }
    }
}
