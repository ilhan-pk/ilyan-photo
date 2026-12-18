# ilyan-photo

A tiny **image generation model written from scratch in pure Rust** — no ML
crates. Everything (RNG, neural network, back-prop, Adam optimiser,
diffusion maths, CIFAR-10 loader, PNG encoder) is implemented by hand in
this repo. It trains on **CIFAR-10**, a real online dataset of 50,000 photos.

## What it is

- **Model:** a class-conditional Denoising Diffusion Probabilistic Model
  (DDPM) with an MLP denoising network `θ(x_t, t, class)` that predicts
  the clean image `x₀`.
  - Input: a noisy 32×32 RGB image (3072 values, native CIFAR-10
    resolution) + a 16-dim sinusoidal timestep embedding + a 10-dim
    one-hot class vector = 3098
  - Hidden layers: 256 → 256 in the CI training run (SiLU activations;
    `--hidden` configurable, default 128)
  - Output: predicted clean image `x₀` (768 values), trained with MSE loss;
    sampling converts `x₀` predictions back to implied noise
  - ~1.65M parameters at hidden=256, ~0.63M at hidden=128
  - EMA (exponential moving average) weights + cosine LR decay are
    used for the checkpointed/sampled model (cleaner samples)
- **Training data (online):** CIFAR-10 binary batches — 50,000 real 32×32
  colour photos in 10 classes (airplane, automobile, bird, cat, deer, dog,
  frog, horse, ship, truck), downloaded from the University of Toronto.
  Images are used at native 32×32 resolution, with random
  horizontal-flip augmentation. Download with:
  ```bash
  bash scripts/download_cifar10.sh   # ~170 MB -> data/cifar-10-batches-bin/
  ```
- **Fallback data:** without `--data-dir`, a built-in procedural dataset
  (bright shapes on a dark gradient, generated in code) is used, so the
  binary still runs with no downloads at all (handy for a quick smoke test).
- **Diffusion:** 1000 timesteps, linear β schedule from 1e-4 to 0.02.
  Sampling runs the reverse process from pure Gaussian noise.

This is an educational, from-scratch model. At 32×32 with a plain MLP it
produces soft, blurry colour blobs that follow the CIFAR-10 distribution —
it is not a replacement for large diffusion models like Stable Diffusion.

## Run it locally

```bash
cargo test --release          # unit tests (RNG, back-prop, PNG, checkpoint...)

bash scripts/download_cifar10.sh

# train on CIFAR-10 (this is what GitHub Actions runs)
cargo run --release -- train \
  --steps 20000 --batch 32 --hidden 256 --timesteps 1000 \
  --lr 0.002 --seed 42 --dataset 32768 \
  --data-dir data/cifar-10-batches-bin \
  --out artifacts

# quick smoke test on the built-in procedural dataset (no download needed)
cargo run --release -- train --steps 1200 --out artifacts

# generate more images from a saved checkpoint
cargo run --release -- sample \
  --checkpoint artifacts/checkpoint.bin \
  --out artifacts/generated.png --num 16 --seed 1234
```

## Model format: GGUF

Training writes the model in **GGUF format** (`artifacts/model.gguf`,
version 3, F32/unquantized tensors, architecture `ilyanphoto`) alongside
the native `checkpoint.bin`. The sampler auto-detects `.gguf` files, so
both work with `--checkpoint`:

```bash
# export an existing checkpoint to GGUF
cargo run --release -- export-gguf \
  --checkpoint artifacts/checkpoint.bin --out artifacts/model.gguf

# sample directly from the GGUF model
cargo run --release -- sample --checkpoint artifacts/model.gguf
```

The GGUF writer/reader (`src/gguf.rs`) is implemented from scratch — no
`gguf`/`ggml` crates. The file is readable by standard GGUF tools
(e.g. Python `gguf` library); because the architecture is custom (not an
LLM), llama.cpp itself won't execute it. Quantized tensor types
(Q8_0/Q4_0…) are not written yet — tensors are stored as F32.

Outputs in `artifacts/`:

| File | Contents |
|---|---|
| `generated.png` / `.ppm` | grid of generated images |
| `dataset.png` | grid of real training images (CIFAR-10 or procedural) |
| `metrics.csv` | `step,loss` per logging interval |
| `checkpoint.bin` | trained weights (tiny custom binary format) |
| `model.gguf` | trained weights in GGUF format (v3, F32, arch `ilyanphoto`) |

## Prompt → image with our own model

No external/pretrained models are used anywhere in this repo — the prompt
is handled by **our own from-scratch Rust model**. It is trained
*class-conditionally* on CIFAR-10 labels (one-hot class input), so a
prompt generates an image of the class it names:

```bash
cargo run --release -- prompt "a cat sitting on grass" \
  --checkpoint artifacts/model.gguf --out artifacts/prompt-generated.png
cargo run --release -- prompt "a red car on a road"    # -> automobile
cargo run --release -- prompt "a ship on the sea"      # -> ship
```

Supported prompt classes (plus common synonyms like *plane, puppy, boat,
truck*): airplane, automobile, bird, cat, deer, dog, frog, horse, ship,
truck. If no class word is found the model defaults to *cat*. Other words
in the prompt are ignored — the model has no language understanding
beyond the class word, and output is 32×32 (blurry colour blobs that
follow the class's colour/layout statistics, smoothly upscaled in the PNG).

> ChatGPT/Gemini-level text-to-image quality comes from models with
> billions of parameters trained on billions of image/text pairs on GPU
> clusters. That level is not attainable by a small model trained from
> scratch in free GitHub Actions, and this repo does not claim otherwise —
> `ilyan-photo` is an educational, fully-owned, from-scratch model.

## Training in GitHub Actions

`.github/workflows/train.yml` runs on every push to `main` and can be
started manually (**Actions → Train ilyan-photo → Run workflow**) with a
custom step count / seed. It downloads and caches CIFAR-10, runs the test
suite, trains the model, prints the loss curve tail, and uploads
`generated.png`, `dataset.png`, `metrics.csv`, `checkpoint.bin` and
`model.gguf` as a workflow artifact you can download.

## Project layout

```
scripts/
  download_cifar10.sh   download + extract CIFAR-10 (~170 MB)
src/
  main.rs       CLI: train / sample
  trainer.rs    training loop, DDPM sampling, checkpoint save/load
  nn.rs         Linear layers, manual back-prop, SiLU, Adam
  diffusion.rs  beta schedule, forward noising, reverse step, t-embedding
  dataset.rs    CIFAR-10 loader (native 32×32 + labels) + procedural fallback dataset
  gguf.rs       GGUF v3 writer/reader (from scratch, F32 tensors)
  image.rs      PPM writer + PNG encoder (stored DEFLATE) from scratch
  rng.rs        SplitMix64/xorshift RNG + Box-Muller Gaussian
```

## License

MIT. CIFAR-10 dataset is from the University of Toronto
(https://www.cs.toronto.edu/~kriz/cifar.html) for research use.
