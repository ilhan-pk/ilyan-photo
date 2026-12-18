#!/usr/bin/env bash
# Download CIFAR-10 (binary batches, ~170 MB) from the University of Toronto
# and extract it to data/cifar-10-batches-bin/ for training:
#   --data-dir data/cifar-10-batches-bin
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ -f data/cifar-10-batches-bin/data_batch_1.bin ]; then
  echo "CIFAR-10 already present in data/cifar-10-batches-bin/"
  exit 0
fi
echo "Downloading CIFAR-10 binary dataset (~170 MB, resumes if partial)..."
curl -L --fail -C - -o data/cifar-10-binary.tar.gz \
  "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
tar -xzf data/cifar-10-binary.tar.gz -C data
echo "Done: data/cifar-10-batches-bin/ (50,000 real 32x32 images, 10 classes)"
