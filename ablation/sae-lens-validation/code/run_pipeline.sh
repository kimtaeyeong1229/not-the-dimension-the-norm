#!/bin/bash
# End-to-end pipeline.  Assumes Steps 1-2 (extract_activations +
# extract_and_encode) have already produced data/activations.npz and
# data/sae_signatures.npz.
#
#   3.  sy/-style 5-D features (CPU only after first run; ~3 min first time)
#   4.  build the single medium-vs-FW comparison figure  (~30 s)
#   5.  pull human labels for top medium-vs-FW SAE features  (~30 s)
set -e
cd "$(dirname "$0")"

echo "=== Step 3: sy/-style features ==="
HF_TOKEN=${HF_TOKEN:-} python sy_features.py --K_per_config 30

echo "=== Step 4: medium-vs-FW figure (t-SNE + SAE heatmap + Neuronpedia labels) ==="
python analyze_medium_only.py

echo "=== Done.  Output: ../figures/sae_vs_tsne.{png,pdf} ==="
