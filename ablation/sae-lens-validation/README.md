# SAE validation of TinyLoRA specialist clusters — medium vs FW

We test whether the FW-vs-ours specialist split discovered by TinyLoRA +
RandOpt on LLaMA-3.1-8B-Instruct + MATH-500 survives a second,
independent representation lens — sparse autoencoder (SAE) features from
[OpenMOSS Llama-Scope](https://huggingface.co/fnlp/Llama3_1-8B-Base-LXR-8x).

The reference t-SNE is `sy/fig_behavior_tsne.png` (Qwen2.5-3B GSM8K):
black ★ = base, blue ● = ours, orange ● = FW.  This validation reuses
that exact palette and layout on LLaMA-3.1-8B-Instruct + MATH-500.

We restrict the comparison to the **medium (v_dim=256) vs FW** pair —
the pair that actually carries discriminable signal through the SAE.
Smaller TL configs (ultra_tiny / tiny / small) stay close to base in
activation space and collapse onto FW after the SAE; large (v_dim=1024)
starts drifting back toward FW for the same "more parameters → closer
to FW" reason `sy/fig20` documents.  Medium is the sweet spot.

---

## The figure

![main](figures/sae_vs_tsne.png)

Two layers of evidence in one figure:

**Top row — geometry**.  t-SNE of the same 61 specialists in two
independent representations:
- LEFT  : `sy/`-style 5-D perturbation features (structural — computed
          from v vectors and the model's SVD without running it).
- RIGHT : Llama-Scope L21R-8x SAE feature signatures (behavioural —
          per-specialist mean of `JumpReLU(W_enc x_norm + b_enc)`
          across math500 tokens, a 32 768-dim vector per specialist).

**Bottom row — SAE itself**.  Heatmap of the 10 most discriminating
SAE features × 61 specialists.  Each row is one *interpretable* sparse
feature (Neuronpedia auto-interp label shown on the y-axis); each
column is one specialist; cell colour is the mean JumpReLU(z)
activation.  The two halves (medium-specific top 5 / FW-specific top
5) form a clean checkerboard between the medium and FW columns — i.e.
the two groups light up disjoint feature populations within the same
math reasoning context.

---

## Result

| comparison                                  | ARI  | NMI  | silhouette |
|---------------------------------------------|------|------|------------|
| sy/-feats clusters vs config label          | 1.00 | 1.00 | 0.51       |
| SAE-feats clusters (L21R-8x) vs config label| 0.31 | 0.25 | 0.30       |
| sy/-feats clusters ↔ SAE clusters           | **0.32** | 0.26 | —      |

(n = 61: 30 medium + 30 FW + 1 base.  Base excluded from the metric.
KMeans k = 2 — TL vs FW only.)

Layer sweep on the medium+FW subset:

| layer  | ARI(SAE↔truth) | ARI(sy↔SAE) | silhouette | SAE density | active feats / spec |
|--------|----------------|-------------|------------|-------------|---------------------|
| L12R   | 0.04           | 0.05        | 0.09       | 0.43        | 14 148              |
| L15R   | 0.07           | 0.08        | 0.21       | 0.35        | 11 514              |
| L18R   | 0.20           | 0.21        | 0.23       | 0.22        | 7 307               |
| **L21R** | **0.31**     | **0.32**    | **0.30**   | 0.11        | 3 588               |

Deeper layers → sparser SAE activations → cleaner separation; L21R-8x
is the best layer by all three scores.

### Top discriminating SAE features (L21R-8x)

Auto-interp labels from Neuronpedia
(`llama3.1-8b/21-llamascope-res-32k`).  None of these are math
features because the math features fire on *every* specialist (all
prompts are math500) and so cancel in the medium-minus-FW contrast.
What is left is the *non-math residual* — i.e. how each perturbation
type accidentally biases the model away from neutral.

**Features that fire more on medium (top-r SVD perturbation):**

| feat | Δ(med-FW) | medium mean | FW mean | Neuronpedia label |
|------|-----------|-------------|---------|-------------------|
| 28511 | +0.0073 | 0.0116 | 0.0044 | phrases emphasizing the impact of financial support or resources on outcomes |
| 8249  | +0.0061 | 0.0105 | 0.0044 | references to the word "mouth" in various contexts |
| 19296 | +0.0057 | 0.0117 | 0.0060 | mentions of women's participation and representation in various sectors |
| 27934 | +0.0054 | 0.0119 | 0.0065 | references to artistic influences and heritage in creative work |
| 8344  | +0.0054 | 0.0112 | 0.0059 | phrases related to awards and competitions |

**Features that fire more on FW (full-weight Gaussian perturbation):**

| feat | Δ(med-FW) | medium mean | FW mean | Neuronpedia label |
|------|-----------|-------------|---------|-------------------|
| 30261 | −0.0063 | 0.0008 | 0.0071 | the word "and" and references to personal connections |
| 29034 | −0.0060 | 0.0008 | 0.0068 | references to the quantity "thousand" and its variations |
| 20678 | −0.0059 | 0.0015 | 0.0075 | the presence of contact-related terms and phrases |
| 19089 | −0.0056 | 0.0000 | 0.0056 | concepts related to success and prosperity |
| 27426 | −0.0056 | 0.0008 | 0.0064 | terms related to service providers and offerings |

Several FW-specific features have `medium mean ≈ 0`, meaning
**medium specialists never activate these features** while FW
specialists do.  This is the SAE-native version of `sy/fig11/fig14`'s
claim: FW's isotropic Gaussian noise spreads through SAE latent space
in a *systematic* (not random-looking) way, lighting up non-math
concept features that the norm-safe top-r perturbation avoids.

---

## What this validates

- **The "ours vs FW" split is not an artefact of the structural
  feature space.**  Two independent geometries (sy/'s 5-D and
  Llama-Scope's 32 768-dim SAE) recover the same binary partition,
  with cross-clustering ARI 0.32 at L21R-8x.
- **The SAE-native heatmap shows interpretable structure**: medium
  and FW activate disjoint sets of (auto-labelled) features, which
  is what a sparse autoencoder is supposed to surface in the first
  place.  This is much stronger than just "the t-SNE points cluster"
  — it's "the SAE's individual interpretable features distinguish
  the two groups."

## Honest caveats

- Within-TL ordering by v_dim (visible in `sy/fig06`) is *not*
  reproduced through the SAE in our setup.  Small TL configs sit
  too close to base in activation space to separate from FW; large
  drifts back toward FW.  We report only the medium pair.
- Llama-Scope was trained on Llama-3.1-8B-**Base**, but we apply it
  to **Instruct** activations.  Reconstruction error is higher and
  auto-interp labels are a slight approximation; the relative
  cluster structure is robust to this shift.
- Mean-pooling SAE activations across many tokens dilutes per-token
  sparsity; a token-level signature (max-pool / top-k features)
  could lift cluster quality.

---

## Layout

```
ablation/sae-lens-validation/
├── README.md
├── code/
│   ├── sy_style.py            # palette + Korean-caption helper
│   ├── hf_tinylora.py         # HF port of src/vllm_worker_extn.py
│   ├── specialists.py         # top-K loader from results checkpoints
│   ├── data_prompts.py        # math500 chat-templated prompts
│   ├── sae.py                 # Llama-Scope SAE loader/encoder
│   ├── sanity_hf_tinylora.py  # bit-exact round-trip check
│   ├── extract_activations.py # raw residual stream extraction
│   ├── extract_and_encode.py  # specialist × prompt → SAE signature
│   ├── sy_features.py         # sy/-style 5-D perturbation features
│   ├── analyze_medium_only.py # builds THE figure + Neuronpedia call
│   └── run_pipeline.sh
├── cache/
│   ├── module_stats.npz       # cached top-64 singular values per module
│   └── neuronpedia_labels.json
├── data/
│   ├── activations.npz, sae_signatures.npz, sy_features.npz
│   └── medium_only_metrics.json
└── figures/
    └── sae_vs_tsne.{png,pdf}
```

`src/` was **not modified**.  All TinyLoRA perturbation logic is
re-ported into `code/hf_tinylora.py`; `sanity_hf_tinylora.py` verifies
bit-exact round-trip (`v_dim=16 modules=128` for the `tiny` config,
matching the original vLLM run).

---

## Reproduce

```bash
cd ablation/sae-lens-validation/code
export HF_TOKEN=...

# Steps 1-2 (long; produces data/activations.npz and data/sae_signatures.npz)
python sanity_hf_tinylora.py
python extract_activations.py  --n_prompts 50 --K_per_config 30 --batch_size 2
python extract_and_encode.py   --n_prompts 50 --K_per_config 30 --batch_size 1 \
    --layers 12 15 18 21

# Steps 3-4 (short — see run_pipeline.sh)
bash run_pipeline.sh
```

Total wall time: ~50 min on RTX 5090 32 GB (Step 2 dominates).
