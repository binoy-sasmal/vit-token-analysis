# ViT Token Analysis Toolkit

A toolkit for analyzing and visualizing **token importance and redundancy** in Vision Transformer (ViT) models at every transformer layer. This work investigates *which* image patches carry useful information at each depth - providing data-driven insight into where and how token pruning and merging strategies can be applied.

---

## Motivation

Vision Transformers split images into a fixed grid of patch tokens and process them through self-attention blocks with **O(N²) complexity** - doubling the number of tokens quadruples compute. Many efficient ViT variants (DynamicViT, EViT, ToMe, AViT) address this by pruning or merging tokens mid-network. But *which* tokens are actually redundant, and at *which* layers? This toolkit answers that empirically.

---

## Pipeline

```
ImageNet images
      │
      ▼
┌─────────────────────────────┐
│  Stage 1 · EXTRACTION       │  Register hooks on every transformer block.
│  extraction/                │  Run inference. Save all intermediate token
│  vit_token_extractor_hdf5   │  tensors to HDF5 (chunked, GPU-accelerated).
└──────────────┬──────────────┘
               │  token_data.h5
               ▼
┌─────────────────────────────┐
│  Stage 2 · TRAINING         │  Train one 4-layer MLP per ViT layer.
│  training/                  │  Each MLP predicts ImageNet class from a
│  vit_token_predictor_       │  single token - high confidence = important
│  distributed_trainer        │  token. Uses PyTorch DDP + AMP.
└──────────────┬──────────────┘
               │  token_predictor_model_level_N.pth  (×12)
               ▼
┌─────────────────────────────┐
│  Stage 3 · ANALYSIS &       │  Compute importance / redundancy scores.
│  VISUALIZATION              │  Generate line plots, bar charts, and
│  analysis/ + visualization/ │  brightness-encoded patch collages.
└─────────────────────────────┘
```

---

## Results

Experiments were run on the **ImageNet-1k validation set (50K images)**, processing approximately **9.8 million tokens per layer**.

### Token importance evolves clearly with depth

MLP-based importance scores show that early layers assign scattered importance, while deeper layers converge on semantically meaningful regions - in this example the bird's head and body:

![MLP importance collage across all 12 layers](assets/mlp_importance_collage.png)
*Brightness = importance score. Each panel is one transformer layer (1–12). Brighter patches were more sufficient for the model's classification decision when fed to a layer-specific MLP predictor.*

CLS-similarity importance shows a complementary view, with a characteristic **U-shaped pattern** - high importance tokens dip in the middle layers then recover:

![CLS importance collage across all 12 layers](assets/cls_importance_collage.png)
*Brightness = cosine similarity to the CLS token at that layer.*

### Token redundancy peaks at layer 6

Sum-redundancy scores reveal that tokens become most similar to each other around **layer 6**, then partially diverge again in later layers:

![Redundancy sum score line plot across layers](assets/redundancy_line_plot.png)
*Median and 25th–75th percentile band of sum-redundancy score per layer, ViT-S-16, ImageNet val.*

The stacked bar view (9.8M tokens per layer) shows the full token population at each depth:

![Redundancy sum score bar chart](assets/redundancy_bar_chart.png)

### Key cross-model findings

Comparing standard **ViT-S-16**, **DynamicViT-S-16** (pruning), and **ToMe-ViT-S-16** (merging):

| Observation | ViT | DynamicViT | ToMe-ViT |
|---|---|---|---|
| Peak redundancy layer | Layer 6 | Layer 6 (less pronounced) | Layer 6 (less pronounced) |
| Low-importance token reduction | Sharp drop after layer 9 | Stepwise before layers 4, 7, 10 | Gradual across all layers |
| High-importance token trend | U-shaped | U-shaped; pruning removes low-imp tokens | U-shaped; merging consolidates low-imp tokens |
| High redundancy in deep layers | Increases | Lower than ViT, esp. layers 9–12 | Significant reduction in final 2–3 layers |

> **Takeaway:** Token reduction variants (DynamicViT, ToMe) effectively remove/merge tokens that the MLP importance scores identify as low-importance, validating the scoring approach. Standard ViT retains all tokens - including many highly redundant ones - throughout most of the network.

---

## Repository Structure

```
vit-token-analysis/
│
├── assets/                    ← result images used in this README
│
├── extraction/
│   └── vit_token_extractor_hdf5.py        # Stage 1: extract & store per-layer tokens
│
├── training/
│   └── vit_token_predictor_distributed_trainer.py  # Stage 2: train per-layer MLP predictors
│
├── analysis/
│   ├── vit_model_inspector.py             # Inspect token counts & reductions per block
│   ├── vit_token_analysis_line.py         # Heuristic scores → line plots (percentile bands)
│   └── vit_token_distrib_bar.py           # Heuristic scores → stacked bar charts + Excel
│
├── visualization/
│   ├── vit_token_importance_mlp_bar.py    # MLP scores → stacked bar charts
│   ├── vit_token_importance_mlp_line.py   # MLP scores → line plots
│   ├── token_visualization_collages_vit_s_16.py   # Heuristic scores → patch collages
│   └── token_importance_mlp_collages_vit_s_16.py  # MLP scores → patch collages (+ JSON)
│
├── models.py                  # Checkpoint loading via timm
└── utils.py                   # Shared utilities
```

---

## Scoring Methods

All scores are normalized to **[0, 1]** for cross-layer comparability.

### Importance Scores

| Score | Method |
|---|---|
| **CLS cosine similarity** | Cosine similarity between each token and the CLS token. Higher = token is closer to the global image summary. |
| **MLP importance** | Softmax probability of the predicted class from a per-layer MLP that takes a single token as input. Higher = this token alone is more sufficient for the correct classification. |

### Redundancy Scores

| Score | Method |
|---|---|
| **Sum redundancy** | Normalized sum of pairwise cosine similarities with all other tokens. Higher = similar to many others. |
| **Max redundancy** | Normalized maximum pairwise cosine similarity (excluding self). Higher = has at least one near-duplicate. |
| **Absolute max redundancy** | Same as max, using \|cosine sim\|. Captures both positive and negative correlations. |

---

## Setup

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (required for Stage 2; recommended for Stages 1 and 3)
- ImageNet-1k dataset (or any large image folder)
- Pretrained ViT model weights (`.tar` checkpoint format)

### Installation

```bash
git clone https://github.com/binoy-sasmal/vit-token-analysis.git
cd vit-token-analysis
pip install -r requirements.txt
```

---

## Usage

All scripts are run from the **repo root** so that `import models` resolves correctly. Each script has a `Constants` section at the top - set the file paths and `TIMM_MODEL_NAME` there before running.

`TIMM_MODEL_NAME` should be a valid [timm](https://github.com/huggingface/timm) model identifier matching the architecture of your checkpoint, for example:

| Checkpoint | `TIMM_MODEL_NAME` |
|---|---|
| ViT-S/16 | `vit_small_patch16_224` |
| ViT-B/16 | `vit_base_patch16_224` |
| ViT-L/16 | `vit_large_patch16_224` |
| ViT-Ti/16 | `vit_tiny_patch16_224` |

### Stage 1 - Extract tokens

```bash
# Edit extraction/vit_token_extractor_hdf5.py → set IMAGE_PATH, WEIGHTS_PATH, HDF5_FILE
python extraction/vit_token_extractor_hdf5.py
```

Output: HDF5 file structured as `[image_name / level_N / (1, num_tokens, token_dim)]` per layer, plus `final_output` logits.

### Stage 2 - Train per-layer MLP predictors

```bash
# Edit training/vit_token_predictor_distributed_trainer.py → set HDF5_FILE, save_dir
python training/vit_token_predictor_distributed_trainer.py
```

Spawns one training process per GPU via `mp.spawn`. Saves `token_predictor_model_level_N.pth` for each layer. Uncomment additional `mp.spawn` calls in `main()` to cover all 12 layers.

### Stage 3a - Heuristic analysis (no trained MLPs required)

```bash
python analysis/vit_model_inspector.py       # token counts & reduction points per block
python analysis/vit_token_analysis_line.py   # importance + redundancy line plots
python analysis/vit_token_distrib_bar.py     # stacked bar charts + Excel export
```

### Stage 3b - MLP-based analysis (requires Stage 2 weights)

```bash
python visualization/vit_token_importance_mlp_bar.py       # bar charts
python visualization/vit_token_importance_mlp_line.py      # line plots + token counts
python visualization/token_visualization_collages_vit_s_16.py   # heuristic patch collages
python visualization/token_importance_mlp_collages_vit_s_16.py  # MLP patch collages + JSON
```

---

## Output Summary

| Script | Output files |
|---|---|
| `vit_model_inspector.py` | `.txt` - input/output token count per block, reduction locations |
| `vit_token_analysis_line.py` | 5 PNG line plots - importance & redundancy percentile bands per layer |
| `vit_token_distrib_bar.py` | 5 PNG stacked bar charts + `.xlsx` with raw counts per score range |
| `vit_token_importance_mlp_line.py` | 2 PNG line plots - MLP importance scores + token counts per layer |
| `vit_token_importance_mlp_bar.py` | 1 PNG stacked bar chart of MLP importance score distribution |
| `token_visualization_collages_vit_s_16.py` | PNG collages - patches dimmed/brightened by heuristic scores |
| `token_importance_mlp_collages_vit_s_16.py` | PNG collages + JSON per-token MLP importance scores per layer |

---

## Technical Highlights

- **HDF5 chunked pipeline** - processes ImageNet in 13K-image chunks with GPU cache clearing between chunks, handling datasets that exceed RAM.
- **Multi-GPU DDP training** - `mp.spawn` + NCCL backend; trains 12 independent MLPs (one per ViT layer) with all available GPUs.
- **Mixed-precision (AMP)** - `torch.amp.GradScaler` + `torch.amp.autocast` halves memory and improves throughput during MLP training.
- **Diverse batch sampling** - custom `DiverseBatchSampler` globally shuffles all token indices before batching, preventing per-image bias when training token-level classifiers.
- **Configurable RAM cache** - `CachedH5TokenDataset` preloads data up to a configurable GB limit; remaining reads use SWMR-safe HDF5 handles that are fork-safe for multi-worker DataLoader.
- **Dynamic token count tracking** - token counts vary per layer in pruning models; visualization scripts track and plot these explicitly to make reduction patterns visible.

---

## Supported Models

This toolkit works with any ViT model available through [timm](https://github.com/huggingface/timm). Set `TIMM_MODEL_NAME` in each script's `Constants` block to the timm identifier that matches your checkpoint's architecture. The analysis scripts hook into `model.blocks` and are compatible with any model that exposes that attribute.

---

## License

MIT
