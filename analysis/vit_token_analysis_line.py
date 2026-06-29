# vit_token_analysis_line.py

"""
ViT Token Analysis with Detailed Line Plots

This script performs an in-depth analysis of token behavior in Vision Transformer (ViT) models,
including dynamic variants. It processes images in batches, calculates various token metrics,
and visualizes the results using detailed line plots.

Key Features:
- Supports batch processing of images for efficient analysis
- Calculates token importance and three types of redundancy scores
- Generates four types of line plots:
  1. Importance Score Percentiles: Shows how token importance (similarity to CLS token)
     varies across model depth.
  2. Sum Redundancy Score Percentiles: Illustrates token redundancy based on the sum of
     cosine similarities with other tokens.
  3. Max Redundancy Score Percentiles: Depicts token redundancy using the maximum
     cosine similarity with other tokens.
  4. Absolute Max Redundancy Score Percentiles: Represents token redundancy using the
     absolute maximum cosine similarity.
- Creates a Token Count plot: Shows the average number of tokens at each layer, crucial for
  analyzing dynamic ViT models.
- All plots display the median (50th percentile) as a line and the 25th-75th percentile
  range as a shaded area, providing a comprehensive view of token behavior across the model.

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - MODEL_NAME: Name of the ViT model
   - WEIGHTS_PATH: Path to the model weights file
   - SAVE_PATH: Directory to save output plots
   - BATCH_SIZE: Number of images to process in each batch
   - NUM_WORKERS: Number of worker processes for data loading

2. Run the script from the repo root: python analysis/vit_token_analysis_line.py

Output:
- Five line plots saved as PNG files in the specified SAVE_PATH:
  1. importance_percentiles.png: Token importance distribution across layers
  2. sum_redundancy_percentiles.png: Sum-based redundancy distribution
  3. max_redundancy_percentiles.png: Max-based redundancy distribution
  4. abs_max_redundancy_percentiles.png: Absolute max-based redundancy distribution
  5. token_count_distribution.png: Average token count per layer

Interpretation:
- Importance plots show how token relevance changes through the model.
- Redundancy plots indicate how similar tokens are to each other at different depths.
- Token count plots are particularly useful for dynamic ViT models to visualize token reduction.
- Higher values in importance plots and lower values in redundancy plots generally
  indicate more effective token utilization.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import models
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/imagenet/val'
MODEL_NAME = 'DynamicViT-S-16'              # display label used in plot titles
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for the base architecture
WEIGHTS_PATH = '/path/to/model_weights/DynamicViT-S-16.tar'
SAVE_PATH = '/path/to/output/Line_Viz'
BATCH_SIZE = 64
NUM_WORKERS = 4

class ImageDataset(Dataset):
    """Custom Dataset for loading images."""
    def __init__(self, image_path, transform):
        self.image_path = image_path
        self.transform = transform
        self.image_files = [f for f in os.listdir(image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_file = self.image_files[idx]
        image = Image.open(os.path.join(self.image_path, image_file)).convert('RGB')
        return self.transform(image)


def normalize_scores(scores):
    """Normalize an array of scores to [0, 1]."""
    min_score = np.min(scores)
    max_score = np.max(scores)
    if min_score == max_score:
        return np.ones_like(scores)
    return (scores - min_score) / (max_score - min_score)

def calculate_importance_scores(tokens):
    """Calculate token importance as cosine similarity with the CLS token."""
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    cls_tokens = tokens[:, 0]
    similarities = np.array([cosine_similarity(t[1:], c.reshape(1, -1)) for t, c in zip(tokens, cls_tokens)])
    return np.array([normalize_scores(s.flatten()) for s in similarities])

def calculate_redundancy_scores_sum(tokens):
    """Calculate redundancy scores using the normalized sum of pairwise cosine similarities."""
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    redundancy_scores = np.sum(similarities, axis=2) - 1
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def calculate_redundancy_scores_max(tokens):
    """Calculate redundancy scores using the maximum pairwise cosine similarity."""
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    mask = np.eye(similarities.shape[1], dtype=bool)
    similarities[:, mask] = -np.inf
    redundancy_scores = np.max(similarities, axis=2)
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def calculate_redundancy_scores_absolute_max(tokens):
    """Calculate redundancy scores using the absolute maximum pairwise cosine similarity."""
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    mask = np.eye(similarities.shape[1], dtype=bool)
    similarities[:, mask] = 0
    redundancy_scores = np.max(np.abs(similarities), axis=2)
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def extract_and_analyze_tokens(model, dataloader, device):
    """Extract tokens from every layer and compute all score types."""
    all_scores = {
        'importance': [],
        'sum_redundancy': [],
        'max_redundancy': [],
        'abs_max_redundancy': []
    }
    token_counts = []

    for batch in tqdm(dataloader, desc="Processing batches"):
        batch = batch.to(device)

        with torch.no_grad():
            outputs = {}

            def create_hook(level):
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        output = output[0]
                    outputs[f'level_{level}'] = output
                return hook

            hooks = [layer.register_forward_hook(create_hook(level))
                     for level, layer in enumerate(model.blocks, start=1)]

            _ = model(batch)

            for hook in hooks:
                hook.remove()

        batch_importance = []
        batch_sum_red = []
        batch_max_red = []
        batch_abs_red = []
        batch_counts = []

        for level_key, tokens in outputs.items():
            tokens_np = tokens.cpu().numpy()
            batch_importance.append(calculate_importance_scores(tokens_np))
            batch_sum_red.append(calculate_redundancy_scores_sum(tokens_np))
            batch_max_red.append(calculate_redundancy_scores_max(tokens_np))
            batch_abs_red.append(calculate_redundancy_scores_absolute_max(tokens_np))
            batch_counts.append(tokens_np.shape[1])

        all_scores['importance'].append(batch_importance)
        all_scores['sum_redundancy'].append(batch_sum_red)
        all_scores['max_redundancy'].append(batch_max_red)
        all_scores['abs_max_redundancy'].append(batch_abs_red)
        token_counts.append(batch_counts)

    return all_scores, token_counts

def plot_percentiles(scores_per_layer, title, filename):
    """Plot median ± IQR line plot for a score type across layers."""
    medians, p25s, p75s = [], [], []
    for layer_scores in scores_per_layer:
        flat = np.concatenate(layer_scores)
        medians.append(np.median(flat))
        p25s.append(np.percentile(flat, 25))
        p75s.append(np.percentile(flat, 75))

    x = list(range(1, len(medians) + 1))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, medians, linewidth=2, label='Median')
    ax.fill_between(x, p25s, p75s, alpha=0.2, label='25th-75th percentile')
    ax.set_xlabel('Depth in Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'{MODEL_NAME}\n{title}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_PATH, filename), dpi=300, bbox_inches='tight')
    plt.close()

def plot_token_counts(token_counts, filename):
    """Plot average token count per layer (reveals dynamic token reduction)."""
    avg_counts = np.mean(token_counts, axis=0)
    x = list(range(1, len(avg_counts) + 1))
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, avg_counts, linewidth=2, color='orange', label='Avg token count')
    ax.set_xlabel('Depth in Model', fontsize=12)
    ax.set_ylabel('Average Number of Tokens', fontsize=12)
    ax.set_xticks(x)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'{MODEL_NAME}\nAverage Token Count per Layer', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_PATH, filename), dpi=300, bbox_inches='tight')
    plt.close()

def main():
    os.makedirs(SAVE_PATH, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = models.load_model(WEIGHTS_PATH, TIMM_MODEL_NAME)
    model = model.to(device)

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = ImageDataset(IMAGE_PATH, preprocess)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)

    all_scores, token_counts = extract_and_analyze_tokens(model, dataloader, device)

    num_levels = len(all_scores['importance'][0])

    # Reorganize: [level][batch] -> scores per layer
    def gather_by_level(score_list):
        by_level = [[] for _ in range(num_levels)]
        for batch in score_list:
            for lvl_idx, lvl_scores in enumerate(batch):
                by_level[lvl_idx].extend(lvl_scores)
        return by_level

    plot_percentiles(gather_by_level(all_scores['importance']),
                     'Token Importance Score Percentiles', 'importance_percentiles.png')
    plot_percentiles(gather_by_level(all_scores['sum_redundancy']),
                     'Sum Redundancy Score Percentiles', 'sum_redundancy_percentiles.png')
    plot_percentiles(gather_by_level(all_scores['max_redundancy']),
                     'Max Redundancy Score Percentiles', 'max_redundancy_percentiles.png')
    plot_percentiles(gather_by_level(all_scores['abs_max_redundancy']),
                     'Absolute Max Redundancy Score Percentiles', 'abs_max_redundancy_percentiles.png')
    plot_token_counts(token_counts, 'token_count_distribution.png')

    print(f"All plots saved to {SAVE_PATH}")

if __name__ == '__main__':
    main()
