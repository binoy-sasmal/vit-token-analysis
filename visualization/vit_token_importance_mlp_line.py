# vit_token_importance_mlp_line.py

"""
ViT Token Importance Analyzer: MLP-based Line Plots

This script analyzes the importance of tokens in Vision Transformer (ViT) models,
using pre-trained MLP predictors. It generates line plots to visualize the distribution
of token importance scores and token counts across different layers of the model.

Key Features:
- Uses pre-trained MLP models to predict token importance at each ViT layer
- Generates two types of line plots:
  1. Token Importance Scores: Shows median and 25th-75th percentile range across layers
  2. Token Counts: Displays the number of tokens at each layer
- Processes images in batches for efficient analysis
- Specifically designed for dynamic ViT variants

Unique Aspects:
- MLP-based Importance Scoring: Uses separate MLP models for each layer to predict
  token importance, unlike methods that might use direct ViT outputs.
- Line Plot Visualization: Presents results as line plots, showing the trend of
  importance scores and token counts across model depth.
- Percentile Representation: Uses median and percentile ranges to represent the
  distribution of importance scores, providing a comprehensive view of token behavior.

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - MODEL_NAME: Name of the ViT model (e.g., 'DynamicViT-S-16')
   - TOME_VIT_WEIGHTS_PATH: Path to the ViT model weights
   - MLP_WEIGHTS_DIR: Directory containing pre-trained MLP model weights
   - PLOTS_DIR: Directory to save output plots
   - BATCH_SIZE: Number of images to process in each batch
   - NUM_WORKERS: Number of worker processes for data loading

2. Run the script from the repo root: python visualization/vit_token_importance_mlp_line.py

Output:
- Two line plot PNG files:
  1. 'mlp_importance_scores_line_viz.png': Importance scores across model depth
  2. 'token_counts.png': Token counts across model depth
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import models
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import logging
from torch.utils.data import Dataset, DataLoader

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/imagenet/val'
MODEL_NAME = 'DynamicViT-S-16'              # display label used in plot titles
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for the base architecture
TOME_VIT_WEIGHTS_PATH = '/path/to/model_weights/DynamicViT-S-16.tar'
MLP_WEIGHTS_DIR = '/path/to/mlp_weights/DynamicVit/'
PLOTS_DIR = '/path/to/output/Line_Viz/'
BATCH_SIZE = 64
NUM_WORKERS = 4

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ImageDataset(Dataset):
    """Custom Dataset for loading images."""
    def __init__(self, image_dir, transform):
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        return self.transform(image)

def load_tome_vit_model(weights_path):
    """Load and prepare the ViT model."""
    return models.load_model(weights_path, TIMM_MODEL_NAME)

class TokenPredictor(nn.Module):
    """MLP model for predicting token importance."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TokenPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.dropout(x)
        return self.fc4(x)

def load_mlp_models(weights_dir):
    """Load pre-trained MLP models for each ViT layer."""
    mlp_models = {}
    for level in range(1, 13):
        model_path = os.path.join(weights_dir, f'token_predictor_model_level_{level}.pth')
        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        input_dim = state_dict['fc1.weight'].shape[1]
        hidden_dim = state_dict['fc1.weight'].shape[0]
        output_dim = state_dict['fc4.weight'].shape[0]
        model = TokenPredictor(input_dim, hidden_dim, output_dim)
        model.load_state_dict(state_dict)
        model.eval()
        mlp_models[level] = model
    return mlp_models

def extract_tokens(tome_vit_model, images):
    """Extract tokens from each layer of the ViT model."""
    outputs = {}
    hooks = []

    def create_hook(level):
        def hook(module, input, output):
            outputs[f'level_{level}'] = output
        return hook

    for level, layer in enumerate(tome_vit_model.blocks, start=1):
        hook = layer.register_forward_hook(create_hook(level))
        hooks.append(hook)

    with torch.no_grad():
        final_output = tome_vit_model(images)

    for hook in hooks:
        hook.remove()

    return outputs, final_output

def calculate_importance_scores(tokens, mlp_models, predicted_classes):
    """Calculate importance scores for tokens using MLP predictors."""
    importance_scores = {f'level_{i}': [] for i in range(1, 13)}
    for level, level_tokens in tokens.items():
        mlp_model = mlp_models[int(level.split('_')[1])]
        with torch.no_grad():
            logits = mlp_model(level_tokens)
            probabilities = F.softmax(logits, dim=2)
            scores = probabilities[torch.arange(probabilities.size(0)), :, predicted_classes].cpu().numpy()

        min_scores, max_scores = np.min(scores, axis=1, keepdims=True), np.max(scores, axis=1, keepdims=True)
        normalized_scores = np.where(min_scores == max_scores,
                                     0.5,
                                     (scores - min_scores) / (max_scores - min_scores))

        importance_scores[level].extend(normalized_scores)
    return importance_scores

def process_images(image_path, tome_vit_model, mlp_models):
    """Process images in batches and calculate token importance scores."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tome_vit_model = tome_vit_model.to(device)
    mlp_models = {k: v.to(device) for k, v in mlp_models.items()}

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = ImageDataset(image_path, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    all_scores = {f'level_{i}': [] for i in range(1, 13)}

    for batch_images in tqdm(dataloader, desc="Processing batches"):
        batch_images = batch_images.to(device)

        try:
            with torch.no_grad():
                batch_tokens, batch_outputs = extract_tokens(tome_vit_model, batch_images)
                batch_predictions = batch_outputs.argmax(dim=1)

            importance_scores = calculate_importance_scores(batch_tokens, mlp_models, batch_predictions)

            for level, scores in importance_scores.items():
                all_scores[level].extend(scores)

        except Exception as e:
            logging.error(f"Error processing batch: {str(e)}")
            continue

    return all_scores

def plot_importance_scores(all_scores):
    """Create and save line plots for importance scores and token counts."""
    num_levels = len(all_scores)
    x = list(range(1, num_levels + 1))

    median_scores = []
    percentile_25 = []
    percentile_75 = []
    token_counts = []

    for scores in all_scores.values():
        concatenated_scores = np.concatenate(scores)
        median_scores.append(np.median(concatenated_scores))
        percentile_25.append(np.percentile(concatenated_scores, 25))
        percentile_75.append(np.percentile(concatenated_scores, 75))
        token_counts.append(len(concatenated_scores) // len(scores))

    # Plot 1: Importance Scores
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(x, median_scores, label='Median', color='#1f77b4', linewidth=2)
    ax1.fill_between(x, percentile_25, percentile_75, alpha=0.2, color='#1f77b4', label='25th-75th percentile')
    ax1.set_xlabel('Depth in Model', fontsize=12)
    ax1.set_ylabel('Importance Score', fontsize=12)
    ax1.set_ylim(0, 1)
    ax1.set_xticks(x)
    ax1.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1, 1))
    ax1.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'{MODEL_NAME}\nMLP Importance Scores Across Model Depth', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'mlp_importance_scores_line_viz.png'), dpi=300, bbox_inches='tight')
    plt.close(fig1)

    # Plot 2: Token Counts
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.plot(x, token_counts, label='Token Count', color='#ff7f0e', linewidth=2)
    ax2.set_xlabel('Depth in Model', fontsize=12)
    ax2.set_ylabel('Number of Tokens', fontsize=12)
    ax2.set_xticks(x)
    ax2.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1, 1))
    ax2.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'{MODEL_NAME}\nToken Counts Across Model Depth', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'token_counts.png'), dpi=300, bbox_inches='tight')
    plt.close(fig2)

    logging.info("Plots saved as mlp_importance_scores_line_viz.png and token_counts.png")

def main():
    """Main function to orchestrate the MLP-based token importance analysis and line plot generation."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    logging.info("Starting the MLP-based importance score analysis for line plot visualization")
    tome_vit_model = load_tome_vit_model(TOME_VIT_WEIGHTS_PATH)
    mlp_models = load_mlp_models(MLP_WEIGHTS_DIR)
    all_scores = process_images(IMAGE_PATH, tome_vit_model, mlp_models)
    plot_importance_scores(all_scores)
    logging.info("MLP-based analysis and line plot generation completed")

if __name__ == '__main__':
    main()
