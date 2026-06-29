# vit_token_importance_mlp_bar.py

"""
ViT Token Importance Analyzer: MLP-based Stacked Bar Charts

This script analyzes the importance of tokens in Vision Transformer (ViT) models,
using pre-trained MLP predictors. It generates stacked bar charts to visualize the
distribution of token importance scores across different layers of the model.

Key Features:
- Uses pre-trained MLP models to predict token importance at each ViT layer
- Generates stacked bar charts for token importance distribution
- Processes images in batches for efficient analysis
- Specifically designed for dynamic ViT variants

Unique Aspects:
- MLP-based Importance Scoring: Uses separate MLP models for each layer to predict
  token importance, unlike other methods that might use direct ViT outputs.
- Stacked Bar Visualization: Presents results as stacked bar charts, showing the
  distribution of tokens across different importance score ranges for each layer.
- Softmax-based Probability: Calculates importance based on the softmax probability
  of the predicted class, providing a different perspective from other scoring methods.

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - MODEL_NAME: Name of the ViT model (e.g., 'DynamicViT-S-16')
   - TOME_VIT_WEIGHTS_PATH: Path to the ViT model weights
   - MLP_WEIGHTS_DIR: Directory containing pre-trained MLP model weights
   - PLOTS_DIR: Directory to save output plots
   - BATCH_SIZE: Number of images to process in each batch

2. Run the script from the repo root: python visualization/vit_token_importance_mlp_bar.py

Output:
- A stacked bar chart (PNG file) named 'mlp_importance_bar_viz.png', showing the
  distribution of token importance scores across different layers of the ViT model
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import models
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import logging
import torch.nn.functional as F

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/imagenet/val'
MODEL_NAME = 'DynamicViT-S-16'              # display label used in plot titles
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for the base architecture
TOME_VIT_WEIGHTS_PATH = '/path/to/model_weights/DynamicViT-S-16.tar'
MLP_WEIGHTS_DIR = '/path/to/mlp_weights/DynamicVit/'
PLOTS_DIR = '/path/to/output/Bar_Viz'
BATCH_SIZE = 64

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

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

def preprocess_image(image_path):
    """Preprocess an image for input to the ViT model."""
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert('RGB')
    return preprocess(image).unsqueeze(0)

def extract_tokens(tome_vit_model, image):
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
        final_output = tome_vit_model(image)

    for hook in hooks:
        hook.remove()

    for level, output in outputs.items():
        if output.dim() == 3:
            outputs[level] = output
        elif output.dim() == 2:
            outputs[level] = output.unsqueeze(1)

    return outputs, final_output

def calculate_importance_scores(tokens, mlp_models, predicted_class):
    """Calculate importance scores for tokens using MLP predictors."""
    importance_scores = {}
    for level, level_tokens in tokens.items():
        mlp_model = mlp_models[int(level.split('_')[1])]
        with torch.no_grad():
            logits = mlp_model(level_tokens[0])
            probabilities = F.softmax(logits, dim=1)
            scores = probabilities[:, predicted_class].cpu().numpy()

        min_score, max_score = np.min(scores), np.max(scores)
        if min_score == max_score:
            normalized_scores = np.full_like(scores, 0.5)
        else:
            normalized_scores = (scores - min_score) / (max_score - min_score)

        importance_scores[level] = normalized_scores
    return importance_scores

def categorize_scores(scores):
    """Categorize scores into four ranges."""
    return [
        (scores >= 0.75).sum(),
        ((scores >= 0.5) & (scores < 0.75)).sum(),
        ((scores >= 0.25) & (scores < 0.5)).sum(),
        (scores < 0.25).sum()
    ]

def plot_stacked_bar(data, title, filename):
    """Create and save a stacked bar plot of token importance distribution."""
    logging.info(f"Creating stacked bar plot: {title}")
    num_levels = len(data)
    labels = list(range(1, num_levels + 1))
    data_stack = np.array(data).T

    colors = ['#7cb5ec', '#f7a35c', '#90ed7d', '#e4717a']
    labels_legend = ['>=0.75', '0.5 to 0.75', '0.25 to 0.5', '<=0.25']

    fig, ax = plt.subplots(figsize=(15, 8))
    bottom = np.zeros(num_levels)

    for i, row in enumerate(data_stack):
        bars = ax.bar(labels, row, bottom=bottom, label=labels_legend[i], color=colors[i])

        for j, bar in enumerate(bars):
            height = bar.get_height()
            if height > 0:
                if height >= 1_000_000:
                    text = f'{height/1_000_000:.1f}M'
                elif height >= 1_000:
                    text = f'{height/1_000:.1f}K'
                else:
                    text = str(int(height))
                ax.text(bar.get_x() + bar.get_width()/2., bottom[j] + height/2,
                        text, ha='center', va='center', rotation=0, fontsize=8, color='black')

        bottom += row

    ax.set_title(f"{MODEL_NAME}\nMLP {title}", fontsize=16)
    ax.set_xlabel('Depth in Model', fontsize=12)
    ax.set_ylabel('Number of Tokens', fontsize=12)
    ax.legend(title='Score Range', title_fontsize='12', fontsize='10', loc='upper left', bbox_to_anchor=(1, 1))

    max_value = np.sum(data_stack, axis=0).max()
    if max_value >= 1_000_000:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1_000_000:.1f}M'))
        ax.set_ylabel('Number of Tokens (Millions)', fontsize=12)
    elif max_value >= 1_000:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1_000:.0f}K'))
        ax.set_ylabel('Number of Tokens (Thousands)', fontsize=12)

    ax.set_facecolor('#f0f0f0')
    plt.tight_layout()

    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Plot saved as {filename}")

def process_images(image_path, tome_vit_model, mlp_models):
    """Process images in batches and calculate token importance scores."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tome_vit_model = tome_vit_model.to(device)
    mlp_models = {k: v.to(device) for k, v in mlp_models.items()}

    image_files = [f for f in os.listdir(image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_images = len(image_files)

    accumulated_scores = None
    processed_images = 0

    for i in tqdm(range(0, total_images, BATCH_SIZE), desc="Processing batches"):
        batch_files = image_files[i:i+BATCH_SIZE]
        batch_images = torch.cat([preprocess_image(os.path.join(image_path, img)) for img in batch_files]).to(device)
        current_batch_size = len(batch_files)

        try:
            with torch.no_grad():
                batch_tokens, batch_outputs = extract_tokens(tome_vit_model, batch_images)
                batch_predictions = batch_outputs.argmax(dim=1)

            batch_scores = []
            for j in range(current_batch_size):
                image_tokens = {k: v[j:j+1] for k, v in batch_tokens.items()}
                predicted_class = batch_predictions[j].item()
                importance_scores = calculate_importance_scores(image_tokens, mlp_models, predicted_class)

                categorized_scores = [
                    categorize_scores(scores)
                    for scores in importance_scores.values()
                ]
                batch_scores.append(categorized_scores)

            batch_scores = np.array(batch_scores)
            if accumulated_scores is None:
                accumulated_scores = batch_scores.sum(axis=0)
            else:
                accumulated_scores += batch_scores.sum(axis=0)

            processed_images += current_batch_size
            logging.info(f"Processed {processed_images}/{total_images} images")

        except Exception as e:
            logging.error(f"Error processing batch starting with {batch_files[0]}: {str(e)}")
            continue

    if accumulated_scores is not None:
        plot_filename = "mlp_importance_bar_viz.png"
        plot_stacked_bar(accumulated_scores, "Importance Score Distribution Across All Images", plot_filename)
    else:
        logging.error("No scores were accumulated. Unable to create plot.")

def main():
    """Main function to orchestrate the token importance analysis process."""
    logging.info("Starting the importance score analysis")
    tome_vit_model = load_tome_vit_model(TOME_VIT_WEIGHTS_PATH)
    mlp_models = load_mlp_models(MLP_WEIGHTS_DIR)
    process_images(IMAGE_PATH, tome_vit_model, mlp_models)
    logging.info("Analysis completed")

if __name__ == '__main__':
    main()
