# token_importance_mlp_collages_vit_s_16.py

"""
Token Importance MLP Collages for ViT-S-16

This script visualizes token importance in the ViT-S-16 (Vision Transformer Small with 16x16 patches) model
using MLP predictors. It generates collage visualizations that represent the importance of each token
across different layers of the model.

Key Features:
- Loads a pre-trained ViT-S-16 model and separate MLP predictors for each layer
- Processes images and extracts tokens from each ViT-S-16 layer
- Uses MLP predictors to calculate token importance scores
- Generates collage visualizations where patch brightness represents token importance
- Creates separate visualizations for each of the 12 layers in ViT-S-16
- Saves both visual (PNG) and numerical (JSON) representations of importance scores

Unique Aspects:
- MLP-based Importance Scoring: Uses separate MLP models for each layer to predict token importance
- Brightness-based Visualization: Represents token importance through patch brightness in collages
- Layer-wise Analysis: Generates visualizations for all 12 layers of ViT-S-16
- Dual Output: Provides both visual collages and raw importance scores in JSON format

Visualization Interpretation:
- Brighter patches indicate higher importance scores (more important tokens)
- Darker patches indicate lower importance scores (less important tokens)

Usage:
1. Ensure the following paths are correctly set:
   - IMAGE_PATH: Directory containing input images
   - SAVE_PATH: Base directory to save output visualizations
   - VIT_WEIGHTS_PATH: Path to the ViT-S-16 model weights
   - MLP_WEIGHTS_DIR: Directory containing pre-trained MLP model weights for each layer

2. Run the script from the repo root: python visualization/token_importance_mlp_collages_vit_s_16.py

Output:
- PNG files: Collage visualizations for each processed image
- JSON files: Raw importance scores for each token in each layer

Note: This script is specifically designed for the ViT-S-16 model and uses custom MLP predictors
for importance scoring. It is not directly applicable to other ViT variants without modifications.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt
import models
import torch.nn.functional as F

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/input/images'
SAVE_PATH = '/path/to/output/ViT-S-16/Patch_Viz/'
MODEL_NAME = 'ViT-S-16'
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for ViT-S-16
VIT_WEIGHTS_PATH = '/path/to/model_weights/ViT-S-16.tar'
MLP_WEIGHTS_DIR = '/path/to/mlp_weights/ViT-S/'
PATCH_SIZE = 16
GRID_SIZE = 14
IMAGE_SIZE = 224
IMPORTANCE_OUTPUT_DIR = os.path.join(SAVE_PATH, 'MLP_Importance_Images')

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
    """Load pre-trained MLP models for each ViT-S-16 layer."""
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

def load_vit_model(weights_path):
    """Load the ViT-S-16 model."""
    return models.load_model(weights_path, TIMM_MODEL_NAME)

def preprocess_image(image_path):
    """Preprocess an image for input to ViT-S-16."""
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert('RGB')
    return preprocess(image).unsqueeze(0)

def extract_tokens(vit_model, image):
    """Extract tokens from each layer of ViT-S-16."""
    outputs = {}
    hooks = []

    def create_hook(level):
        def hook(module, input, output):
            outputs[f'level_{level}'] = output
        return hook

    for level, layer in enumerate(vit_model.blocks, start=1):
        hook = layer.register_forward_hook(create_hook(level))
        hooks.append(hook)

    with torch.no_grad():
        final_output = vit_model(image)

    for hook in hooks:
        hook.remove()

    # Remove CLS token from each level's output
    for level, output in outputs.items():
        if output.dim() == 3:  # [batch, seq_len, hidden_dim]
            outputs[level] = output[:, 1:, :]
        elif output.dim() == 2:  # [batch, hidden_dim]
            outputs[level] = output.unsqueeze(1)

    return outputs, final_output

def calculate_importance_scores(tokens, mlp_models, predicted_class):
    """Calculate importance scores using MLP predictors."""
    importance_scores = {}
    for level, level_tokens in tokens.items():
        mlp_model = mlp_models[int(level.split('_')[1])]
        with torch.no_grad():
            logits = mlp_model(level_tokens[0])
            probabilities = F.softmax(logits, dim=1)
            scores = probabilities[:, predicted_class].cpu().numpy()

        # Normalize scores
        if np.ptp(scores) == 0:
            normalized_scores = np.ones_like(scores)
        else:
            normalized_scores = (scores - np.min(scores)) / np.ptp(scores)

        importance_scores[level] = [
            {"index": i+1, "score": round(float(score), 3)}
            for i, score in enumerate(normalized_scores)
        ]
    return importance_scores

def adjust_patch_brightness(patch, score):
    """Adjust patch brightness based on importance score."""
    enhancer = ImageEnhance.Brightness(patch)
    factor = score  # Brighter for higher importance scores
    patch = enhancer.enhance(factor)
    return patch

def create_patches(image, patch_size, grid_size):
    """Create patches from the input image."""
    patches = []
    for i in range(grid_size):
        for j in range(grid_size):
            left = j * patch_size
            upper = i * patch_size
            right = left + patch_size
            lower = upper + patch_size
            patch = image.crop((left, upper, right, lower))
            patches.append(patch)
    return patches

def visualize_collage(image_path, vit_model, mlp_models, output_dir):
    """Create and save collage visualization and importance scores."""
    image = preprocess_image(image_path)
    tokens, final_output = extract_tokens(vit_model, image)
    predicted_class = final_output.argmax(dim=1).item()
    importance_scores = calculate_importance_scores(tokens, mlp_models, predicted_class)

    fig, axs = plt.subplots(3, 4, figsize=(20, 15))
    axs = axs.flatten()

    original_image = Image.open(image_path).convert('RGB')
    original_image = original_image.resize((256, 256)).crop((16, 16, 240, 240))  # Center crop to 224x224
    patches = create_patches(original_image, PATCH_SIZE, GRID_SIZE)

    for i in range(12):
        level = f'level_{i+1}'
        scores = [item['score'] for item in importance_scores[level]]

        collage_image = Image.new('RGB', (GRID_SIZE * PATCH_SIZE, GRID_SIZE * PATCH_SIZE))
        for idx, patch in enumerate(patches):
            adjusted_patch = adjust_patch_brightness(patch, scores[idx])
            x = (idx % GRID_SIZE) * PATCH_SIZE
            y = (idx // GRID_SIZE) * PATCH_SIZE
            collage_image.paste(adjusted_patch, (x, y))

        ax = axs[i]
        ax.imshow(collage_image)
        ax.axis('off')
        ax.set_title(f'Level {i+1}', fontsize=12)

    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # Save the visualization
    vis_save_file = os.path.join(output_dir, f"{base_name}_mlp_importance_collage.png")
    plt.savefig(vis_save_file, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)

    # Save the JSON file with importance scores
    json_save_file = os.path.join(output_dir, f"{base_name}_mlp_importance_scores.json")
    with open(json_save_file, 'w') as f:
        json.dump(importance_scores, f, indent=2)

    return importance_scores

def main():
    """Main function to process images and generate visualizations."""
    os.makedirs(SAVE_PATH, exist_ok=True)
    os.makedirs(IMPORTANCE_OUTPUT_DIR, exist_ok=True)

    vit_model = load_vit_model(VIT_WEIGHTS_PATH)
    mlp_models = load_mlp_models(MLP_WEIGHTS_DIR)

    image_files = [f for f in os.listdir(IMAGE_PATH) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for image_file in image_files:
        image_path = os.path.join(IMAGE_PATH, image_file)
        importance_scores = visualize_collage(image_path, vit_model, mlp_models, IMPORTANCE_OUTPUT_DIR)
        print(f"Processed {image_file}")
        print(f"Importance scores saved for {image_file}")

if __name__ == '__main__':
    main()
