# token_visualization_collages_vit_s_16.py

"""
Token Visualization Collages for ViT-S-16: Importance and Redundancy

This script is specifically designed for the ViT-S-16 (Vision Transformer Small with 16x16 patches) model.
It visualizes token importance and redundancy across different layers of the model using patch collages.

Key Features:
- Loads a pre-trained ViT-S-16 model
- Processes a set of images and extracts tokens from each layer
- Calculates token importance based on similarity to the CLS token
- Computes token redundancy using three methods: sum, max, and absolute max of cosine similarities
- Generates collage visualizations for both importance and redundancy scores
- Creates separate visualizations for each layer of the ViT-S-16 model

Unique Aspects:
- Specific to ViT-S-16: Tailored for the architecture of ViT-S-16, not applicable to other ViT variants
- Patch-based Visualization: Uses 16x16 patches to create collages, aligning with ViT-S-16's patch size
- Multi-method Redundancy: Provides three different methods for calculating redundancy scores
- Layer-wise Analysis: Generates visualizations for each of the 12 layers in ViT-S-16

Visualization Interpretation:
- Importance Score: Higher importance scores are represented by brighter patches
- Redundancy Score: More redundant tokens (higher redundancy scores) are represented by darker patches

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - SAVE_PATH: Base directory to save output visualizations
   - WEIGHTS_PATH: Path to the ViT-S-16 model weights
   - PATCH_SIZE: Set to 16 for ViT-S-16
   - GRID_SIZE: Set to 14 for ViT-S-16 (224x224 image with 16x16 patches)

2. Run the script from the repo root: python visualization/token_visualization_collages_vit_s_16.py

Output:
- Importance collage images: Saved in the 'Importance_Images' subdirectory
  (Brighter patches indicate higher importance)
- Redundancy collage images: Saved in the 'Redundancy_Images' subdirectory
  (Darker patches indicate higher redundancy)
  Separate images are generated for each redundancy calculation method

Note: This script is exclusively for the ViT-S-16 model and is not compatible with other ViT variants
or architectures.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt
import models

# Constants (Specific to ViT-S-16)
IMAGE_PATH = '/path/to/input/images'
SAVE_PATH = '/path/to/output/ViT-S-16/Patch_Viz/'
MODEL_NAME = 'ViT-S-16'
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for ViT-S-16
WEIGHTS_PATH = '/path/to/model_weights/ViT-S-16.tar'
PATCH_SIZE = 16  # ViT-S-16 uses 16x16 patches
GRID_SIZE = 14   # 224x224 image with 16x16 patches results in a 14x14 grid
IMAGE_SIZE = 224
IMPORTANCE_OUTPUT_DIR = os.path.join(SAVE_PATH, 'Importance_Images')
REDUNDANCY_OUTPUT_DIR = os.path.join(SAVE_PATH, 'Redundancy_Images')


def load_vit_model(weights_path):
    """Load the ViT-S-16 model."""
    return models.load_model(weights_path, TIMM_MODEL_NAME)

def preprocess_images(image_path: str, num_images: int = 12):
    """Preprocess images for input to ViT-S-16."""
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_files = [f for f in os.listdir(image_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:num_images]
    images = []
    for image_file in image_files:
        image = Image.open(os.path.join(image_path, image_file)).convert('RGB')
        image = preprocess(image).unsqueeze(0)
        images.append((image_file, image))
    return images

def extract_tokens(model, images):
    """Extract tokens from each layer of ViT-S-16."""
    tokens = {}
    with torch.no_grad():
        for image_name, image in images:
            print(f"Extracting tokens for {image_name}")
            start_time = time.time()
            outputs = {}
            hooks = []

            def create_hook(level):
                def hook(module, input, output):
                    outputs[f'level_{level}'] = output.detach().cpu().numpy()
                return hook

            for level, layer in enumerate(model.blocks, start=1):
                hook = layer.register_forward_hook(create_hook(level))
                hooks.append(hook)

            _ = model(image)  # Forward pass

            for hook in hooks:
                hook.remove()

            tokens[image_name] = outputs
            print(f"Time taken to extract tokens for {image_name}: {time.time() - start_time:.2f} seconds")
    return tokens

def normalize_scores(scores):
    """Normalize scores to range [0, 1]."""
    min_score = np.min(scores)
    max_score = np.max(scores)
    if min_score == max_score:
        return np.ones_like(scores)
    return (scores - min_score) / (max_score - min_score)

def calculate_redundancy_scores_sum(tokens: np.ndarray):
    """Calculate redundancy scores using sum of cosine similarities."""
    tokens = tokens.reshape(-1, tokens.shape[-1])
    tokens = tokens[1:]  # Remove CLS token
    similarities = cosine_similarity(tokens)
    redundancy_scores = np.sum(similarities, axis=1) - 1
    return normalize_scores(redundancy_scores)

def calculate_redundancy_scores_max(tokens: np.ndarray):
    """Calculate redundancy scores using maximum cosine similarity."""
    tokens = tokens.reshape(-1, tokens.shape[-1])
    tokens = tokens[1:]  # Remove CLS token
    similarities = cosine_similarity(tokens)
    mask = np.eye(similarities.shape[0], dtype=bool)
    similarities[mask] = -np.inf
    redundancy_scores = np.max(similarities, axis=1)
    return normalize_scores(redundancy_scores)

def calculate_redundancy_scores_absolute_max(tokens: np.ndarray):
    """Calculate redundancy scores using absolute maximum cosine similarity."""
    tokens = tokens.reshape(-1, tokens.shape[-1])
    tokens = tokens[1:]  # Remove CLS token
    similarities = cosine_similarity(tokens)
    mask = np.eye(similarities.shape[0], dtype=bool)
    similarities[mask] = 0
    redundancy_scores = np.max(np.abs(similarities), axis=1)
    return normalize_scores(redundancy_scores)

def calculate_importance_scores(tokens: np.ndarray):
    """Calculate importance scores based on similarity to CLS token."""
    cls_token = tokens[:, 0, :]
    importance_scores = []
    for i in range(tokens.shape[0]):
        similarities = cosine_similarity(tokens[i, 1:], cls_token[i].reshape(1, -1)).flatten()
        importance_scores.append(normalize_scores(similarities))
    return np.array(importance_scores)

def adjust_patch_brightness(patch, score, score_type):
    """
    Adjust patch brightness based on score.
    For importance: higher score = brighter patch.
    For redundancy: higher score = darker patch.
    """
    enhancer = ImageEnhance.Brightness(patch)
    factor = 1 - score if score_type == 'redundancy' else score
    return enhancer.enhance(factor)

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

def visualize_collage(tokens, output_dir, score_type, redundancy_method=None):
    """Create and save collage visualizations for each image and layer."""
    for image_name, levels in tokens.items():
        fig, axs = plt.subplots(3, 4, figsize=(20, 15))
        axs = axs.flatten()

        for i in range(12):  # ViT-S-16 has 12 layers
            level = f'level_{i+1}'
            if level in levels:
                level_tokens = np.array(levels[level])

                if score_type == 'redundancy':
                    if redundancy_method == 'sum':
                        scores = calculate_redundancy_scores_sum(level_tokens)
                    elif redundancy_method == 'max':
                        scores = calculate_redundancy_scores_max(level_tokens)
                    elif redundancy_method == 'absolute_max':
                        scores = calculate_redundancy_scores_absolute_max(level_tokens)
                else:
                    scores = calculate_importance_scores(level_tokens).flatten()

                image_path = os.path.join(IMAGE_PATH, image_name)
                image = Image.open(image_path).convert('RGB')
                image = image.resize((256, 256)).crop((16, 16, 240, 240))  # Center crop to 224x224
                patches = create_patches(image, PATCH_SIZE, GRID_SIZE)

                collage_image = Image.new('RGB', (GRID_SIZE * PATCH_SIZE, GRID_SIZE * PATCH_SIZE))
                for idx, patch in enumerate(patches):
                    adjusted_patch = adjust_patch_brightness(patch, scores[idx], score_type)
                    x = (idx % GRID_SIZE) * PATCH_SIZE
                    y = (idx // GRID_SIZE) * PATCH_SIZE
                    collage_image.paste(adjusted_patch, (x, y))

                ax = axs[i]
                ax.imshow(collage_image)
                ax.axis('off')
                ax.set_title(f'Layer {i+1}', fontsize=12)

        plt.subplots_adjust(wspace=0.1, hspace=0.1)
        if redundancy_method:
            save_file = os.path.join(output_dir, f"{image_name}_{score_type}_{redundancy_method}_collage.png")
        else:
            save_file = os.path.join(output_dir, f"{image_name}_{score_type}_collage.png")
        plt.savefig(save_file, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

def main():
    """Main function to orchestrate the ViT-S-16 token visualization process."""
    os.makedirs(SAVE_PATH, exist_ok=True)
    os.makedirs(IMPORTANCE_OUTPUT_DIR, exist_ok=True)
    os.makedirs(REDUNDANCY_OUTPUT_DIR, exist_ok=True)

    start_time = time.time()
    model = load_vit_model(WEIGHTS_PATH)
    print(f"ViT-S-16 model loaded in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    images = preprocess_images(IMAGE_PATH)
    print(f"Images preprocessed in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    tokens = extract_tokens(model, images)
    print(f"Tokens extracted in {time.time() - start_time:.2f} seconds")

    # Generate redundancy images for all three methods
    for method in ['sum', 'max', 'absolute_max']:
        start_time = time.time()
        visualize_collage(tokens, REDUNDANCY_OUTPUT_DIR, score_type='redundancy', redundancy_method=method)
        print(f"Redundancy images ({method}) processed in {time.time() - start_time:.2f} seconds")

    # Generate importance images
    start_time = time.time()
    visualize_collage(tokens, IMPORTANCE_OUTPUT_DIR, score_type='importance')
    print(f"Importance images processed in {time.time() - start_time:.2f} seconds")

if __name__ == '__main__':
    main()
