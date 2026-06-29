# vit_token_extractor_hdf5.py

"""
ViT Token Extractor with HDF5 Storage

This script processes a large set of images through a Vision Transformer (ViT) model,
extracts token data at each layer, and stores the results in an HDF5 file. It's designed
for efficient processing of large datasets and is particularly useful for analyzing
token behavior in ViT models, including dynamic variants.

Key Features:
- Supports processing of large image datasets in chunks
- Extracts token data from each layer of the ViT model
- Saves token data efficiently in an HDF5 file format
- Utilizes GPU acceleration for faster processing
- Implements memory management techniques to handle large datasets

Specific Functionalities:
1. Image Processing: Resizes, crops, and normalizes images for ViT input.
2. Token Extraction: Extracts tokens from each layer of the ViT model for every image.
3. Batch Processing: Processes images in batches for improved efficiency.
4. Chunked Saving: Saves data in chunks to manage memory usage with large datasets.
5. Random Sampling: Shuffles image files to process a random subset if needed.

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - MODEL_NAME: Name of the ViT model
   - WEIGHTS_PATH: Path to the model weights file
   - PREPROCESSING_BATCH_SIZE: Number of images to preprocess in each batch
   - CHUNK_SIZE: Number of images to process before saving to disk
   - HDF5_FILE: Path and filename for the output HDF5 file

2. Ensure all required libraries are installed (torch, torchvision, numpy, PIL, h5py, tqdm)

3. Run the script from the repo root: python extraction/vit_token_extractor_hdf5.py

Output:
- An HDF5 file containing token data for each processed image, structured as:
  - Each image has its own group in the HDF5 file
  - Within each image group, datasets for each model layer and the final output are stored
  - Token data is stored as numpy arrays

Note: This script is designed for large-scale token extraction tasks and is particularly
useful for subsequent analysis of token behavior across different layers of ViT models.
It can handle dynamic ViT variants and provides a foundation for various token-based
analyses.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import h5py
import models

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/imagenet/train'
MODEL_NAME = 'DynamicViT-S-16'          # display label used in logs
TIMM_MODEL_NAME = 'vit_small_patch16_224'  # timm identifier for the base architecture
WEIGHTS_PATH = '/path/to/model_weights/DynamicViT-S-16.tar'
PREPROCESSING_BATCH_SIZE = 512
CHUNK_SIZE = 13000  # Number of images to process before saving to disk
HDF5_FILE = '/path/to/output/token_data_dynamic_vit_s_16.h5'


def preprocess_image_batch(image_files, image_path, device, preprocess):
    """
    Preprocess a batch of images for input to the ViT model.
    """
    images = []
    for image_file in image_files:
        try:
            image = Image.open(os.path.join(image_path, image_file)).convert('RGB')
            image = preprocess(image).unsqueeze(0).to(device)
            images.append((image_file, image))
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
    return images

def extract_tokens_batch(model, images, device):
    """
    Extract tokens from each layer of the ViT model for a batch of images.
    """
    tokens = {}
    if not images:
        return tokens

    with torch.no_grad():
        batch_images = torch.cat([img for _, img in images], dim=0)
        batch_names = [name for name, _ in images]

        outputs = {}

        def create_hook(level):
            def hook(module, input, output):
                outputs[f'level_{level}'] = output
            return hook

        hooks = []
        for level, layer in enumerate(model.blocks, start=1):  # Start from level 1
            hook = layer.register_forward_hook(create_hook(level))
            hooks.append(hook)

        final_output = model(batch_images)

        for hook in hooks:
            hook.remove()

        # Move outputs to CPU and convert to numpy
        for key, value in outputs.items():
            outputs[key] = value.cpu().numpy()
        final_output = final_output.cpu().numpy()

        for i, name in enumerate(batch_names):
            tokens[name] = {k: v[i:i+1] for k, v in outputs.items()}
            tokens[name]['final_output'] = final_output[i:i+1]  # Add final output

    return tokens

def process_images_and_save(image_path, model, device, hdf5_file):
    """
    Process images in batches, extract tokens, and save to HDF5 file.
    """
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_files = [file for file in os.listdir(image_path) if file.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # Shuffle the image files to fetch them randomly
    random.shuffle(image_files)

    with h5py.File(hdf5_file, 'w') as f:
        for chunk_start in tqdm(range(0, len(image_files), CHUNK_SIZE), desc="Processing image chunks"):
            chunk_end = min(chunk_start + CHUNK_SIZE, len(image_files))
            chunk_files = image_files[chunk_start:chunk_end]

            all_tokens = {}
            for i in range(0, len(chunk_files), PREPROCESSING_BATCH_SIZE):
                batch_files = chunk_files[i:i+PREPROCESSING_BATCH_SIZE]
                batch_images = preprocess_image_batch(batch_files, image_path, device, preprocess)
                if not batch_images:
                    continue  # Skip empty batches

                batch_tokens = extract_tokens_batch(model, batch_images, device)
                all_tokens.update(batch_tokens)

                # Clear CUDA cache
                torch.cuda.empty_cache()

            # Save tokens to HDF5 file
            for image_name, token_data in all_tokens.items():
                image_group = f.create_group(image_name)
                for level, tokens in token_data.items():
                    image_group.create_dataset(level, data=tokens)

            # Clear memory
            del all_tokens
            torch.cuda.empty_cache()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load ViT model and process images
    vit_model = models.load_model(WEIGHTS_PATH, TIMM_MODEL_NAME)
    vit_model.to(device)
    process_images_and_save(IMAGE_PATH, vit_model, device, HDF5_FILE)

if __name__ == '__main__':
    main()
