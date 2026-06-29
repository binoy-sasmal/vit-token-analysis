# vit_model_inspector.py

"""
ViT Model Inspector

This script loads a Vision Transformer (ViT) model from a specified weights file,
inspects its architecture, and analyzes the token handling across transformer blocks.
It provides information about the number of blocks, token dimensions, and any token
reduction occurring within the model.

Usage:
1. Set the OUTPUT_DIR variable to your desired output directory.
2. Set the WEIGHTS_PATH variable to the path of your model weights file.
3. Run the script from the repo root: python analysis/vit_model_inspector.py

The script will generate a text file in the specified output directory with the
model's architectural details and token handling information.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import models

# Constants (Modify these as needed)
OUTPUT_DIR = '/path/to/output/directory'
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for the base architecture
WEIGHTS_PATH = '/path/to/model/weights.tar'

def load_vit_model(weights_path):
    """Load the ViT model from the given weights path."""
    return models.load_model(weights_path, TIMM_MODEL_NAME)

def inspect_model(model, output_file):
    """
    Inspect the model architecture and token handling, writing results to the output file.
    """
    # Write model architecture to file
    output_file.write("Model Architecture:\n")
    output_file.write(str(model) + "\n\n")

    num_blocks = len(model.blocks)
    print(f"Number of Transformer blocks in the model: {num_blocks}")
    output_file.write(f"Number of Transformer blocks in the model: {num_blocks}\n\n")

    dummy_input = torch.randn(1, 3, 224, 224)
    block_info = []

    def create_hook(level):
        def hook(module, input, output):
            input = input[0]  # input is a tuple, we want the first element
            if isinstance(output, tuple):
                output = output[0]

            input_tokens = input.shape[1]
            output_tokens = output.shape[1]
            token_dim = output.shape[2]

            block_info.append({
                'level': level,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'token_dim': token_dim
            })
        return hook

    # Register hooks for each transformer block
    hooks = []
    for level, block in enumerate(model.blocks, start=1):
        hook = block.register_forward_hook(create_hook(level))
        hooks.append(hook)

    # Perform a forward pass with the dummy input
    with torch.no_grad():
        model(dummy_input)

    # Remove the hooks after forward pass
    for hook in hooks:
        hook.remove()

    # Write block information to output file
    for info in block_info:
        block_output = f"Block {info['level']}: Input tokens = {info['input_tokens']}, " \
                       f"Output tokens = {info['output_tokens']}, Token dimension = {info['token_dim']}"
        print(block_output)
        output_file.write(block_output + "\n")

    # Check for token reduction
    if any(info['input_tokens'] != info['output_tokens'] for info in block_info):
        token_reduction_msg = "\nNote: Token reduction detected in the model."
        print(token_reduction_msg)
        output_file.write(token_reduction_msg + "\n")

    # Analyze unique token counts
    unique_token_counts = set(info['input_tokens'] for info in block_info) | set(info['output_tokens'] for info in block_info)
    unique_token_msg = f"\nUnique token counts in the model: {unique_token_counts}"
    print(unique_token_msg)
    output_file.write(unique_token_msg + "\n")

    # Identify blocks with token reduction
    token_reduction_blocks = [info['level'] for info in block_info if info['input_tokens'] != info['output_tokens']]
    if token_reduction_blocks:
        reduction_blocks_msg = f"Token reduction occurs in blocks: {token_reduction_blocks}"
        print(reduction_blocks_msg)
        output_file.write(reduction_blocks_msg + "\n")
    else:
        no_reduction_msg = "No token reduction detected within the transformer blocks."
        print(no_reduction_msg)
        output_file.write(no_reduction_msg + "\n")

def main(weights_path, output_dir):
    # Load the model from the provided weights path
    model = load_vit_model(weights_path)

    # Generate output file name
    model_name = os.path.basename(weights_path).split('.')[0]
    output_filename = f"{model_name}_token_info.txt"

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, output_filename)

    # Inspect the model and save results to file
    with open(output_path, 'w') as output_file:
        inspect_model(model, output_file)

    print(f"Results saved to {output_path}")

if __name__ == '__main__':
    main(WEIGHTS_PATH, OUTPUT_DIR)
