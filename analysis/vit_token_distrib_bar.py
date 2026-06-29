# vit_token_distrib_bar.py

"""
ViT Token Distribution Analyzer (Stacked Bar Charts)

This script analyzes the distribution of token importance and redundancy scores
in Vision Transformer (ViT) models, including different ViT variants. It processes
images in batches for improved efficiency and visualizes results using stacked bar charts.

Key Features:
- Supports batch processing of images for improved performance
- Calculates token importance based on similarity to the CLS token
- Computes token redundancy using three methods: sum, max, and absolute max of cosine similarities
- Generates stacked bar charts showing the distribution of tokens in four score ranges:
  >=0.75, 0.5 to 0.75, 0.25 to 0.5, and <=0.25
- Produces an additional bar chart showing the average number of tokens per layer
- Saves detailed analysis results to an Excel file

Usage:
1. Set the following constants at the top of the script:
   - IMAGE_PATH: Directory containing input images
   - MODEL_NAME: Name of the ViT model
   - WEIGHTS_PATH: Path to the model weights file
   - PLOTS_DIR: Directory to save output plots and Excel file
   - BATCH_SIZE: Number of images to process in each batch

2. Run the script from the repo root: python analysis/vit_token_distrib_bar.py

Output:
- Stacked bar charts for importance and redundancy score distributions
- Bar chart for average token count per layer
- Excel file with detailed analysis results
- All outputs are saved in the specified PLOTS_DIR
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import models
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.utils import get_column_letter

# Constants (Modify these as needed)
IMAGE_PATH = '/path/to/imagenet/val'
MODEL_NAME = 'DynamicViT-S-16'              # display label used in plot titles
TIMM_MODEL_NAME = 'vit_small_patch16_224'   # timm identifier for the base architecture
WEIGHTS_PATH = '/path/to/model_weights/DynamicViT-S-16.tar'
PLOTS_DIR = '/path/to/output/Bar_Viz'
BATCH_SIZE = 64  # Process images in batches


def preprocess_images(image_path: str):
    """
    Prepare image preprocessing function and get list of image files.
    """
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_files = [f for f in os.listdir(image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return image_files, preprocess

def normalize_scores(scores):
    """
    Normalize scores to range [0, 1].
    """
    min_score = np.min(scores)
    max_score = np.max(scores)
    if min_score == max_score:
        return np.ones_like(scores)
    return (scores - min_score) / (max_score - min_score)

def calculate_redundancy_scores_sum(tokens: np.ndarray):
    """
    Calculate redundancy scores using sum of cosine similarities.
    """
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    redundancy_scores = np.sum(similarities, axis=2) - 1
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def calculate_redundancy_scores_max(tokens: np.ndarray):
    """
    Calculate redundancy scores using maximum cosine similarity.
    """
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    mask = np.eye(similarities.shape[1], dtype=bool)
    similarities[:, mask] = -np.inf
    redundancy_scores = np.max(similarities, axis=2)
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def calculate_redundancy_scores_absolute_max(tokens: np.ndarray):
    """
    Calculate redundancy scores using absolute maximum cosine similarity.
    """
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    tokens = tokens[:, 1:]  # Remove CLS token
    similarities = np.array([cosine_similarity(t) for t in tokens])
    mask = np.eye(similarities.shape[1], dtype=bool)
    similarities[:, mask] = 0
    redundancy_scores = np.max(np.abs(similarities), axis=2)
    return np.array([normalize_scores(scores) for scores in redundancy_scores])

def calculate_importance_scores(tokens: np.ndarray):
    """
    Calculate importance scores based on similarity to CLS token.
    """
    tokens = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    cls_tokens = tokens[:, 0]
    similarities = np.array([cosine_similarity(t[1:], c.reshape(1, -1)) for t, c in zip(tokens, cls_tokens)])
    return np.array([normalize_scores(s.flatten()) for s in similarities])

def categorize_scores(scores):
    """
    Categorize scores into four ranges for stacked bar chart visualization.
    """
    return np.array([
        (scores >= 0.75).sum(),
        ((scores >= 0.5) & (scores < 0.75)).sum(),
        ((scores >= 0.25) & (scores < 0.5)).sum(),
        (scores < 0.25).sum()
    ])

def extract_tokens_batch(model, image_files, preprocess, batch_size):
    """
    Extract and process tokens from images in batches.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    accumulated_scores = {
        'importance': [np.zeros(4) for _ in range(12)],
        'redundancy_sum': [np.zeros(4) for _ in range(12)],
        'redundancy_max': [np.zeros(4) for _ in range(12)],
        'redundancy_absolute_max': [np.zeros(4) for _ in range(12)]
    }
    token_counts = [[] for _ in range(12)]

    for i in range(0, len(image_files), batch_size):
        batch_files = image_files[i:i+batch_size]
        batch_images = []
        for image_file in batch_files:
            image = Image.open(os.path.join(IMAGE_PATH, image_file)).convert('RGB')
            image = preprocess(image).unsqueeze(0)
            batch_images.append(image)

        batch_tensor = torch.cat(batch_images, dim=0).to(device)

        with torch.no_grad():
            outputs = {}
            def create_hook(level):
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        output = output[0]
                    outputs[f'level_{level}'] = output
                return hook

            hooks = [layer.register_forward_hook(create_hook(level)) for level, layer in enumerate(model.blocks, start=1)]

            _ = model(batch_tensor)

            for hook in hooks:
                hook.remove()

            for level, tokens in outputs.items():
                level_index = int(level.split('_')[1]) - 1
                tokens = tokens.cpu().numpy()
                token_counts[level_index].extend([tokens.shape[1]] * len(batch_files))

                importance_scores = calculate_importance_scores(tokens)
                redundancy_scores_sum = calculate_redundancy_scores_sum(tokens)
                redundancy_scores_max = calculate_redundancy_scores_max(tokens)
                redundancy_scores_absolute_max = calculate_redundancy_scores_absolute_max(tokens)

                accumulated_scores['importance'][level_index] += categorize_scores(importance_scores.flatten())
                accumulated_scores['redundancy_sum'][level_index] += categorize_scores(redundancy_scores_sum.flatten())
                accumulated_scores['redundancy_max'][level_index] += categorize_scores(redundancy_scores_max.flatten())
                accumulated_scores['redundancy_absolute_max'][level_index] += categorize_scores(redundancy_scores_absolute_max.flatten())

        print(f"Processed {i+len(batch_files)}/{len(image_files)} images")

    return accumulated_scores, token_counts

def plot_stacked_bar(data, title, filename):
    """
    Create and save a stacked bar plot for score distribution visualization.
    """
    print(f"Creating stacked bar plot: {title}")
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

    ax.set_title(f"{MODEL_NAME}\n{title}", fontsize=16)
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
    print(f"Plot saved as {filename}")

def save_results_to_excel(accumulated_scores, token_counts, filename):
    """
    Save analysis results to an Excel file.
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "ViT Analysis Results"

    header_font = Font(bold=True)
    header_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
    centered = Alignment(horizontal='center', vertical='center')

    headers = ["Level", ">=0.75", "0.5 to 0.75", "0.25 to 0.5", "<=0.25", "Avg Tokens"]
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = centered

    start_row = 2
    for score_type, scores in accumulated_scores.items():
        ws.cell(row=start_row, column=1, value=score_type.replace('_', ' ').capitalize())
        ws.merge_cells(start_row=start_row, start_column=1, end_row=start_row, end_column=6)
        ws.cell(row=start_row, column=1).font = Font(bold=True)
        ws.cell(row=start_row, column=1).alignment = centered
        start_row += 1

        for level, score in enumerate(scores, start=1):
            ws.cell(row=start_row, column=1, value=f"Level {level}")
            for col, value in enumerate(score, start=2):
                ws.cell(row=start_row, column=col, value=value)
            start_row += 1

        start_row += 1

    avg_token_counts = [np.mean(counts) for counts in token_counts]
    ws.cell(row=start_row, column=1, value="Average Token Counts")
    ws.merge_cells(start_row=start_row, start_column=1, end_row=start_row, end_column=6)
    ws.cell(row=start_row, column=1).font = Font(bold=True)
    ws.cell(row=start_row, column=1).alignment = centered
    start_row += 1

    for level, avg_count in enumerate(avg_token_counts, start=1):
        ws.cell(row=start_row, column=1, value=f"Level {level}")
        ws.cell(row=start_row, column=6, value=avg_count)
        start_row += 1

    for col in range(1, 7):
        ws.column_dimensions[get_column_letter(col)].width = 15

    wb.save(filename)
    print(f"Results saved to {filename}")

def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    start_time = time.time()
    model = models.load_model(WEIGHTS_PATH, TIMM_MODEL_NAME)
    print(f"Model loaded in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    image_files, preprocess = preprocess_images(IMAGE_PATH)
    print(f"Image list prepared in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    accumulated_scores, token_counts = extract_tokens_batch(model, image_files, preprocess, BATCH_SIZE)
    print(f"Tokens extracted and processed in {time.time() - start_time:.2f} seconds")

    start_time = time.time()
    for score_type, scores in accumulated_scores.items():
        plot_stacked_bar(scores, f"{score_type.replace('_', ' ').capitalize()} Distribution Across All Images", f"{score_type}_distribution_all_images.png")

    avg_token_counts = [np.mean(counts) for counts in token_counts]
    plt.figure(figsize=(12, 6))
    plt.bar(range(1, 13), avg_token_counts)
    plt.title(f"{MODEL_NAME}\nAverage Number of Tokens per Level", fontsize=16)
    plt.xlabel("Depth in Model", fontsize=12)
    plt.ylabel("Average Number of Tokens", fontsize=12)
    plt.savefig(os.path.join(PLOTS_DIR, "average_token_count_per_level.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plots generated in {time.time() - start_time:.2f} seconds")

    excel_filename = os.path.join(PLOTS_DIR, f"{MODEL_NAME}_analysis_results.xlsx")
    save_results_to_excel(accumulated_scores, token_counts, excel_filename)

if __name__ == '__main__':
    main()
