# vit_token_predictor_distributed_trainer.py

"""
ViT Token Predictor Distributed Trainer

This script trains token predictor models for Vision Transformer (ViT) tokens at different layers
using distributed training. It's designed to process large datasets efficiently and train
models that can predict image classes from individual tokens at various depths of a ViT model.

Key Features:
- Distributed training using PyTorch DistributedDataParallel (DDP)
- Efficient data loading from HDF5 files with caching mechanism
- Custom dataset and sampler for diverse batch creation
- Multi-layer perceptron (MLP) model for token prediction
- Cosine learning rate schedule with warmup
- Mixed precision training for improved performance
- Trains separate models for different ViT layers (1, 2, 3, 4, ..., 12, ...)

Specific Functionalities:
1. Data Handling: Loads token data from HDF5 files with efficient caching
2. Model Architecture: Implements a 4-layer MLP for token-to-class prediction
3. Training Process: Uses distributed training across multiple GPUs
4. Learning Rate Schedule: Implements warmup and cosine decay
5. Validation: Performs validation after each epoch
6. Model Saving: Saves trained models for each specified ViT layer

Usage:
1. Set the following constants at the top of the script:
   - HDF5_FILE: Path to the HDF5 file containing ViT token data
   - BATCH_SIZE: Number of tokens per batch
   - EPOCHS: Number of training epochs
   - LEARNING_RATE: Initial learning rate
   - CACHE_SIZE: Size of in-memory cache in GB
   - NUM_WORKERS: Number of data loading worker processes
   - NUM_IMAGES: Number of images to use from the dataset
   - WARMUP_EPOCHS: Number of warmup epochs for learning rate
   - save_dir: Path where the model weights will be saved

2. Ensure all required libraries are installed (torch, h5py, numpy, tqdm)

3. Run the script: python training/vit_token_predictor_distributed_trainer.py

Output:
- Trained model weights saved for each specified ViT layer
- Training logs including loss and accuracy metrics

Note: This script is designed for large-scale distributed training of token predictor models.
It's particularly useful for analyzing the predictive power of individual ViT tokens at
different depths of the model.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.optim.lr_scheduler import LambdaLR
import h5py
from tqdm import tqdm
import numpy as np
import logging
import sys
import datetime
import random
import math

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Constants (Modify these as needed)
HDF5_FILE = '/path/to/token_data_dynamic_vit_s_16.h5'
SAVE_DIR = '/path/to/save/model_weights/'
BATCH_SIZE = 1024
EPOCHS = 100
LEARNING_RATE = 0.001
CACHE_SIZE = 40  # In GB
NUM_WORKERS = 2
NUM_IMAGES = 30000
WARMUP_EPOCHS = 10

def set_random_seed(seed):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class CachedH5TokenDataset(Dataset):
    """Custom dataset for loading and caching ViT token data from HDF5 files."""
    def __init__(self, h5_file, input_level=1, cache_size=75, num_images=None, seed=None):
        if seed is not None:
            random.seed(seed)

        self.h5_file = h5_file
        self.input_level = input_level
        self.cache = {}
        self.cache_size = cache_size * 1024 * 1024 * 1024  # Convert GB to bytes
        self.current_cache_size = 0

        with h5py.File(self.h5_file, 'r', swmr=True) as f:
            all_image_names = list(f.keys())
            if num_images is not None and num_images < len(all_image_names):
                self.image_names = random.sample(all_image_names, num_images)
            else:
                self.image_names = all_image_names

            first_image = self.image_names[0]
            self.tokens_per_image = f[first_image][f'level_{self.input_level}'].shape[1]
            self.token_dim = f[first_image][f'level_{self.input_level}'].shape[2]
            self.num_classes = f[first_image]['final_output'].shape[-1]

        self.total_tokens = len(self.image_names) * self.tokens_per_image
        self.load_cache()

    def load_cache(self):
        """Load token data into memory cache up to the specified cache size."""
        with h5py.File(self.h5_file, 'r', swmr=True) as f:
            for image_name in self.image_names:
                if self.current_cache_size >= self.cache_size:
                    break
                tokens = f[image_name][f'level_{self.input_level}'][0]
                label = f[image_name]['final_output'][0].argmax()
                item_size = tokens.nbytes + label.nbytes
                if self.current_cache_size + item_size <= self.cache_size:
                    self.cache[image_name] = {
                        'tokens': torch.from_numpy(tokens).float(),
                        'label': torch.tensor(label, dtype=torch.long)
                    }
                    self.current_cache_size += item_size

        logging.info(f"Cached {len(self.cache)} images, using {self.current_cache_size / 1024 / 1024 / 1024:.2f} GB of memory")

    def __len__(self):
        return self.total_tokens

    def __getitem__(self, idx):
        """Get a single token and its corresponding image label."""
        image_idx = idx // self.tokens_per_image
        token_idx = idx % self.tokens_per_image

        image_name = self.image_names[image_idx]

        if image_name in self.cache:
            tokens = self.cache[image_name]['tokens']
            label = self.cache[image_name]['label']
        else:
            with h5py.File(self.h5_file, 'r', swmr=True) as f:
                tokens = torch.from_numpy(f[image_name][f'level_{self.input_level}'][0]).float()
                label = torch.tensor(f[image_name]['final_output'][0].argmax(), dtype=torch.long)

        return tokens[token_idx], label

class DiverseBatchSampler(Sampler):
    """Custom batch sampler to create diverse batches of tokens from different images."""
    def __init__(self, dataset, batch_size, drop_last=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_batches = len(dataset) // batch_size if drop_last else (len(dataset) + batch_size - 1) // batch_size

    def __iter__(self):
        all_indices = list(range(len(self.dataset)))
        random.shuffle(all_indices)

        for i in range(self.num_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, len(self.dataset))
            batch = all_indices[start_idx:end_idx]
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch

    def __len__(self):
        return self.num_batches

def diverse_collate_fn(batch):
    """Collate function for creating batches of tokens."""
    tokens, labels = zip(*batch)
    return torch.stack(tokens), torch.stack(labels)

class TokenPredictor(nn.Module):
    """Multi-layer perceptron model for predicting image class from a single token."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TokenPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc4(x)
        return x

def warmup_cosine_schedule(optimizer, num_warmup_steps, num_training_steps, min_lr_scale=0.1):
    """Create a cosine LR schedule with linear warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_scale, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)

def validate(model, dataloader, criterion, device):
    """Validate the model on the validation dataset."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)

            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = correct / total
    return avg_loss, accuracy

def train(rank, world_size, h5_file, input_level, global_seed):
    """Main training function for each distributed process."""
    process_seed = global_seed + rank
    set_random_seed(process_seed)

    logging.info(f"Initializing process group for rank {rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=datetime.timedelta(minutes=30))
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    logging.info(f"Rank {rank} using device: {device}")

    dataset = CachedH5TokenDataset(h5_file, input_level, cache_size=CACHE_SIZE, num_images=NUM_IMAGES, seed=global_seed)

    if len(dataset) == 0:
        logging.error("Dataset is empty. Exiting.")
        sys.exit(1)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size],
                                                               generator=torch.Generator().manual_seed(global_seed))

    train_sampler = DiverseBatchSampler(train_dataset, batch_size=BATCH_SIZE)
    val_sampler = DiverseBatchSampler(val_dataset, batch_size=BATCH_SIZE)

    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              collate_fn=diverse_collate_fn)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            collate_fn=diverse_collate_fn)

    logging.info("Dataloaders created")

    input_dim = dataset.token_dim
    output_dim = dataset.num_classes

    if rank == 0:
        logging.info(f"Token dimension: {input_dim}, Output dimension: {output_dim}, Tokens per image: {dataset.tokens_per_image}")
        logging.info(f"Total images used: {len(dataset.image_names)}")

    hidden_dim = max(512, input_dim)
    model = TokenPredictor(input_dim, hidden_dim, output_dim).to(device)
    model = DDP(model, device_ids=[rank])

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    num_warmup_steps = WARMUP_EPOCHS * len(train_loader)
    num_training_steps = EPOCHS * len(train_loader)
    scheduler = warmup_cosine_schedule(optimizer, num_warmup_steps, num_training_steps)

    scaler = torch.amp.GradScaler('cuda')

    logging.info("Starting training loop")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", disable=(rank != 0))
        for inputs, targets in progress_bar:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            running_loss += loss.item() * inputs.size(0)

            if rank == 0:
                progress_bar.set_postfix({'loss': loss.item(), 'lr': scheduler.get_last_lr()[0]})

        train_loss = running_loss / len(train_loader.dataset)

        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        if rank == 0:
            logging.info(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")

    if rank == 0:
        os.makedirs(SAVE_DIR, exist_ok=True)
        save_path = os.path.join(SAVE_DIR, f"token_predictor_model_level_{input_level}.pth")
        torch.save(model.module.state_dict(), save_path)
        logging.info(f"Model for level {input_level} saved successfully at {save_path}")

    dist.destroy_process_group()

def main():
    global_seed = 42
    set_random_seed(global_seed)

    world_size = torch.cuda.device_count()
    logging.info(f"Starting training with world size: {world_size}")
    logging.info(f"Global random seed set to: {global_seed}")

    # Train models for each ViT layer (uncomment layers as needed)
    mp.spawn(train, args=(world_size, HDF5_FILE, 1, global_seed), nprocs=world_size)
    mp.spawn(train, args=(world_size, HDF5_FILE, 2, global_seed), nprocs=world_size)
    mp.spawn(train, args=(world_size, HDF5_FILE, 3, global_seed), nprocs=world_size)
    mp.spawn(train, args=(world_size, HDF5_FILE, 4, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 5, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 6, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 7, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 8, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 9, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 10, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 11, global_seed), nprocs=world_size)
    # mp.spawn(train, args=(world_size, HDF5_FILE, 12, global_seed), nprocs=world_size)

if __name__ == '__main__':
    main()
