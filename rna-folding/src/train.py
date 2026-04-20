"""
Training script for RNA 3D structure prediction.
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import argparse

from model import RNA2Coords, DistanceLoss, encode_sequence, RNA_VOCAB


class RNADataset(Dataset):
    """Dataset for RNA sequences and their distance matrices."""

    def __init__(self, data_path, max_len=512):
        with open(data_path, 'r') as f:
            self.data = json.load(f)

        self.max_len = max_len

        # Filter by length
        self.data = [d for d in self.data if len(d['sequence']) <= max_len]

        print(f"Loaded {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Encode sequence
        tokens = encode_sequence(item['sequence'])

        # Get distance matrix
        distances = torch.tensor(item['distances'], dtype=torch.float32)

        return {
            'tokens': tokens,
            'distances': distances,
            'sequence': item['sequence'],
            'pdb_id': item['pdb_id']
        }


def collate_fn(batch):
    """Collate variable-length sequences."""
    max_len = max(len(b['tokens']) for b in batch)

    tokens = torch.full((len(batch), max_len), RNA_VOCAB['pad'], dtype=torch.long)
    distances = torch.zeros(len(batch), max_len, max_len)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, b in enumerate(batch):
        L = len(b['tokens'])
        tokens[i, :L] = b['tokens']
        distances[i, :L, :L] = b['distances']
        mask[i, :L] = True

    return {
        'tokens': tokens,
        'distances': distances,
        'mask': mask
    }


def train_epoch(model, dataloader, optimizer, loss_fn, device, augment=True):
    """Train for one epoch with optional data augmentation."""
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Training"):
        tokens = batch['tokens'].to(device)
        true_dist = batch['distances'].to(device)
        mask = batch['mask'].to(device)

        # Data augmentation: add small noise to target distances
        if augment:
            noise = torch.randn_like(true_dist) * 0.1  # 0.1Å noise
            true_dist = true_dist + noise
            true_dist = torch.clamp(true_dist, min=0)  # Keep positive
            # Keep symmetric
            true_dist = (true_dist + true_dist.transpose(-1, -2)) / 2

        optimizer.zero_grad()

        pred_dist = model(tokens, mask)
        loss = loss_fn(pred_dist, true_dist, mask)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, loss_fn, device):
    """Validate the model."""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            tokens = batch['tokens'].to(device)
            true_dist = batch['distances'].to(device)
            mask = batch['mask'].to(device)

            pred_dist = model(tokens, mask)
            loss = loss_fn(pred_dist, true_dist, mask)

            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/rna_training_data.json')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--triangle_weight', type=float, default=0.1, help='Triangle inequality regularization weight')
    parser.add_argument('--n_triplets', type=int, default=100, help='Number of triplets to sample per sequence')
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create save directory
    Path(args.save_dir).mkdir(exist_ok=True)

    # Load data
    dataset = RNADataset(args.data)

    # Split into train/val
    n_val = max(1, len(dataset) // 5)
    n_train = len(dataset) - n_val

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = RNA2Coords(
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # Loss and optimizer
    loss_fn = DistanceLoss(max_dist=50.0, triangle_weight=args.triangle_weight, n_triplets=args.n_triplets)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Warmup + cosine decay
    warmup_epochs = min(10, args.epochs // 10)
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = validate(model, val_loader, loss_fn, device)

        scheduler.step()

        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, f"{args.save_dir}/best_model.pt")
            print(f"  Saved best model (val_loss: {val_loss:.4f})")

        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
        }, f"{args.save_dir}/latest_model.pt")

    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
