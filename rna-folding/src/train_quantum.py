"""
Train Quantum-inspired RNA Structure Prediction Model.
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

from model_quantum import QuantumRNA2Coords, encode_sequence
from model import RNA_VOCAB, DistanceLoss


class RNADataset(Dataset):
    def __init__(self, data, max_len=512):
        self.data = data
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        seq = item['sequence'][:self.max_len]

        tokens = encode_sequence(seq)
        distances = torch.tensor(item['distances'], dtype=torch.float32)[:self.max_len, :self.max_len]
        coords = torch.tensor(item['coords'], dtype=torch.float32)[:self.max_len]

        return {
            'tokens': tokens,
            'distances': distances,
            'coords': coords,
            'length': len(seq)
        }


def collate_fn(batch):
    max_len = max(item['length'] for item in batch)
    B = len(batch)

    tokens = torch.full((B, max_len), RNA_VOCAB['pad'], dtype=torch.long)
    distances = torch.zeros(B, max_len, max_len)
    coords = torch.zeros(B, max_len, 3)
    mask = torch.zeros(B, max_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        L = item['length']
        tokens[i, :L] = item['tokens']
        distances[i, :L, :L] = item['distances']
        coords[i, :L] = item['coords']
        mask[i, :L] = True

    return {
        'tokens': tokens,
        'distances': distances,
        'coords': coords,
        'mask': mask
    }


def train_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader, desc="Training"):
        tokens = batch['tokens'].to(device)
        distances = batch['distances'].to(device)
        mask = batch['mask'].to(device)

        optimizer.zero_grad()
        pred_dist = model(tokens, mask)
        loss = loss_fn(pred_dist, distances, mask)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            tokens = batch['tokens'].to(device)
            distances = batch['distances'].to(device)
            mask = batch['mask'].to(device)

            pred_dist = model(tokens, mask)
            loss = loss_fn(pred_dist, distances, mask)
            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/rna_training_data.json')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--vqc_depth', type=int, default=2)
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load data
    with open(args.data, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples")

    # Split
    n_val = max(1, len(data) // 5)
    n_train = len(data) - n_val

    train_data = data[:n_train]
    val_data = data[n_train:]
    print(f"Train: {n_train}, Val: {n_val}")

    train_dataset = RNADataset(train_data)
    val_dataset = RNADataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            collate_fn=collate_fn)

    # Create model
    model = QuantumRNA2Coords(
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=4,
        vqc_depth=args.vqc_depth
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params:,}")

    # Loss and optimizer
    loss_fn = DistanceLoss(max_dist=50.0, triangle_weight=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # LR scheduler
    warmup_epochs = min(10, args.epochs // 10)
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (args.epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Create checkpoint directory
    Path('checkpoints').mkdir(exist_ok=True)

    # Training loop
    best_val_loss = float('inf')
    patience = 20
    no_improve = 0

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
                'epoch': epoch,
                'args': vars(args)
            }, 'checkpoints/best_model.pt')
            print(f"  Saved best model (val_loss: {val_loss:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
