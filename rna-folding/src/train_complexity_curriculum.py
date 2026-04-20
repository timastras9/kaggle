"""
Complexity-based Curriculum Training

Train on simpler structures first, gradually adding more complex ones.
Complexity is measured by:
1. Contact density (long-range contacts / sequence length)
2. Structural compactness (radius of gyration)
3. Sequence length
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm

from model import (
    RNA2Coords, encode_sequence, RNA_VOCAB, DistanceLoss
)


def compute_complexity(item):
    """
    Compute structure complexity score.
    Higher = more complex.
    """
    coords = np.array(item['coords'])
    distances = np.array(item['distances'])
    L = len(coords)

    # 1. Contact density: fraction of long-range contacts (|i-j| > 4, dist < 10Å)
    long_range_contacts = 0
    total_pairs = 0
    for i in range(L):
        for j in range(i + 5, L):  # Skip nearby residues
            total_pairs += 1
            if distances[i, j] < 10.0:  # Contact threshold
                long_range_contacts += 1

    contact_density = long_range_contacts / max(total_pairs, 1)

    # 2. Radius of gyration (compactness)
    center = coords.mean(axis=0)
    rg = np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1)))
    # Normalize by expected Rg for extended chain
    expected_rg = 2.0 * np.sqrt(L)  # Rough estimate
    compactness = 1.0 - min(rg / expected_rg, 1.0)  # Higher = more compact = more complex

    # 3. Length factor (longer = more complex)
    length_factor = L / 50.0  # Normalize to ~50nt

    # Combined complexity score
    complexity = (
        0.5 * contact_density +  # Long-range contacts matter most
        0.3 * compactness +      # Compactness
        0.2 * length_factor      # Length
    )

    return complexity, {
        'contact_density': contact_density,
        'compactness': compactness,
        'length': L,
        'rg': rg
    }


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
            'length': len(seq),
            'pdb_id': item.get('pdb_id', 'unknown')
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


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0

    for batch in loader:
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

    return total_loss / len(loader)


def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            tokens = batch['tokens'].to(device)
            distances = batch['distances'].to(device)
            mask = batch['mask'].to(device)

            pred_dist = model(tokens, mask)
            loss = loss_fn(pred_dist, distances, mask)
            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/rna_training_data.json')
    parser.add_argument('--epochs_per_stage', type=int, default=30)
    parser.add_argument('--num_stages', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create checkpoint directory
    Path('checkpoints').mkdir(exist_ok=True)

    # Load data
    with open(args.data, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples")

    # Compute complexity for each structure
    print("\nComputing structure complexity...")
    complexities = []
    for item in data:
        score, details = compute_complexity(item)
        complexities.append({
            'score': score,
            'pdb_id': item.get('pdb_id', 'unknown'),
            **details
        })

    # Sort by complexity
    sorted_indices = np.argsort([c['score'] for c in complexities])

    # Print complexity distribution
    print("\nComplexity distribution (sorted):")
    print("-" * 70)
    for i, idx in enumerate(sorted_indices):
        c = complexities[idx]
        stage = min(i * args.num_stages // len(data), args.num_stages - 1)
        print(f"Stage {stage+1} | {c['pdb_id']:6s} | len={c['length']:3d} | "
              f"contacts={c['contact_density']:.3f} | compact={c['compactness']:.3f} | "
              f"score={c['score']:.3f}")
    print("-" * 70)

    # Create staged datasets
    stage_size = len(data) // args.num_stages
    stages = []
    for s in range(args.num_stages):
        # Each stage includes all previous data plus new data
        end_idx = min((s + 1) * stage_size, len(data))
        if s == args.num_stages - 1:
            end_idx = len(data)  # Include all in last stage
        stage_indices = sorted_indices[:end_idx].tolist()
        stages.append(stage_indices)
        print(f"Stage {s+1}: {len(stage_indices)} structures")

    # Create model
    model = RNA2Coords(embedding_dim=256, hidden_dim=512).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    loss_fn = DistanceLoss(triangle_weight=0.1)
    best_val_loss = float('inf')

    # Training loop through stages
    for stage in range(args.num_stages):
        print(f"\n{'='*70}")
        print(f"STAGE {stage+1}/{args.num_stages}: Training on {len(stages[stage])} structures")
        print(f"{'='*70}")

        # Get data for this stage
        stage_data = [data[i] for i in stages[stage]]

        # Split into train/val
        n_val = max(1, len(stage_data) // 5)
        n_train = len(stage_data) - n_val

        # Shuffle for split
        indices = np.random.permutation(len(stage_data))
        train_data = [stage_data[i] for i in indices[:n_train]]
        val_data = [stage_data[i] for i in indices[n_train:]]

        train_dataset = RNADataset(train_data)
        val_dataset = RNADataset(val_data)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                collate_fn=collate_fn)

        print(f"Train: {n_train}, Val: {n_val}")

        # Optimizer with fresh scheduler for each stage
        # Lower LR for later stages to fine-tune
        stage_lr = args.lr * (0.5 ** stage)
        optimizer = torch.optim.AdamW(model.parameters(), lr=stage_lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs_per_stage, eta_min=stage_lr/100)

        patience = 10
        no_improve = 0
        stage_best = float('inf')

        for epoch in range(args.epochs_per_stage):
            train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
            val_loss = validate(model, val_loader, loss_fn, device)
            scheduler.step()

            improved = ""
            if val_loss < stage_best:
                stage_best = val_loss
                no_improve = 0
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'val_loss': val_loss,
                        'stage': stage,
                        'epoch': epoch
                    }, 'checkpoints/best_model.pt')
                    improved = " *best*"
            else:
                no_improve += 1

            print(f"Epoch {epoch+1}/{args.epochs_per_stage} | "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}{improved}")

            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        print(f"Stage {stage+1} complete. Best stage val loss: {stage_best:.4f}")

    print(f"\n{'='*70}")
    print(f"Training complete! Best overall val loss: {best_val_loss:.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
