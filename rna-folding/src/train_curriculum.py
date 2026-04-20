"""
Curriculum Learning Training for RNA 3D Structure Prediction.

Phase 1 (1D): Sequential distances only - learn backbone geometry
Phase 2 (2D): Full pairwise distances - learn all distance relationships
Phase 3 (3D): Coordinate refinement - learn to fix MDS outputs

The same model is used throughout, progressively learning harder tasks.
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

from model import (RNA2Coords, DistanceLoss, encode_sequence, RNA_VOCAB,
                   distance_to_coords, CoordinateRefiner, get_base_pair_probs)


class RNADataset(Dataset):
    """Dataset for RNA structure prediction with base-pair probability features."""

    def __init__(self, data_path, max_len=512, use_bp_features=True):
        with open(data_path, 'r') as f:
            self.data = json.load(f)

        self.max_len = max_len
        self.use_bp_features = use_bp_features
        self.data = [d for d in self.data if len(d['sequence']) <= max_len]

        # Pre-compute ground truth coordinates and bp features
        print("Pre-computing features...")
        for item in tqdm(self.data, desc="Processing"):
            if 'coords' not in item:
                dist_matrix = np.array(item['distances'])
                coords = distance_to_coords(dist_matrix, refine=True)
                item['coords'] = coords.tolist()

            # Pre-compute base-pair probabilities
            if use_bp_features and 'bp_matrix' not in item:
                bp_matrix, unpaired_probs = get_base_pair_probs(item['sequence'])
                item['bp_matrix'] = bp_matrix.tolist()
                item['unpaired_probs'] = unpaired_probs.tolist()

        print(f"Loaded {len(self.data)} samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = encode_sequence(item['sequence'])
        distances = torch.tensor(item['distances'], dtype=torch.float32)
        coords = torch.tensor(item['coords'], dtype=torch.float32)

        result = {
            'tokens': tokens,
            'distances': distances,
            'coords': coords,
            'length': len(item['sequence'])
        }

        if self.use_bp_features and 'bp_matrix' in item:
            result['bp_matrix'] = torch.tensor(item['bp_matrix'], dtype=torch.float32)
            result['unpaired_probs'] = torch.tensor(item['unpaired_probs'], dtype=torch.float32)

        return result


def collate_fn(batch):
    """Collate variable-length sequences with padding."""
    max_len = max(b['length'] for b in batch)
    has_bp_features = 'bp_matrix' in batch[0]

    tokens = torch.full((len(batch), max_len), RNA_VOCAB['pad'], dtype=torch.long)
    distances = torch.zeros(len(batch), max_len, max_len)
    coords = torch.zeros(len(batch), max_len, 3)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

    if has_bp_features:
        bp_matrix = torch.zeros(len(batch), max_len, max_len)
        unpaired_probs = torch.zeros(len(batch), max_len)

    for i, b in enumerate(batch):
        L = b['length']
        tokens[i, :L] = b['tokens']
        distances[i, :L, :L] = b['distances']
        coords[i, :L] = b['coords']
        mask[i, :L] = True

        if has_bp_features:
            bp_matrix[i, :L, :L] = b['bp_matrix']
            unpaired_probs[i, :L] = b['unpaired_probs']

    result = {
        'tokens': tokens,
        'distances': distances,
        'coords': coords,
        'mask': mask
    }

    if has_bp_features:
        result['bp_matrix'] = bp_matrix
        result['unpaired_probs'] = unpaired_probs

    return result


def create_sequential_mask(L, device):
    """Create mask for sequential (adjacent) distances only."""
    mask = torch.zeros(L, L, dtype=torch.bool, device=device)
    for i in range(L - 1):
        mask[i, i + 1] = True
        mask[i + 1, i] = True
    return mask


def create_local_mask(L, device, window=5):
    """Create mask for local distances within a window."""
    mask = torch.zeros(L, L, dtype=torch.bool, device=device)
    for i in range(L):
        for j in range(max(0, i - window), min(L, i + window + 1)):
            mask[i, j] = True
    return mask


def phase1_loss(pred_dist, true_dist, mask):
    """Phase 1: Only sequential (adjacent) distances - backbone geometry."""
    B, L, _ = pred_dist.shape
    total_loss = 0.0

    for b in range(B):
        seq_len = mask[b].sum().item()
        seq_mask = create_sequential_mask(seq_len, pred_dist.device)

        pred = pred_dist[b, :seq_len, :seq_len]
        true = true_dist[b, :seq_len, :seq_len]

        loss = torch.abs(pred[seq_mask] - true[seq_mask]).mean()
        total_loss += loss

    return total_loss / B


def phase1b_loss(pred_dist, true_dist, mask, window=5):
    """Phase 1B: Local distances within a window - learn local structure."""
    B, L, _ = pred_dist.shape
    total_loss = 0.0

    for b in range(B):
        seq_len = mask[b].sum().item()
        local_mask = create_local_mask(seq_len, pred_dist.device, window=window)

        pred = pred_dist[b, :seq_len, :seq_len]
        true = true_dist[b, :seq_len, :seq_len]

        loss = torch.abs(pred[local_mask] - true[local_mask]).mean()
        total_loss += loss

    return total_loss / B


def phase2_loss(pred_dist, true_dist, mask, triangle_weight=0.1):
    """Phase 2: Full pairwise distances with triangle inequality."""
    B, L, _ = pred_dist.shape

    # Create pair mask
    pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)

    # L1 distance loss
    dist_loss = torch.abs(pred_dist[pair_mask] - true_dist[pair_mask]).mean()

    # Triangle inequality regularization (sample-based for efficiency)
    triangle_loss = 0.0
    n_samples = 50

    for b in range(B):
        seq_len = mask[b].sum().item()
        if seq_len < 3:
            continue

        # Sample random triplets
        indices = torch.randint(0, seq_len, (n_samples, 3), device=pred_dist.device)
        valid = (indices[:, 0] != indices[:, 1]) & (indices[:, 1] != indices[:, 2]) & (indices[:, 0] != indices[:, 2])
        indices = indices[valid]

        if len(indices) == 0:
            continue

        i, j, k = indices[:, 0], indices[:, 1], indices[:, 2]
        d_ij = pred_dist[b, i, j]
        d_jk = pred_dist[b, j, k]
        d_ik = pred_dist[b, i, k]

        # Triangle inequality violations
        v1 = torch.relu(d_ik - d_ij - d_jk)
        v2 = torch.relu(d_ij - d_ik - d_jk)
        v3 = torch.relu(d_jk - d_ij - d_ik)

        triangle_loss += (v1.mean() + v2.mean() + v3.mean()) / 3

    triangle_loss = triangle_loss / B

    return dist_loss + triangle_weight * triangle_loss


def phase3_loss(pred_dist, true_dist, pred_coords, true_coords, mask, dist_weight=0.5):
    """Phase 3: Distance loss + coordinate RMSD loss."""
    # Distance component
    dist_loss = phase2_loss(pred_dist, true_dist, mask, triangle_weight=0.1)

    # Coordinate RMSD component
    B = pred_coords.shape[0]
    coord_loss = 0.0

    for b in range(B):
        seq_len = mask[b].sum().item()
        pred = pred_coords[b, :seq_len]
        true = true_coords[b, :seq_len]

        # Center both
        pred_centered = pred - pred.mean(dim=0, keepdim=True)
        true_centered = true - true.mean(dim=0, keepdim=True)

        # Kabsch alignment via SVD
        H = pred_centered.T @ true_centered
        try:
            U, S, Vt = torch.linalg.svd(H)
            d = torch.sign(torch.linalg.det(Vt.T @ U.T))
            diag = torch.diag(torch.tensor([1., 1., d.detach()], device=pred.device))
            R = Vt.T @ diag @ U.T
            pred_aligned = pred_centered @ R.T

            # RMSD
            rmsd = torch.sqrt(((pred_aligned - true_centered) ** 2).sum(dim=-1).mean() + 1e-8)
            coord_loss += rmsd
        except:
            # Fallback to simple MSE if SVD fails
            coord_loss += torch.sqrt(((pred - true) ** 2).sum(dim=-1).mean() + 1e-8)

    coord_loss = coord_loss / B

    return dist_weight * dist_loss + (1 - dist_weight) * coord_loss


def train_epoch(model, dataloader, optimizer, device, phase, use_refiner=False, triangle_weight=0.1, window=5):
    """Train for one epoch with curriculum phase."""
    model.train()
    total_loss = 0

    phase_names = {1: "1D Sequential", '1b': "1D Local", 2: "2D Distances", 3: "3D Coordinates"}

    for batch in tqdm(dataloader, desc=f"Phase {phase} ({phase_names.get(phase, phase)})"):
        tokens = batch['tokens'].to(device)
        true_dist = batch['distances'].to(device)
        true_coords = batch['coords'].to(device)
        mask = batch['mask'].to(device)

        # Get bp features if available
        bp_matrix = batch.get('bp_matrix')
        unpaired_probs = batch.get('unpaired_probs')
        if bp_matrix is not None:
            bp_matrix = bp_matrix.to(device)
            unpaired_probs = unpaired_probs.to(device)

        optimizer.zero_grad()

        if phase == 3 and use_refiner:
            # Forward with coordinate refinement
            embeddings = model.embedder(tokens, mask, bp_matrix, unpaired_probs)
            pred_dist = model.distance_predictor(embeddings)

            # Get MDS coordinates and refine
            B = tokens.shape[0]
            coords_list = []
            for i in range(B):
                seq_len = mask[i].sum().item()
                dist_np = pred_dist[i, :seq_len, :seq_len].detach().cpu().numpy()
                coords = distance_to_coords(dist_np, refine=False)
                full_coords = np.zeros((tokens.shape[1], 3))
                full_coords[:seq_len] = coords
                coords_list.append(full_coords)

            mds_coords = torch.tensor(np.stack(coords_list), dtype=torch.float32, device=device)
            pred_coords = model.coord_refiner(mds_coords, embeddings)

            loss = phase3_loss(pred_dist, true_dist, pred_coords, true_coords, mask)
        else:
            pred_dist = model(tokens, mask, bp_matrix, unpaired_probs)

            if phase == 1:
                loss = phase1_loss(pred_dist, true_dist, mask)
            elif phase == '1b':
                loss = phase1b_loss(pred_dist, true_dist, mask, window=window)
            else:  # phase == 2
                loss = phase2_loss(pred_dist, true_dist, mask, triangle_weight=triangle_weight)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, device, phase, use_refiner=False, window=5):
    """Validate the model."""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            tokens = batch['tokens'].to(device)
            true_dist = batch['distances'].to(device)
            true_coords = batch['coords'].to(device)
            mask = batch['mask'].to(device)

            # Get bp features if available
            bp_matrix = batch.get('bp_matrix')
            unpaired_probs = batch.get('unpaired_probs')
            if bp_matrix is not None:
                bp_matrix = bp_matrix.to(device)
                unpaired_probs = unpaired_probs.to(device)

            if phase == 3 and use_refiner:
                embeddings = model.embedder(tokens, mask, bp_matrix, unpaired_probs)
                pred_dist = model.distance_predictor(embeddings)

                B = tokens.shape[0]
                coords_list = []
                for i in range(B):
                    seq_len = mask[i].sum().item()
                    dist_np = pred_dist[i, :seq_len, :seq_len].cpu().numpy()
                    coords = distance_to_coords(dist_np, refine=False)
                    full_coords = np.zeros((tokens.shape[1], 3))
                    full_coords[:seq_len] = coords
                    coords_list.append(full_coords)

                mds_coords = torch.tensor(np.stack(coords_list), dtype=torch.float32, device=device)
                pred_coords = model.coord_refiner(mds_coords, embeddings)

                loss = phase3_loss(pred_dist, true_dist, pred_coords, true_coords, mask)
            else:
                pred_dist = model(tokens, mask, bp_matrix, unpaired_probs)
                if phase == 1:
                    loss = phase1_loss(pred_dist, true_dist, mask)
                elif phase == '1b':
                    loss = phase1b_loss(pred_dist, true_dist, mask, window=window)
                else:  # phase == 2
                    loss = phase2_loss(pred_dist, true_dist, mask)

            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/rna_training_data.json')
    parser.add_argument('--phase1_epochs', type=int, default=30)
    parser.add_argument('--phase2_epochs', type=int, default=100)
    parser.add_argument('--phase3_epochs', type=int, default=70)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--weight_decay', type=float, default=0.05)
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    Path(args.save_dir).mkdir(exist_ok=True)

    # Load data
    dataset = RNADataset(args.data)

    n_val = max(1, len(dataset) // 5)
    n_train = len(dataset) - n_val

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Initialize model (same model used for all phases)
    model = RNA2Coords(
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        use_refiner=False
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # =========================================================================
    # PHASE 1: Learn sequential distances (1D backbone geometry)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 1: Learning Sequential Distances (1D Backbone)")
    print("Teaching the model backbone geometry: adjacent nucleotide distances")
    print("=" * 70)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.phase1_epochs, eta_min=args.lr * 0.01
    )
    best_loss = float('inf')

    for epoch in range(args.phase1_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, phase=1)
        val_loss = validate(model, val_loader, device, phase=1)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch+1}/{args.phase1_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.2e}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'phase': 1,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, f"{args.save_dir}/best_phase1.pt")

    print(f"Phase 1 complete. Best val loss: {best_loss:.4f}")

    # =========================================================================
    # PHASE 1B: Learn local distances (within window)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 1B: Learning Local Distances (within window)")
    print("Teaching the model local structure: distances within 5-10 residues")
    print("=" * 70)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    phase1b_epochs = args.phase1_epochs  # Same number of epochs as phase 1
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=phase1b_epochs, eta_min=args.lr * 0.01
    )
    best_loss = float('inf')

    for epoch in range(phase1b_epochs):
        # Start with window=3, expand to window=10
        window = min(10, 3 + epoch // 5)

        train_loss = train_epoch(model, train_loader, optimizer, device, phase='1b', window=window)
        val_loss = validate(model, val_loader, device, phase='1b', window=window)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch+1}/{phase1b_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.2e} | window: {window}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'phase': '1b',
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, f"{args.save_dir}/best_phase1b.pt")

    print(f"Phase 1B complete. Best val loss: {best_loss:.4f}")

    # =========================================================================
    # PHASE 2: Learn full pairwise distances (2D distance matrix)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: Learning Full Pairwise Distances (2D Matrix)")
    print("Teaching the model all distance relationships with triangle inequality")
    print("=" * 70)

    # Fresh optimizer with full learning rate (model needs to learn new task)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Cosine annealing scheduler for smooth LR decay
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=args.lr * 0.01
    )

    best_loss = float('inf')
    patience = 20
    patience_counter = 0

    for epoch in range(args.phase2_epochs):
        # Gradually increase triangle weight (start easy)
        triangle_weight = min(0.1, 0.01 + epoch * 0.005)

        train_loss = train_epoch(model, train_loader, optimizer, device, phase=2,
                                 triangle_weight=triangle_weight)
        val_loss = validate(model, val_loader, device, phase=2)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch+1}/{args.phase2_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.2e} | tri_w: {triangle_weight:.3f}")

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save({
                'phase': 2,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, f"{args.save_dir}/best_phase2.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Save phase 2 model as the main model (for distance-based evaluation)
    torch.save({
        'phase': 2,
        'model_state_dict': model.state_dict(),
        'val_loss': best_loss,
    }, f"{args.save_dir}/best_model.pt")

    print(f"Phase 2 complete. Best val loss: {best_loss:.4f}")

    # =========================================================================
    # PHASE 3: Learn coordinate refinement (3D structure)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PHASE 3: Learning 3D Coordinate Refinement")
    print("Teaching the model to refine MDS coordinates using RMSD loss")
    print("=" * 70)

    # Add coordinate refiner to model
    model.use_refiner = True
    model.coord_refiner = CoordinateRefiner(args.embedding_dim, hidden_dim=128).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters with refiner: {n_params:,}")

    # Lower learning rate for phase 3 with cosine annealing
    optimizer = optim.AdamW(model.parameters(), lr=args.lr * 0.5, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.phase3_epochs, eta_min=args.lr * 0.01
    )
    best_loss = float('inf')
    patience = 15
    patience_counter = 0

    for epoch in range(args.phase3_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device, phase=3, use_refiner=True)
        val_loss = validate(model, val_loader, device, phase=3, use_refiner=True)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch+1}/{args.phase3_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.2e}")

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save({
                'phase': 3,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, f"{args.save_dir}/best_phase3.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"Phase 3 complete. Best val loss: {best_loss:.4f}")

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("CURRICULUM TRAINING COMPLETE")
    print("=" * 70)
    print(f"Phase 1 (1D): {args.phase1_epochs} epochs - backbone geometry")
    print(f"Phase 2 (2D): {args.phase2_epochs} epochs - full distances")
    print(f"Phase 3 (3D): {args.phase3_epochs} epochs - coordinate refinement")
    print(f"\nSaved models:")
    print(f"  - {args.save_dir}/best_phase1.pt")
    print(f"  - {args.save_dir}/best_phase2.pt (also saved as best_model.pt)")
    print(f"  - {args.save_dir}/best_phase3.pt")


if __name__ == "__main__":
    main()
