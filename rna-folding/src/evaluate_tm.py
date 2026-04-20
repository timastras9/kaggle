"""
Evaluate TM-score on predicted structures.
"""

import torch
import numpy as np
import json
from pathlib import Path

from model import RNA2Coords, encode_sequence, distance_to_coords

# Try to import quantum models
try:
    from model_quantum import QuantumRNA2Coords
    HAS_QUANTUM = True
except ImportError:
    HAS_QUANTUM = False

try:
    from model_hybrid_quantum import HybridQuantumRNA
    HAS_HYBRID = True
except ImportError:
    HAS_HYBRID = False


def tm_score(pred_coords, true_coords):
    """
    Compute TM-score between predicted and true coordinates.

    TM-score = (1/L) * sum_i(1 / (1 + (d_i/d0)^2))
    where d0 = 1.24 * (L - 15)^(1/3) - 1.8 for L > 21
    """
    L = len(pred_coords)

    # Normalize length factor
    if L > 21:
        d0 = 1.24 * (L - 15) ** (1/3) - 1.8
    else:
        d0 = 0.5

    d0 = max(d0, 0.5)  # Minimum d0

    # Center both structures
    pred_centered = pred_coords - pred_coords.mean(axis=0)
    true_centered = true_coords - true_coords.mean(axis=0)

    # Kabsch alignment (optimal rotation)
    H = pred_centered.T @ true_centered
    U, S, Vt = np.linalg.svd(H)

    # Handle reflection
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T

    # Rotate prediction to align with truth
    pred_aligned = pred_centered @ R.T

    # Compute per-residue distances after alignment
    distances = np.linalg.norm(pred_aligned - true_centered, axis=1)

    # TM-score
    tm = np.sum(1 / (1 + (distances / d0) ** 2)) / L

    return tm, distances


def rmsd(pred_coords, true_coords):
    """Compute RMSD after alignment."""
    pred_centered = pred_coords - pred_coords.mean(axis=0)
    true_centered = true_coords - true_coords.mean(axis=0)

    H = pred_centered.T @ true_centered
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T

    pred_aligned = pred_centered @ R.T

    return np.sqrt(np.mean(np.sum((pred_aligned - true_centered) ** 2, axis=1)))


def main():
    import os
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load model - detect type from checkpoint
    checkpoint = torch.load('checkpoints/best_model.pt', map_location=device, weights_only=False)

    # Check model type from checkpoint
    if 'args' in checkpoint and 'model_type' in checkpoint.get('args', {}):
        args = checkpoint['args']
        if args['model_type'] == 'hybrid_quantum':
            model = HybridQuantumRNA(embed_dim=256, hidden_dim=512).to(device)
            print("Loaded HYBRID QUANTUM model")
        elif args['model_type'] == 'quantum':
            model = QuantumRNA2Coords(
                embed_dim=args.get('embed_dim', 128),
                hidden_dim=args.get('hidden_dim', 256),
                num_layers=args.get('num_layers', 3),
                num_heads=4,
                vqc_depth=args.get('vqc_depth', 2)
            ).to(device)
            print("Loaded QUANTUM model")
        else:
            model = RNA2Coords(embedding_dim=256, hidden_dim=512).to(device)
            print("Loaded standard model")
    elif 'args' in checkpoint and 'vqc_depth' in checkpoint.get('args', {}):
        # Old quantum checkpoint format
        args = checkpoint['args']
        model = QuantumRNA2Coords(
            embed_dim=args.get('embed_dim', 128),
            hidden_dim=args.get('hidden_dim', 256),
            num_layers=args.get('num_layers', 3),
            num_heads=4,
            vqc_depth=args.get('vqc_depth', 2)
        ).to(device)
        print("Loaded QUANTUM model")
    else:
        # Standard model
        model = RNA2Coords(embedding_dim=256, hidden_dim=512).to(device)
        print("Loaded standard model")

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded model with val_loss: {checkpoint['val_loss']:.4f}")

    # Load test data
    with open('data/rna_training_data.json', 'r') as f:
        data = json.load(f)

    print(f"\nEvaluating on {len(data)} structures...")
    print("-" * 60)

    tm_scores = []
    rmsd_values = []
    dist_maes = []

    for item in data:
        seq = item['sequence']
        true_coords = np.array(item['coords'])
        true_dist = np.array(item['distances'])

        # Predict
        tokens = encode_sequence(seq).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_dist = model(tokens)[0].cpu().numpy()

        # Distance MAE
        dist_mae = np.mean(np.abs(pred_dist - true_dist))
        dist_maes.append(dist_mae)

        # Convert to coordinates via MDS
        pred_coords = distance_to_coords(pred_dist)

        # Compute metrics
        tm, _ = tm_score(pred_coords, true_coords)
        r = rmsd(pred_coords, true_coords)

        tm_scores.append(tm)
        rmsd_values.append(r)

        print(f"{item['pdb_id']:6s} | len={len(seq):3d} | dist_MAE={dist_mae:.2f}Å | RMSD={r:.2f}Å | TM={tm:.3f}")

    print("-" * 60)
    print(f"SUMMARY:")
    print(f"  Distance MAE: {np.mean(dist_maes):.3f}Å (±{np.std(dist_maes):.3f})")
    print(f"  RMSD:         {np.mean(rmsd_values):.3f}Å (±{np.std(rmsd_values):.3f})")
    print(f"  TM-score:     {np.mean(tm_scores):.3f} (±{np.std(tm_scores):.3f})")
    print(f"  TM > 0.5:     {sum(1 for t in tm_scores if t > 0.5)}/{len(tm_scores)}")
    print(f"  TM > 0.58:    {sum(1 for t in tm_scores if t > 0.58)}/{len(tm_scores)}")

    return np.mean(tm_scores)


if __name__ == "__main__":
    main()
