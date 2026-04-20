"""
Inference script for RNA 3D structure prediction.
"""

import torch
import numpy as np
import json
import argparse
from pathlib import Path

from model import RNA2Coords, encode_sequence, distance_to_coords


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = RNA2Coords(
        embedding_dim=256,
        hidden_dim=512
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model from {checkpoint_path}")
    print(f"Checkpoint val_loss: {checkpoint.get('val_loss', 'N/A'):.4f}")

    return model


def predict_structure(model, sequence, device):
    """Predict 3D structure for an RNA sequence."""
    tokens = encode_sequence(sequence).unsqueeze(0).to(device)

    with torch.no_grad():
        distances = model(tokens)

    # Convert distances to coordinates
    dist_matrix = distances[0].cpu().numpy()
    coords = distance_to_coords(dist_matrix)

    return coords, dist_matrix


def save_pdb(sequence, coords, output_path):
    """Save predicted structure as PDB file."""
    nuc_atoms = {
        'A': 'N9', 'G': 'N9', 'C': 'N1', 'U': 'N1'
    }

    with open(output_path, 'w') as f:
        f.write(f"HEADER    RNA STRUCTURE PREDICTION\n")
        f.write(f"TITLE     Predicted structure for {sequence[:20]}...\n")

        for i, (nuc, coord) in enumerate(zip(sequence, coords)):
            atom_name = "C1'"  # Using C1' as representative atom
            res_name = nuc if nuc in 'AUGC' else 'N'

            f.write(
                f"ATOM  {i+1:5d}  {atom_name:<4s}{res_name:>3s} A{i+1:4d}    "
                f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00  0.00           C\n"
            )

        f.write("END\n")

    print(f"Saved PDB to {output_path}")


def evaluate_prediction(pred_coords, true_coords):
    """Compute RMSD between predicted and true coordinates."""
    # Center both structures
    pred_centered = pred_coords - pred_coords.mean(axis=0)
    true_centered = true_coords - true_coords.mean(axis=0)

    # Compute RMSD
    rmsd = np.sqrt(np.mean(np.sum((pred_centered - true_centered) ** 2, axis=1)))

    return rmsd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt')
    parser.add_argument('--sequence', type=str, default=None, help='RNA sequence to predict')
    parser.add_argument('--data', type=str, default='data/rna_training_data.json', help='Test on training data')
    parser.add_argument('--output', type=str, default='predictions', help='Output directory')
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load model
    model = load_model(args.checkpoint, device)

    # Create output directory
    Path(args.output).mkdir(exist_ok=True)

    if args.sequence:
        # Predict single sequence
        print(f"\nPredicting structure for: {args.sequence}")
        coords, dist_matrix = predict_structure(model, args.sequence, device)

        print(f"Predicted coordinates shape: {coords.shape}")
        print(f"First 5 coordinates:\n{coords[:5]}")

        # Save PDB
        save_pdb(args.sequence, coords, f"{args.output}/predicted.pdb")

    else:
        # Evaluate on training data
        print(f"\nEvaluating on {args.data}")

        with open(args.data, 'r') as f:
            data = json.load(f)

        rmsd_values = []

        for i, item in enumerate(data[:10]):  # Test first 10
            sequence = item['sequence']
            true_coords = np.array(item['coords'])

            pred_coords, dist_matrix = predict_structure(model, sequence, device)

            # Compute predicted distances and compare
            pred_dist = np.zeros((len(sequence), len(sequence)))
            for i in range(len(sequence)):
                for j in range(len(sequence)):
                    pred_dist[i, j] = np.linalg.norm(pred_coords[i] - pred_coords[j])

            true_dist = np.array(item['distances'])

            # Distance MAE
            dist_mae = np.mean(np.abs(pred_dist - true_dist))

            print(f"{item['pdb_id']}: len={len(sequence)}, dist_MAE={dist_mae:.2f}A")

            # Save sample PDB
            if i < 3:
                save_pdb(sequence, pred_coords, f"{args.output}/pred_{item['pdb_id']}.pdb")


if __name__ == "__main__":
    import os
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    main()
