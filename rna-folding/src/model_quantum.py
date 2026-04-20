"""
Quantum-inspired RNA 3D Structure Prediction Model.
Uses VQC layers and quantum attention for distance prediction.
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from quantum_layer import QuantumRNAEncoder, VQCLayer
from model import RNA_VOCAB, VOCAB_SIZE, get_rel_pos_bucket, distance_to_coords, DistanceLoss


class QuantumDistancePredictor(nn.Module):
    """
    Predicts pairwise distances using quantum-inspired layers.
    """

    def __init__(self, embed_dim=256, hidden_dim=512, num_rel_buckets=32, vqc_depth=2):
        super().__init__()

        self.num_rel_buckets = num_rel_buckets

        # Relative position embedding
        self.rel_pos_embed = nn.Embedding(num_rel_buckets, 64)

        # VQC for pair processing
        self.pair_vqc = VQCLayer(embed_dim * 2 + 64, hidden_dim, depth=vqc_depth)

        # Distance prediction head
        self.dist_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, embeddings):
        B, L, D = embeddings.shape
        device = embeddings.device

        # Create all pairs
        left = embeddings.unsqueeze(2).expand(-1, -1, L, -1)
        right = embeddings.unsqueeze(1).expand(-1, L, -1, -1)

        # Relative position embeddings
        i_idx = torch.arange(L, device=device)
        j_idx = torch.arange(L, device=device)
        rel_pos = torch.abs(i_idx.unsqueeze(1) - j_idx.unsqueeze(0))
        rel_bucket = get_rel_pos_bucket(rel_pos, num_buckets=self.num_rel_buckets)
        rel_emb = self.rel_pos_embed(rel_bucket)
        rel_emb = rel_emb.unsqueeze(0).expand(B, -1, -1, -1)

        # Concatenate pair features
        pairs = torch.cat([left, right, rel_emb], dim=-1)

        # Process through VQC (flatten spatial dims)
        B, L1, L2, F = pairs.shape
        pairs_flat = pairs.view(B * L1 * L2, F)
        pairs_vqc = self.pair_vqc(pairs_flat.unsqueeze(1)).squeeze(1)
        pairs_vqc = pairs_vqc.view(B, L1, L2, -1)

        # Predict distances
        distances = self.dist_head(pairs_vqc).squeeze(-1)

        # Make symmetric and positive
        distances = (distances + distances.transpose(-1, -2)) / 2
        distances = torch.relu(distances)

        return distances


class QuantumRNA2Coords(nn.Module):
    """
    Full quantum-inspired RNA to coordinates model.
    """

    def __init__(self, embed_dim=256, hidden_dim=512, num_layers=4, num_heads=4, vqc_depth=2):
        super().__init__()

        self.encoder = QuantumRNAEncoder(
            vocab_size=VOCAB_SIZE,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            vqc_depth=vqc_depth
        )

        self.distance_predictor = QuantumDistancePredictor(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            vqc_depth=vqc_depth
        )

    def forward(self, tokens, mask=None):
        embeddings = self.encoder(tokens, mask)
        distances = self.distance_predictor(embeddings)
        return distances

    def predict_coords(self, tokens, mask=None):
        with torch.no_grad():
            distances = self.forward(tokens, mask)

        coords_list = []
        for i in range(distances.shape[0]):
            if mask is not None:
                L = mask[i].sum().item()
            else:
                L = distances.shape[1]
            dist_matrix = distances[i, :L, :L].cpu().numpy()
            coords = distance_to_coords(dist_matrix)
            coords_list.append(coords)

        return coords_list


def encode_sequence(seq):
    """Convert RNA sequence string to tensor."""
    return torch.tensor([RNA_VOCAB.get(c.upper(), RNA_VOCAB['N']) for c in seq])


if __name__ == "__main__":
    print("Testing Quantum RNA Model...")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Create model
    model = QuantumRNA2Coords(
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_heads=4,
        vqc_depth=2
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Test forward pass
    test_seq = "AUGCAUGCAUGCAUGCAUGC"
    tokens = encode_sequence(test_seq).unsqueeze(0).to(device)

    print(f"\nInput: {test_seq}")
    print(f"Tokens shape: {tokens.shape}")

    distances = model(tokens)
    print(f"Distances shape: {distances.shape}")
    print(f"Distance range: [{distances.min().item():.2f}, {distances.max().item():.2f}]")

    # Test coordinate prediction
    coords = model.predict_coords(tokens)
    print(f"Coordinates shape: {coords[0].shape}")
    print(f"First 5 coords:\n{coords[0][:5]}")
