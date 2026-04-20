"""
Hybrid Model: Standard Transformer + Quantum Enhancement

Keep the working transformer backbone, add quantum-inspired layers
for distance prediction enhancement.
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from model import (
    RNA_VOCAB, VOCAB_SIZE, RNAEmbedding, get_rel_pos_bucket,
    distance_to_coords, DistanceLoss
)


class QuantumPairwiseLayer(nn.Module):
    """
    Quantum-inspired pairwise feature enhancement.
    Uses interference patterns and phase relationships.
    """

    def __init__(self, dim, num_phases=8):
        super().__init__()
        self.dim = dim
        self.num_phases = num_phases

        # Learnable phase angles (like quantum gates)
        self.phases = nn.Parameter(torch.randn(num_phases, dim) * 0.1)

        # Interference weights
        self.interference = nn.Linear(dim * num_phases, dim)

        # Amplitude modulation
        self.amplitude = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh()
        )

    def forward(self, x):
        """Apply quantum interference pattern."""
        # Create phase-shifted copies (like superposition)
        phase_outputs = []
        for i in range(self.num_phases):
            # Apply phase rotation
            phase = self.phases[i]
            cos_p = torch.cos(phase)
            sin_p = torch.sin(phase)

            # Rotate features
            x_rotated = x * cos_p + torch.roll(x, i + 1, dims=-1) * sin_p
            phase_outputs.append(x_rotated)

        # Stack and create interference pattern
        stacked = torch.cat(phase_outputs, dim=-1)  # (B, L, dim * num_phases)

        # Interference combines all phase components
        interference = self.interference(stacked)

        # Amplitude modulation
        amplitude = self.amplitude(x)

        # Final output: amplitude * interference
        return amplitude * interference + x


class QuantumDistanceHead(nn.Module):
    """
    Distance prediction with quantum-inspired pairwise processing.
    """

    def __init__(self, embed_dim=256, hidden_dim=512, num_rel_buckets=32):
        super().__init__()

        self.num_rel_buckets = num_rel_buckets

        # Relative position embedding
        self.rel_pos_embed = nn.Embedding(num_rel_buckets, 64)

        # Quantum enhancement for each embedding
        self.quantum_enhance = QuantumPairwiseLayer(embed_dim, num_phases=4)

        # Pair processing with quantum-enhanced features
        self.pair_net = nn.Sequential(
            nn.Linear(embed_dim * 2 + 64, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, embeddings):
        B, L, D = embeddings.shape
        device = embeddings.device

        # Apply quantum enhancement
        embeddings = self.quantum_enhance(embeddings)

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

        # Predict distances
        distances = self.pair_net(pairs).squeeze(-1)

        # Make symmetric and positive
        distances = (distances + distances.transpose(-1, -2)) / 2
        distances = F.relu(distances)

        return distances


class HybridQuantumRNA(nn.Module):
    """
    Hybrid model: Transformer backbone + Quantum distance head.
    """

    def __init__(self, embed_dim=256, hidden_dim=512):
        super().__init__()

        # Standard transformer backbone (this works well)
        self.embedder = RNAEmbedding(embed_dim)

        # Quantum-enhanced distance prediction
        self.distance_head = QuantumDistanceHead(embed_dim, hidden_dim)

    def forward(self, tokens, mask=None):
        embeddings = self.embedder(tokens, mask)
        distances = self.distance_head(embeddings)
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
    print("Testing Hybrid Quantum RNA Model...")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Create model
    model = HybridQuantumRNA(embed_dim=256, hidden_dim=512).to(device)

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
