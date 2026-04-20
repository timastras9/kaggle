"""
RNA 3D Structure Prediction Model - Distance-Based Approach

Simple and fast:
1. Embed RNA sequence
2. Predict pairwise C1'-C1' distances with MLP
3. Convert distances to 3D coords with MDS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial.distance import squareform
from sklearn.manifold import MDS


# RNA vocabulary
RNA_VOCAB = {'A': 0, 'U': 1, 'G': 2, 'C': 3, 'N': 4, 'pad': 5}
VOCAB_SIZE = len(RNA_VOCAB)


def get_rel_pos_bucket(rel_pos, max_len=512, num_buckets=32):
    """
    Convert relative positions to log-spaced buckets (like T5).
    This gives finer resolution for nearby positions and coarser for distant ones.
    """
    device = rel_pos.device
    boundaries = torch.logspace(0, np.log2(max_len), num_buckets - 1, base=2, device=device)
    bucket = torch.bucketize(rel_pos.float(), boundaries)
    return bucket


class RNAEmbedding(nn.Module):
    """Learnable RNA sequence embeddings."""

    def __init__(self, embedding_dim=256):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.embed = nn.Embedding(VOCAB_SIZE, embedding_dim, padding_idx=RNA_VOCAB['pad'])

        # Add positional information
        self.pos_embed = nn.Embedding(2048, embedding_dim)

        # Small transformer to contextualize embeddings
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=8,
            dim_feedforward=embedding_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, tokens, mask=None):
        B, L = tokens.shape
        device = tokens.device

        x = self.embed(tokens)
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(pos)

        # Create attention mask for padding
        if mask is not None:
            attn_mask = ~mask  # TransformerEncoder expects True for positions to mask
        else:
            attn_mask = None

        x = self.encoder(x, src_key_padding_mask=attn_mask)
        return self.norm(x)


class DistancePredictor(nn.Module):
    """
    Predicts pairwise distances from sequence embeddings.
    Uses relative position embeddings with log-spaced buckets.
    """

    def __init__(self, embedding_dim=256, hidden_dim=512, num_rel_buckets=32, rel_pos_dim=64):
        super().__init__()

        self.num_rel_buckets = num_rel_buckets

        # Relative position embedding (log-spaced buckets like T5)
        self.rel_pos_embed = nn.Embedding(num_rel_buckets, rel_pos_dim)

        # Project pairs of embeddings + relative position to distance
        self.pair_net = nn.Sequential(
            nn.Linear(embedding_dim * 2 + rel_pos_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, embeddings):
        """
        Args:
            embeddings: (B, L, D) per-residue embeddings

        Returns:
            distances: (B, L, L) predicted pairwise distances
        """
        B, L, D = embeddings.shape
        device = embeddings.device

        # Create all pairs
        left = embeddings.unsqueeze(2).expand(-1, -1, L, -1)   # (B, L, L, D)
        right = embeddings.unsqueeze(1).expand(-1, L, -1, -1)  # (B, L, L, D)

        # Compute relative positions and get log-spaced bucket embeddings
        i_idx = torch.arange(L, device=device)
        j_idx = torch.arange(L, device=device)
        rel_pos = torch.abs(i_idx.unsqueeze(1) - j_idx.unsqueeze(0))  # (L, L)
        rel_bucket = get_rel_pos_bucket(rel_pos, num_buckets=self.num_rel_buckets)  # (L, L)
        rel_emb = self.rel_pos_embed(rel_bucket)  # (L, L, rel_pos_dim)
        rel_emb = rel_emb.unsqueeze(0).expand(B, -1, -1, -1)  # (B, L, L, rel_pos_dim)

        # Concatenate pairs with relative position embedding
        pairs = torch.cat([left, right, rel_emb], dim=-1)  # (B, L, L, 2D + rel_pos_dim)

        # Predict distances
        distances = self.pair_net(pairs).squeeze(-1)  # (B, L, L)

        # Make symmetric and positive
        distances = (distances + distances.transpose(-1, -2)) / 2
        distances = F.relu(distances)  # Distances must be positive

        return distances


class CoordinateRefiner(nn.Module):
    """
    Refines MDS coordinates using learned transformations.
    Takes initial coordinates and embeddings, outputs refined coordinates.
    """

    def __init__(self, embedding_dim=256, hidden_dim=128):
        super().__init__()

        # Input: 3D coords + embedding features
        self.refine_net = nn.Sequential(
            nn.Linear(3 + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)  # Delta to add to coordinates
        )

    def forward(self, coords, embeddings):
        """
        Args:
            coords: (B, L, 3) MDS coordinates
            embeddings: (B, L, D) sequence embeddings

        Returns:
            refined_coords: (B, L, 3) refined coordinates
        """
        # Concatenate coords with embeddings
        x = torch.cat([coords, embeddings], dim=-1)  # (B, L, 3+D)

        # Predict delta
        delta = self.refine_net(x)  # (B, L, 3)

        # Add residual
        return coords + delta


class RNA2Coords(nn.Module):
    """
    Simple, fast RNA to coordinates model.
    Predicts distances, then optionally refines coordinates.
    """

    def __init__(self, embedding_dim=256, hidden_dim=512, freeze_backbone=False, use_refiner=False):
        super().__init__()

        self.embedder = RNAEmbedding(embedding_dim)
        self.distance_predictor = DistancePredictor(embedding_dim, hidden_dim)

        self.use_refiner = use_refiner
        if use_refiner:
            self.coord_refiner = CoordinateRefiner(embedding_dim, hidden_dim=128)

        if freeze_backbone:
            for param in self.embedder.parameters():
                param.requires_grad = False

    def forward(self, tokens, mask=None):
        """
        Args:
            tokens: (B, L) RNA sequence tokens

        Returns:
            distances: (B, L, L) predicted pairwise distances
        """
        embeddings = self.embedder(tokens, mask)
        distances = self.distance_predictor(embeddings)
        return distances

    def forward_coords(self, tokens, mask=None, true_coords=None):
        """
        Full differentiable forward pass including coordinate prediction.

        Args:
            tokens: (B, L) RNA sequence tokens
            mask: (B, L) sequence mask
            true_coords: (B, L, 3) optional true coordinates for supervised training

        Returns:
            distances: (B, L, L) predicted distances
            coords: (B, L, 3) predicted coordinates
        """
        embeddings = self.embedder(tokens, mask)
        distances = self.distance_predictor(embeddings)

        # Get initial coordinates from differentiable MDS-like operation
        # Use a simple approach: predict coordinates directly from embeddings
        # This avoids the non-differentiable classical MDS step during training
        if self.use_refiner:
            # Get MDS coordinates (non-differentiable, detached)
            B = tokens.shape[0]
            coords_list = []
            for i in range(B):
                if mask is not None:
                    L = mask[i].sum().item()
                else:
                    L = tokens.shape[1]
                dist_matrix = distances[i, :L, :L].detach().cpu().numpy()
                coords = distance_to_coords(dist_matrix, refine=False)
                # Pad to full length
                full_coords = np.zeros((tokens.shape[1], 3))
                full_coords[:L] = coords
                coords_list.append(full_coords)

            mds_coords = torch.tensor(np.stack(coords_list), dtype=torch.float32, device=tokens.device)

            # Refine coordinates (differentiable)
            refined_coords = self.coord_refiner(mds_coords, embeddings)
            return distances, refined_coords

        return distances, None

    def predict_coords(self, tokens, mask=None):
        """
        Full pipeline: tokens -> distances -> 3D coordinates via MDS.
        """
        with torch.no_grad():
            if self.use_refiner:
                distances, coords = self.forward_coords(tokens, mask)
                if coords is not None:
                    # Convert to list of numpy arrays
                    coords_list = []
                    B = tokens.shape[0]
                    for i in range(B):
                        if mask is not None:
                            L = mask[i].sum().item()
                        else:
                            L = tokens.shape[1]
                        coords_list.append(coords[i, :L].cpu().numpy())
                    return coords_list

            distances = self.forward(tokens, mask)

        # Convert each sample's distances to coordinates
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


def distance_to_coords(dist_matrix, n_components=3, refine=True, n_refine_steps=100):
    """
    Convert distance matrix to 3D coordinates using classical MDS + optional refinement.

    Args:
        dist_matrix: (L, L) numpy array of pairwise distances
        refine: Whether to refine coordinates with gradient descent

    Returns:
        coords: (L, 3) numpy array of 3D coordinates
    """
    # MDS expects symmetric distance matrix
    dist_matrix = (dist_matrix + dist_matrix.T) / 2
    np.fill_diagonal(dist_matrix, 0)
    dist_matrix = np.clip(dist_matrix, 0, None)

    L = len(dist_matrix)

    # Classical MDS (analytical solution - faster and more stable)
    # Double centering
    D_sq = dist_matrix ** 2
    H = np.eye(L) - np.ones((L, L)) / L
    B = -0.5 * H @ D_sq @ H

    # Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(B)

    # Sort by eigenvalue descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Take top 3 components
    eigenvalues_3 = np.maximum(eigenvalues[:n_components], 0)  # Clip negative eigenvalues
    coords = eigenvectors[:, :n_components] * np.sqrt(eigenvalues_3)

    if refine and L > 3:
        # Refine with gradient descent to minimize distance error
        coords = _refine_coords(coords, dist_matrix, n_steps=n_refine_steps)
        # Clamp sharp angles
        coords = _check_and_fix_angles(coords, max_angle=120)

    return coords


def _refine_coords(coords, target_dist, n_steps=100, lr=0.1):
    """Refine coordinates with gradient descent to match target distances."""
    coords = coords.copy()
    L = len(coords)

    for step in range(n_steps):
        # Compute current distances
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        current_dist = np.sqrt(np.sum(diff ** 2, axis=-1) + 1e-8)

        # Distance error (ignore diagonal)
        mask = ~np.eye(L, dtype=bool)
        error = (current_dist - target_dist) * mask

        # Gradient: move coords to reduce distance error
        # d(||x_i - x_j||) / d(x_i) = (x_i - x_j) / ||x_i - x_j||
        grad = np.zeros_like(coords)
        for i in range(L):
            for j in range(L):
                if i != j and current_dist[i, j] > 1e-6:
                    direction = (coords[i] - coords[j]) / current_dist[i, j]
                    grad[i] += error[i, j] * direction

        # Decay learning rate
        current_lr = lr * (1 - step / n_steps)
        coords -= current_lr * grad / L

    # Fix chirality at the end
    coords = _fix_chirality(coords)

    return coords


def _is_left_handed(coords):
    """
    Check if structure is left-handed using cross product geometry.
    Uses vectors from middle residue to neighbors and checks handedness.
    """
    if len(coords) < 3:
        return False

    # v1: from middle to next, v2: from middle to previous
    v1 = coords[2:] - coords[1:-1]
    v2 = coords[:-2] - coords[1:-1]

    # Cross product and dot with displacement
    cross = np.cross(v2, v1)
    dot = np.sum(cross * (coords[2:] - coords[:-2]), axis=1)

    # >50% left-handed means structure is left-handed
    return np.mean(dot < 0) > 0.5


def _fix_chirality(coords):
    """
    Check and fix chirality of the backbone.
    RNA has right-handed chirality. If structure is left-handed, mirror it.
    """
    if len(coords) < 3:
        return coords

    if _is_left_handed(coords):
        # Mirror one axis to flip handedness
        coords = coords * np.array([-1, 1, 1])

    return coords


def _check_and_fix_angles(coords, max_angle=120):
    """
    Check backbone angles and smooth out sharp turns.
    Clamps angles > max_angle degrees.
    """
    L = len(coords)
    if L < 3:
        return coords

    coords = coords.copy()

    for i in range(1, L - 1):
        v1 = coords[i] - coords[i - 1]
        v2 = coords[i + 1] - coords[i]

        # Compute angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1, 1)
        angle = np.arccos(cos_angle) * 180 / np.pi

        # If angle is too sharp, smooth it
        if angle > max_angle:
            # Move the middle point towards the line connecting neighbors
            midpoint = (coords[i - 1] + coords[i + 1]) / 2
            # Blend current position with midpoint
            blend = (angle - max_angle) / (180 - max_angle)
            blend = min(blend, 0.5)  # Don't move too much
            coords[i] = coords[i] * (1 - blend) + midpoint * blend

    return coords


def encode_sequence(seq):
    """Convert RNA sequence string to tensor."""
    return torch.tensor([RNA_VOCAB.get(c.upper(), RNA_VOCAB['N']) for c in seq])


def collate_sequences(sequences):
    """Collate variable length sequences with padding."""
    max_len = max(len(s) for s in sequences)
    batch = torch.full((len(sequences), max_len), RNA_VOCAB['pad'], dtype=torch.long)
    mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)

    for i, seq in enumerate(sequences):
        batch[i, :len(seq)] = seq
        mask[i, :len(seq)] = True

    return batch, mask


class DistanceLoss(nn.Module):
    """
    L1 loss on predicted vs true distances with physics constraints.
    Penalizes adjacent C1'-C1' distances outside typical range.
    Includes triangle inequality regularization for metric consistency.
    """

    def __init__(self, max_dist=50.0, bond_min=5.0, bond_max=6.5, bond_weight=0.5,
                 triangle_weight=0.1, n_triplets=100):
        super().__init__()
        self.max_dist = max_dist
        # C1'-C1' distance for adjacent nucleotides in RNA is ~5.3-6.0Å
        self.bond_min = bond_min
        self.bond_max = bond_max
        self.bond_weight = bond_weight
        self.triangle_weight = triangle_weight
        self.n_triplets = n_triplets  # Number of triplets to sample per sequence

    def triangle_inequality_loss(self, pred_dist, mask=None):
        """
        Penalize triangle inequality violations.
        For any i, j, k: d(i,k) <= d(i,j) + d(j,k)

        We sample triplets to avoid O(L^3) complexity.
        """
        B, L, _ = pred_dist.shape

        if L < 3:
            return torch.tensor(0.0, device=pred_dist.device)

        violations = []

        for b in range(B):
            # Determine valid positions
            if mask is not None:
                valid_idx = torch.where(mask[b])[0]
                n_valid_pos = len(valid_idx)
            else:
                valid_idx = torch.arange(L, device=pred_dist.device)
                n_valid_pos = L

            if n_valid_pos < 3:
                continue

            # Sample triplets
            n_sample = min(self.n_triplets, n_valid_pos * (n_valid_pos - 1) * (n_valid_pos - 2) // 6)

            # Random triplet indices
            triplet_idx = torch.randint(0, n_valid_pos, (n_sample, 3), device=pred_dist.device)
            # Ensure distinct indices in each triplet
            distinct_mask = (triplet_idx[:, 0] != triplet_idx[:, 1]) & \
                           (triplet_idx[:, 1] != triplet_idx[:, 2]) & \
                           (triplet_idx[:, 0] != triplet_idx[:, 2])
            triplet_idx = triplet_idx[distinct_mask]

            if len(triplet_idx) == 0:
                continue

            # Map to actual indices
            i_idx = valid_idx[triplet_idx[:, 0]]
            j_idx = valid_idx[triplet_idx[:, 1]]
            k_idx = valid_idx[triplet_idx[:, 2]]

            # Get distances
            d_ij = pred_dist[b, i_idx, j_idx]
            d_jk = pred_dist[b, j_idx, k_idx]
            d_ik = pred_dist[b, i_idx, k_idx]

            # Triangle inequality: d_ik <= d_ij + d_jk
            # Violation if d_ik > d_ij + d_jk
            v1 = F.relu(d_ik - d_ij - d_jk)
            v2 = F.relu(d_ij - d_ik - d_jk)
            v3 = F.relu(d_jk - d_ij - d_ik)

            # Stack and collect all violations
            violations.append(v1)
            violations.append(v2)
            violations.append(v3)

        if len(violations) > 0:
            all_violations = torch.cat(violations)
            return all_violations.mean()
        return torch.tensor(0.0, device=pred_dist.device)

    def forward(self, pred_dist, true_dist, mask=None):
        """
        Args:
            pred_dist: (B, L, L) predicted distances
            true_dist: (B, L, L) ground truth distances
            mask: (B, L) sequence mask

        Returns:
            loss: scalar L1 loss + physics penalty + triangle inequality
        """
        if mask is not None:
            pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
        else:
            pair_mask = torch.ones_like(pred_dist, dtype=torch.bool)

        # Clip distances to max
        pred_dist = torch.clamp(pred_dist, 0, self.max_dist)
        true_dist = torch.clamp(true_dist, 0, self.max_dist)

        # Create distance-weighted mask: closer pairs matter more
        B, L, _ = pred_dist.shape
        device = pred_dist.device
        i_idx = torch.arange(L, device=device).unsqueeze(1)
        j_idx = torch.arange(L, device=device).unsqueeze(0)
        seq_dist = torch.abs(i_idx - j_idx).float()

        # Weight: local pairs (seq_dist < 5) get weight 2.0, others get 1.0
        local_weight = torch.where(seq_dist < 5, 2.0, 1.0)
        local_weight = local_weight.unsqueeze(0).expand(B, -1, -1)

        # Weighted L1 loss
        errors = torch.abs(pred_dist - true_dist)
        weighted_errors = errors * local_weight
        dist_loss = weighted_errors[pair_mask].mean()

        # Physics loss: penalize adjacent bonds outside typical range
        B, L, _ = pred_dist.shape
        if L > 1:
            # Get adjacent distances (i, i+1)
            adj_dist = torch.diagonal(pred_dist, offset=1, dim1=1, dim2=2)  # (B, L-1)

            # Penalize bonds too short
            too_short = F.relu(self.bond_min - adj_dist)
            # Penalize bonds too long
            too_long = F.relu(adj_dist - self.bond_max)

            # Apply mask for valid adjacent pairs
            if mask is not None:
                adj_mask = mask[:, :-1] & mask[:, 1:]
                bond_loss = (too_short[adj_mask].mean() + too_long[adj_mask].mean())
            else:
                bond_loss = too_short.mean() + too_long.mean()
        else:
            bond_loss = 0.0

        # Triangle inequality regularization
        triangle_loss = self.triangle_inequality_loss(pred_dist, mask)

        total_loss = dist_loss + self.bond_weight * bond_loss + self.triangle_weight * triangle_loss

        return total_loss


class CoordinateLoss(nn.Module):
    """
    Loss on predicted coordinates vs true coordinates.
    Uses RMSD-like loss with Kabsch alignment.
    """

    def __init__(self):
        super().__init__()

    def forward(self, pred_coords, true_coords, mask=None):
        """
        Args:
            pred_coords: (B, L, 3) predicted coordinates
            true_coords: (B, L, 3) ground truth coordinates
            mask: (B, L) sequence mask

        Returns:
            loss: scalar coordinate loss
        """
        B = pred_coords.shape[0]
        total_loss = 0.0
        n_valid = 0

        for b in range(B):
            if mask is not None:
                L = mask[b].sum().item()
                pred = pred_coords[b, :L]
                true = true_coords[b, :L]
            else:
                pred = pred_coords[b]
                true = true_coords[b]

            # Center both
            pred_centered = pred - pred.mean(dim=0, keepdim=True)
            true_centered = true - true.mean(dim=0, keepdim=True)

            # Optimal rotation via Kabsch (differentiable SVD)
            H = pred_centered.T @ true_centered
            U, S, Vt = torch.linalg.svd(H)

            # Handle reflection
            d = torch.sign(torch.linalg.det(Vt.T @ U.T))
            diag = torch.diag(torch.tensor([1., 1., d], device=pred.device))
            R = Vt.T @ diag @ U.T

            # Rotate prediction
            pred_aligned = pred_centered @ R.T

            # RMSD loss
            rmsd = torch.sqrt(((pred_aligned - true_centered) ** 2).sum(dim=-1).mean() + 1e-8)
            total_loss += rmsd
            n_valid += 1

        return total_loss / max(n_valid, 1)


class CurriculumLoss(nn.Module):
    """
    Curriculum learning loss that transitions from 1D -> 2D -> 3D.

    Phase 1: Only sequential (adjacent) distances
    Phase 2: All pairwise distances
    Phase 3: Distance + coordinate loss
    """

    def __init__(self, max_dist=50.0, triangle_weight=0.1, coord_weight=0.5):
        super().__init__()
        self.distance_loss = DistanceLoss(max_dist=max_dist, triangle_weight=triangle_weight)
        self.coord_loss = CoordinateLoss()
        self.coord_weight = coord_weight

    def forward(self, pred_dist, true_dist, pred_coords=None, true_coords=None,
                mask=None, phase=3, progress=1.0):
        """
        Args:
            pred_dist: (B, L, L) predicted distances
            true_dist: (B, L, L) ground truth distances
            pred_coords: (B, L, 3) predicted coordinates (phase 3)
            true_coords: (B, L, 3) ground truth coordinates (phase 3)
            mask: (B, L) sequence mask
            phase: 1=sequential only, 2=full distances, 3=distances+coords
            progress: 0-1 progress within current phase (for smooth transitions)

        Returns:
            loss: combined loss for current curriculum phase
        """
        B, L, _ = pred_dist.shape

        if phase == 1:
            # Phase 1: Only sequential distances (adjacent pairs)
            if mask is not None:
                pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
            else:
                pair_mask = torch.ones_like(pred_dist, dtype=torch.bool)

            # Create mask for sequential pairs only
            seq_mask = torch.zeros_like(pred_dist, dtype=torch.bool)
            for offset in [-1, 1]:
                diag = torch.diagonal(torch.ones(L, L, dtype=torch.bool, device=pred_dist.device),
                                      offset=offset)
                if offset == 1:
                    seq_mask[:, :-1, 1:] |= torch.diag(diag)
                else:
                    seq_mask[:, 1:, :-1] |= torch.diag(diag)

            combined_mask = pair_mask & seq_mask

            pred_seq = pred_dist[combined_mask]
            true_seq = true_dist[combined_mask]

            return F.l1_loss(pred_seq, true_seq)

        elif phase == 2:
            # Phase 2: Full pairwise distances
            return self.distance_loss(pred_dist, true_dist, mask)

        else:
            # Phase 3: Distance + coordinate loss
            dist_loss = self.distance_loss(pred_dist, true_dist, mask)

            if pred_coords is not None and true_coords is not None:
                coord_loss = self.coord_loss(pred_coords, true_coords, mask)
                # Blend based on progress
                alpha = min(progress, 1.0) * self.coord_weight
                return dist_loss + alpha * coord_loss

            return dist_loss


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    model = RNA2Coords(
        embedding_dim=256,
        hidden_dim=512
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {n_params:,}")
    print(f"Trainable parameters: {trainable:,}")

    # Test forward pass
    test_seq = "AUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC"
    tokens = encode_sequence(test_seq).unsqueeze(0).to(device)

    print(f"\nInput sequence: {test_seq}")
    print(f"Input shape: {tokens.shape}")

    # Predict distances
    with torch.no_grad():
        distances = model(tokens)

    print(f"Distance matrix shape: {distances.shape}")
    print(f"Distance range: [{distances.min().item():.2f}, {distances.max().item():.2f}]")

    # Convert to coordinates
    print("\nConverting distances to 3D coordinates...")
    coords = model.predict_coords(tokens)
    print(f"Coordinates shape: {coords[0].shape}")
    print(f"First 5 residue coordinates:\n{coords[0][:5]}")

    # Test loss
    print("\nTesting loss computation...")
    fake_true_dist = torch.rand_like(distances) * 30  # Random "true" distances
    loss_fn = DistanceLoss()
    loss = loss_fn(distances, fake_true_dist)
    print(f"Example loss: {loss.item():.4f}")
