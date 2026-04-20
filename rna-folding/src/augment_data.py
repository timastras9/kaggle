"""
RNA Data Augmentation Pipeline

Takes 55 original structures and generates ~5000 augmented samples:
1. Mutate sequences at low rate (preserve fold)
2. Use RNAfold to verify 2D structure is preserved
3. Keep original distance matrix (homology assumption)
4. Add secondary structure constraints
"""

import json
import numpy as np
import RNA
from pathlib import Path
import random
from collections import defaultdict


def mutate_sequence(seq, mutation_rate=0.01):
    """Mutate RNA sequence at given rate."""
    bases = ['A', 'U', 'G', 'C']
    mutated = list(seq)

    for i in range(len(mutated)):
        if random.random() < mutation_rate:
            # Mutate to a different base
            current = mutated[i]
            options = [b for b in bases if b != current]
            mutated[i] = random.choice(options)

    return ''.join(mutated)


def get_secondary_structure(seq):
    """Get 2D structure from RNAfold."""
    fc = RNA.fold_compound(seq)
    ss, mfe = fc.mfe()
    return ss, mfe


def parse_dot_bracket(ss):
    """Parse dot-bracket notation to get base pairs."""
    pairs = {}
    stack = []

    for i, c in enumerate(ss):
        if c == '(':
            stack.append(i)
        elif c == ')':
            if stack:
                j = stack.pop()
                pairs[j] = i
                pairs[i] = j

    return pairs


def compute_secondary_constraints(seq, ss):
    """
    Generate distance constraints from secondary structure.

    Returns dict of (i,j) -> expected distance
    """
    L = len(seq)
    pairs = parse_dot_bracket(ss)

    constraints = {}

    # Adjacent nucleotides: ~5.5A (C1'-C1' distance)
    for i in range(L - 1):
        constraints[(i, i + 1)] = 5.5
        constraints[(i + 1, i)] = 5.5

    # Base pairs: ~7-10A for Watson-Crick pairs
    for i, j in pairs.items():
        if i < j:
            constraints[(i, j)] = 8.5
            constraints[(j, i)] = 8.5

    return constraints


def add_noise_to_distances(distances, noise_level=0.1):
    """Add small noise to distance matrix."""
    L = len(distances)
    noise = np.random.randn(L, L) * noise_level
    noise = (noise + noise.T) / 2  # Symmetric
    np.fill_diagonal(noise, 0)

    noisy = distances + noise
    noisy = np.maximum(noisy, 0)  # Keep positive

    return noisy


def augment_sample(item, n_augments=100, mutation_rate=0.01):
    """
    Generate augmented samples from a single structure.

    Strategy:
    - Small mutations (1%) typically preserve 3D fold
    - Use original distance matrix as template
    - Add small noise to distances
    - Filter by secondary structure similarity
    """
    seq = item['sequence']
    distances = np.array(item['distances'])

    # Get original secondary structure
    orig_ss, orig_mfe = get_secondary_structure(seq)

    augmented = []
    attempts = 0
    max_attempts = n_augments * 3

    while len(augmented) < n_augments and attempts < max_attempts:
        attempts += 1

        # Mutate sequence
        mut_seq = mutate_sequence(seq, mutation_rate)

        if mut_seq == seq:
            continue  # Skip if no mutation happened

        # Get mutant secondary structure
        mut_ss, mut_mfe = get_secondary_structure(mut_seq)

        # Check if 2D structure is preserved (at least 70% similar)
        orig_pairs = set(parse_dot_bracket(orig_ss).items())
        mut_pairs = set(parse_dot_bracket(mut_ss).items())

        if len(orig_pairs) > 0:
            similarity = len(orig_pairs & mut_pairs) / len(orig_pairs)
        else:
            similarity = 1.0 if len(mut_pairs) == 0 else 0.0

        if similarity >= 0.7:
            # Good mutation - keep similar distance matrix with small noise
            noisy_dist = add_noise_to_distances(distances, noise_level=0.2)

            augmented.append({
                'sequence': mut_seq,
                'distances': noisy_dist.tolist(),
                'pdb_id': f"{item['pdb_id']}_aug{len(augmented)}",
                'original_pdb': item['pdb_id'],
                'ss_similarity': similarity
            })

    return augmented


def main():
    # Load original data
    data_path = Path('data/rna_training_data.json')
    with open(data_path, 'r') as f:
        original_data = json.load(f)

    print(f"Loaded {len(original_data)} original structures")

    # Generate augmented data
    augmented_data = []

    # Keep original data
    for item in original_data:
        augmented_data.append({
            'sequence': item['sequence'],
            'distances': item['distances'],
            'pdb_id': item['pdb_id'],
            'original_pdb': item['pdb_id'],
            'coords': item.get('coords', None)  # Keep coords for originals
        })

    print(f"Augmenting data (target: ~100 per structure)...")

    for i, item in enumerate(original_data):
        augs = augment_sample(item, n_augments=100, mutation_rate=0.02)
        augmented_data.extend(augs)
        print(f"  {item['pdb_id']}: {len(augs)} augments")

    # Save augmented data
    output_path = Path('data/rna_augmented_data.json')
    with open(output_path, 'w') as f:
        json.dump(augmented_data, f)

    print(f"\nSaved {len(augmented_data)} samples to {output_path}")
    print(f"  Original: {len(original_data)}")
    print(f"  Augmented: {len(augmented_data) - len(original_data)}")

    # Print some stats
    lengths = [len(d['sequence']) for d in augmented_data]
    print(f"\nSequence length stats:")
    print(f"  Min: {min(lengths)}, Max: {max(lengths)}, Mean: {np.mean(lengths):.1f}")


if __name__ == "__main__":
    main()
