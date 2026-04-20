"""
Fetch RNA 3D structures from PDB for training.
"""

import requests
import os
import json
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.PDBIO import PDBIO
import numpy as np
from pathlib import Path
import ssl
import urllib3

# Disable SSL warnings for PDB downloads
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def search_rna_structures(max_results=100):
    """Search PDB for RNA structures."""
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "RNA"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less",
                        "value": 3.0
                    }
                }
            ]
        },
        "return_type": "entry",
        "request_options": {
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
            "paginate": {"start": 0, "rows": max_results}
        }
    }

    response = requests.post(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        json=query,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code == 200:
        data = response.json()
        return [hit["identifier"] for hit in data.get("result_set", [])]
    else:
        print(f"Search failed: {response.status_code}")
        return []


def download_structure(pdb_id, output_dir="structures"):
    """Download PDB structure file."""
    Path(output_dir).mkdir(exist_ok=True)

    # Try CIF format first (more reliable)
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    response = requests.get(url, verify=False)

    if response.status_code == 200:
        filepath = Path(output_dir) / f"{pdb_id}.cif"
        with open(filepath, 'w') as f:
            f.write(response.text)
        return str(filepath)

    # Fall back to PDB format
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    response = requests.get(url, verify=False)

    if response.status_code == 200:
        filepath = Path(output_dir) / f"{pdb_id}.pdb"
        with open(filepath, 'w') as f:
            f.write(response.text)
        return str(filepath)

    return None


def extract_rna_data(filepath):
    """Extract RNA sequence and C1' coordinates from structure file."""
    if filepath.endswith('.cif'):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)

    try:
        structure = parser.get_structure("rna", filepath)
    except Exception as e:
        print(f"Failed to parse {filepath}: {e}")
        return None

    # Nucleotide mapping
    nuc_map = {
        'A': 'A', 'G': 'G', 'C': 'C', 'U': 'U', 'T': 'U',
        'DA': 'A', 'DG': 'G', 'DC': 'C', 'DT': 'U',
        'RA': 'A', 'RG': 'G', 'RC': 'C', 'RU': 'U'
    }

    results = []

    for model in structure:
        for chain in model:
            sequence = []
            coords = []

            for residue in chain:
                resname = residue.get_resname().strip()

                # Check if it's a nucleotide
                if resname in nuc_map:
                    # Get C1' atom (sugar carbon)
                    c1_atom = None
                    for atom in residue:
                        if atom.get_name() == "C1'":
                            c1_atom = atom
                            break

                    if c1_atom is not None:
                        sequence.append(nuc_map[resname])
                        coords.append(c1_atom.get_coord())

            if len(sequence) >= 10:  # Minimum length
                results.append({
                    'sequence': ''.join(sequence),
                    'coords': np.array(coords),
                    'chain': chain.id
                })

    return results


def compute_distance_matrix(coords):
    """Compute pairwise C1'-C1' distance matrix."""
    n = len(coords)
    dist_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            dist_matrix[i, j] = np.linalg.norm(coords[i] - coords[j])

    return dist_matrix


def fetch_training_data(n_structures=50, output_dir="data/structures"):
    """Fetch RNA structures and prepare training data."""
    print(f"Searching for RNA structures...")
    pdb_ids = search_rna_structures(max_results=n_structures)
    print(f"Found {len(pdb_ids)} structures")

    training_data = []

    for i, pdb_id in enumerate(pdb_ids):
        print(f"[{i+1}/{len(pdb_ids)}] Processing {pdb_id}...")

        filepath = download_structure(pdb_id, output_dir)
        if filepath is None:
            print(f"  Failed to download {pdb_id}")
            continue

        rna_chains = extract_rna_data(filepath)
        if rna_chains is None or len(rna_chains) == 0:
            continue

        for chain_data in rna_chains:
            seq = chain_data['sequence']
            coords = chain_data['coords']

            if len(seq) > 500:  # Skip very long sequences
                continue

            dist_matrix = compute_distance_matrix(coords)

            training_data.append({
                'pdb_id': pdb_id,
                'chain': chain_data['chain'],
                'sequence': seq,
                'coords': coords.tolist(),
                'distances': dist_matrix.tolist()
            })

            print(f"  Chain {chain_data['chain']}: {len(seq)} nucleotides")

    return training_data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--n_structures', type=int, default=100)
    parser.add_argument('--output', type=str, default='data/rna_training_data.json')
    args = parser.parse_args()

    data = fetch_training_data(n_structures=args.n_structures)

    print(f"\nTotal training samples: {len(data)}")

    # Save to JSON
    with open(args.output, 'w') as f:
        json.dump(data, f)

    print(f"Saved to {args.output}")

    # Print statistics
    lengths = [len(d['sequence']) for d in data]
    print(f"Sequence lengths: min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.1f}")
