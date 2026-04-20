"""
Fetch diverse RNA structures from PDB.
"""

import requests
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
import time

warnings.filterwarnings('ignore')


def fetch_pdb_rna_list(max_structures=500):
    """Fetch list of RNA structures from PDB."""
    print("Searching PDB for RNA structures...")

    search_url = "https://search.rcsb.org/rcsbsearch/v2/query"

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
                        "operator": "less_or_equal",
                        "value": 3.0
                    }
                }
            ]
        },
        "return_type": "entry",
        "request_options": {
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
            "paginate": {"start": 0, "rows": max_structures}
        }
    }

    try:
        response = requests.post(search_url, json=query, timeout=60, verify=False)
        if response.status_code == 200:
            data = response.json()
            pdb_ids = [hit['identifier'] for hit in data.get('result_set', [])]
            print(f"Found {len(pdb_ids)} RNA structures")
            return pdb_ids
    except Exception as e:
        print(f"Error: {e}")
    return []


def get_rna_structure_pdb(pdb_id, min_length=10, max_length=80):
    """Download and parse RNA structure using PDB format."""
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"

    try:
        response = requests.get(url, timeout=30, verify=False)
        if response.status_code != 200:
            return None

        # Parse PDB format
        atoms_by_chain = {}

        for line in response.text.split('\n'):
            if line.startswith('ATOM') or line.startswith('HETATM'):
                atom_name = line[12:16].strip()
                residue = line[17:20].strip()
                chain = line[21]
                res_num = line[22:26].strip()

                # Check for RNA residues
                rna_residues = {'A', 'U', 'G', 'C', 'ADE', 'URA', 'GUA', 'CYT',
                               'RA', 'RU', 'RG', 'RC', 'DA', 'DU', 'DG', 'DC'}

                if residue in rna_residues and atom_name == "C1'":
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])

                        # Normalize residue name
                        if residue in ['ADE', 'RA', 'DA']:
                            residue = 'A'
                        elif residue in ['URA', 'RU', 'DU']:
                            residue = 'U'
                        elif residue in ['GUA', 'RG', 'DG']:
                            residue = 'G'
                        elif residue in ['CYT', 'RC', 'DC']:
                            residue = 'C'

                        if chain not in atoms_by_chain:
                            atoms_by_chain[chain] = []

                        atoms_by_chain[chain].append({
                            'residue': residue,
                            'res_num': int(res_num),
                            'coords': [x, y, z]
                        })
                    except (ValueError, IndexError):
                        continue

        if not atoms_by_chain:
            return None

        # Find best chain within length limits
        best_chain = None
        best_atoms = None

        for chain, atoms in atoms_by_chain.items():
            if min_length <= len(atoms) <= max_length:
                if best_atoms is None or len(atoms) > len(best_atoms):
                    best_chain = chain
                    best_atoms = atoms

        if best_atoms is None:
            return None

        # Sort by residue number
        best_atoms.sort(key=lambda x: x['res_num'])

        # Extract sequence and coordinates
        sequence = ''.join([a['residue'] for a in best_atoms])

        # Validate sequence (only AUGC)
        if not all(c in 'AUGC' for c in sequence):
            return None

        coords = np.array([a['coords'] for a in best_atoms])

        # Compute pairwise distance matrix
        n = len(coords)
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                distances[i, j] = np.linalg.norm(coords[i] - coords[j])

        return {
            'pdb_id': pdb_id,
            'chain': best_chain,
            'sequence': sequence,
            'coords': coords.tolist(),
            'distances': distances.tolist(),
            'length': len(sequence)
        }

    except Exception as e:
        return None


def main():
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    # Get PDB IDs
    pdb_ids = fetch_pdb_rna_list(max_structures=500)

    if not pdb_ids:
        print("No PDB IDs found!")
        return

    print(f"\nDownloading {len(pdb_ids)} structures...")

    # Download structures
    structures = []

    for pdb_id in tqdm(pdb_ids, desc="Downloading"):
        result = get_rna_structure_pdb(pdb_id, min_length=10, max_length=80)
        if result:
            structures.append(result)

        time.sleep(0.05)  # Rate limit

        if len(structures) >= 300:
            break

    print(f"\nSuccessfully downloaded: {len(structures)}")

    if not structures:
        print("No structures downloaded!")
        return

    # Stats
    lengths = [s['length'] for s in structures]
    print(f"Length range: {min(lengths)} - {max(lengths)}")
    print(f"Mean length: {np.mean(lengths):.1f}")

    # Save
    output_file = output_dir / "rna_training_data_expanded.json"
    with open(output_file, 'w') as f:
        json.dump(structures, f)

    print(f"\nSaved to {output_file}")


if __name__ == "__main__":
    main()
