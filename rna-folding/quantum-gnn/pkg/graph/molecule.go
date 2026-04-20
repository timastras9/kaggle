// pkg/graph/molecule.go
// Molecular graph data structures
package graph

import (
	"fmt"
)

// AtomType represents chemical elements
type AtomType string

const (
	AtomC  AtomType = "C"  // Carbon
	AtomN  AtomType = "N"  // Nitrogen
	AtomO  AtomType = "O"  // Oxygen
	AtomF  AtomType = "F"  // Fluorine
	AtomP  AtomType = "P"  // Phosphorus
	AtomS  AtomType = "S"  // Sulfur
	AtomCl AtomType = "Cl" // Chlorine
	AtomBr AtomType = "Br" // Bromine
	AtomI  AtomType = "I"  // Iodine
	AtomH  AtomType = "H"  // Hydrogen
)

// BondType represents chemical bond types
type BondType int

const (
	Single BondType = 1
	Double BondType = 2
	Triple BondType = 3
	Aromatic BondType = 4
)

// Atom represents a molecular atom/node
type Atom struct {
	ID              int
	Element         AtomType
	FormalCharge    int
	Hybridization   string  // sp, sp2, sp3
	NumH            int     // Number of hydrogens
	IsAromatic      bool
	IsInRing        bool
	Degree          int     // Number of bonds
	NumRadicalElectrons int
}

// Bond represents a molecular bond/edge
type Bond struct {
	ID         int
	Atom1      int  // Atom index
	Atom2      int  // Atom index
	Type       BondType
	IsAromatic bool
	IsInRing   bool
}

// MoleculeGraph represents a molecular structure as a graph
type MoleculeGraph struct {
	Atoms     []*Atom
	Bonds     []*Bond
	NumAtoms  int
	NumBonds  int
	AdjList   map[int][]int // Adjacency list
	EdgeIndex [][]int       // Edge index for GNN: [[source], [target]]
}

// NewMoleculeGraph creates a new empty molecular graph
func NewMoleculeGraph() *MoleculeGraph {
	return &MoleculeGraph{
		Atoms:     make([]*Atom, 0),
		Bonds:     make([]*Bond, 0),
		AdjList:   make(map[int][]int),
		EdgeIndex: make([][]int, 2),
	}
}

// AddAtom adds an atom to the molecule
func (mg *MoleculeGraph) AddAtom(element AtomType) int {
	atomID := mg.NumAtoms
	atom := &Atom{
		ID:      atomID,
		Element: element,
		Degree:  0,
	}
	mg.Atoms = append(mg.Atoms, atom)
	mg.NumAtoms++
	mg.AdjList[atomID] = make([]int, 0)
	return atomID
}

// AddBond adds a bond between two atoms
func (mg *MoleculeGraph) AddBond(atom1, atom2 int, bondType BondType) error {
	if atom1 >= mg.NumAtoms || atom2 >= mg.NumAtoms {
		return fmt.Errorf("invalid atom indices: %d, %d", atom1, atom2)
	}

	bondID := mg.NumBonds
	bond := &Bond{
		ID:    bondID,
		Atom1: atom1,
		Atom2: atom2,
		Type:  bondType,
	}

	mg.Bonds = append(mg.Bonds, bond)
	mg.NumBonds++

	// Update adjacency list (undirected graph)
	mg.AdjList[atom1] = append(mg.AdjList[atom1], atom2)
	mg.AdjList[atom2] = append(mg.AdjList[atom2], atom1)

	// Update edge index for GNN
	mg.EdgeIndex[0] = append(mg.EdgeIndex[0], atom1)
	mg.EdgeIndex[1] = append(mg.EdgeIndex[1], atom2)
	mg.EdgeIndex[0] = append(mg.EdgeIndex[0], atom2)
	mg.EdgeIndex[1] = append(mg.EdgeIndex[1], atom1)

	// Update atom degrees
	mg.Atoms[atom1].Degree++
	mg.Atoms[atom2].Degree++

	return nil
}

// GetAtomFeatures returns feature vector for an atom
// Returns: [atomic_num, formal_charge, degree, num_H, is_aromatic, is_in_ring, hybridization_sp, hybridization_sp2, hybridization_sp3]
func (mg *MoleculeGraph) GetAtomFeatures(atomID int) []float64 {
	if atomID >= mg.NumAtoms {
		return nil
	}

	atom := mg.Atoms[atomID]
	features := make([]float64, 9)

	// Atomic number (one-hot encoded roughly)
	features[0] = float64(getAtomicNumber(atom.Element)) / 35.0 // Normalize by Br (35)

	// Formal charge
	features[1] = float64(atom.FormalCharge)

	// Degree (number of bonds)
	features[2] = float64(atom.Degree) / 4.0 // Max degree ~4

	// Number of hydrogens
	features[3] = float64(atom.NumH) / 4.0

	// Is aromatic
	if atom.IsAromatic {
		features[4] = 1.0
	}

	// Is in ring
	if atom.IsInRing {
		features[5] = 1.0
	}

	// Hybridization (one-hot)
	switch atom.Hybridization {
	case "sp":
		features[6] = 1.0
	case "sp2":
		features[7] = 1.0
	case "sp3":
		features[8] = 1.0
	}

	return features
}

// GetBondFeatures returns feature vector for a bond
// Returns: [bond_type, is_aromatic, is_in_ring, is_conjugated]
func (mg *MoleculeGraph) GetBondFeatures(bondID int) []float64 {
	if bondID >= mg.NumBonds {
		return nil
	}

	bond := mg.Bonds[bondID]
	features := make([]float64, 4)

	// Bond type (normalized)
	features[0] = float64(bond.Type) / 4.0

	// Is aromatic
	if bond.IsAromatic {
		features[1] = 1.0
	}

	// Is in ring
	if bond.IsInRing {
		features[2] = 1.0
	}

	// Is conjugated (simplified: aromatic or double bonds)
	if bond.IsAromatic || bond.Type == Double {
		features[3] = 1.0
	}

	return features
}

// GetNeighbors returns indices of neighboring atoms
func (mg *MoleculeGraph) GetNeighbors(atomID int) []int {
	return mg.AdjList[atomID]
}

// GetEdgeIndex returns edge index in COO format for GNN
func (mg *MoleculeGraph) GetEdgeIndex() [][]int {
	return mg.EdgeIndex
}

// GetNodeFeatureMatrix returns (NumAtoms x FeatureDim) matrix
func (mg *MoleculeGraph) GetNodeFeatureMatrix() [][]float64 {
	features := make([][]float64, mg.NumAtoms)
	for i := 0; i < mg.NumAtoms; i++ {
		features[i] = mg.GetAtomFeatures(i)
	}
	return features
}

// GetEdgeFeatureMatrix returns (NumEdges*2 x FeatureDim) matrix
func (mg *MoleculeGraph) GetEdgeFeatureMatrix() [][]float64 {
	numEdges := len(mg.EdgeIndex[0])
	features := make([][]float64, numEdges)

	for i := 0; i < mg.NumBonds; i++ {
		bondFeatures := mg.GetBondFeatures(i)
		// Each bond appears twice (undirected)
		features[i*2] = bondFeatures
		features[i*2+1] = bondFeatures
	}

	return features
}

// getAtomicNumber returns atomic number for common elements
func getAtomicNumber(element AtomType) int {
	atomicNumbers := map[AtomType]int{
		AtomH:  1,
		AtomC:  6,
		AtomN:  7,
		AtomO:  8,
		AtomF:  9,
		AtomP:  15,
		AtomS:  16,
		AtomCl: 17,
		AtomBr: 35,
		AtomI:  53,
	}
	return atomicNumbers[element]
}

// Clone creates a deep copy of the molecule graph
func (mg *MoleculeGraph) Clone() *MoleculeGraph {
	clone := NewMoleculeGraph()

	// Copy atoms
	for _, atom := range mg.Atoms {
		atomCopy := *atom
		clone.Atoms = append(clone.Atoms, &atomCopy)
	}
	clone.NumAtoms = mg.NumAtoms

	// Copy bonds
	for _, bond := range mg.Bonds {
		bondCopy := *bond
		clone.Bonds = append(clone.Bonds, &bondCopy)
	}
	clone.NumBonds = mg.NumBonds

	// Copy adjacency list
	for k, v := range mg.AdjList {
		clone.AdjList[k] = make([]int, len(v))
		copy(clone.AdjList[k], v)
	}

	// Copy edge index
	clone.EdgeIndex[0] = make([]int, len(mg.EdgeIndex[0]))
	clone.EdgeIndex[1] = make([]int, len(mg.EdgeIndex[1]))
	copy(clone.EdgeIndex[0], mg.EdgeIndex[0])
	copy(clone.EdgeIndex[1], mg.EdgeIndex[1])

	return clone
}

// Properties represents molecular properties
type Properties struct {
	LogP            float64 // Lipophilicity
	MolecularWeight float64
	QED             float64 // Quantitative Estimate of Drug-likeness
	SAS             float64 // Synthetic Accessibility Score
	TPSA            float64 // Topological Polar Surface Area
	NumHBD          int     // Hydrogen Bond Donors
	NumHBA          int     // Hydrogen Bond Acceptors
	NumRotatableBonds int
}

// ComputeProperties computes basic molecular properties
func (mg *MoleculeGraph) ComputeProperties() *Properties {
	props := &Properties{}

	// Molecular weight
	for _, atom := range mg.Atoms {
		props.MolecularWeight += getAtomicWeight(atom.Element)
	}

	// Count H-bond donors/acceptors
	for _, atom := range mg.Atoms {
		if atom.Element == AtomN || atom.Element == AtomO {
			if atom.NumH > 0 {
				props.NumHBD++
			}
			props.NumHBA++
		}
	}

	// Count rotatable bonds (single bonds, non-terminal, non-ring)
	for _, bond := range mg.Bonds {
		if bond.Type == Single && !bond.IsInRing {
			atom1 := mg.Atoms[bond.Atom1]
			atom2 := mg.Atoms[bond.Atom2]
			if atom1.Degree > 1 && atom2.Degree > 1 {
				props.NumRotatableBonds++
			}
		}
	}

	return props
}

// getAtomicWeight returns atomic weight for common elements
func getAtomicWeight(element AtomType) float64 {
	weights := map[AtomType]float64{
		AtomH:  1.008,
		AtomC:  12.011,
		AtomN:  14.007,
		AtomO:  15.999,
		AtomF:  18.998,
		AtomP:  30.974,
		AtomS:  32.065,
		AtomCl: 35.453,
		AtomBr: 79.904,
		AtomI:  126.904,
	}
	return weights[element]
}
