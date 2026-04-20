// pkg/generative/vae.go
// Variational Autoencoder for Graph Generation
package generative

import (
	"fmt"
	"math"
	"math/rand"

	"quantum-generative-gnn/pkg/gnn"
	"quantum-generative-gnn/pkg/graph"
	"quantum-generative-gnn/pkg/quantum"
)

// GraphVAE implements a variational autoencoder for molecular graphs
type GraphVAE struct {
	Encoder         *gnn.DeepQuantumGNN // Encoder: Graph → Latent (μ, σ)
	Decoder         *GraphDecoder       // Decoder: Latent → Graph
	LatentDim       int
	MaxAtoms        int
	MaxBonds        int
	KLWeight        float64 // Weight for KL divergence loss
	ReconWeight     float64 // Weight for reconstruction loss
}

// GraphDecoder decodes latent vectors to molecular graphs
type GraphDecoder struct {
	LatentDim    int
	HiddenDim    int
	MaxAtoms     int
	MaxBonds     int

	// Decoder layers
	LatentToHidden  *quantum.VQCLayer   // Latent → Hidden
	AtomTypeDecoder *quantum.VQCLayer   // Hidden → Atom types
	BondDecoder     *quantum.VQCLayer   // Hidden → Bond adjacency
	PropertyDecoder *quantum.VQCLayer   // Hidden → Properties
}

// LatentCode represents a point in latent space
type LatentCode struct {
	Mean     []float64 // μ (mean)
	LogVar   []float64 // log(σ²) (log variance)
	Sample   []float64 // Sampled z ~ N(μ, σ²)
}

// NewGraphVAE creates a new graph VAE
func NewGraphVAE(latentDim, hiddenDim, maxAtoms, maxBonds int) *GraphVAE {
	// Encoder: Deep Quantum GNN
	// Output dim = 2 * latentDim (for μ and log(σ²))
	encoder := gnn.NewDeepQuantumGNN(
		9,           // Input: atom features (9-dim)
		64,          // Embedding dim
		hiddenDim,   // Hidden dim
		latentDim*2, // Output: μ and log(σ²)
		4,           // Num attention heads
	)

	// Decoder
	decoder := &GraphDecoder{
		LatentDim:    latentDim,
		HiddenDim:    hiddenDim,
		MaxAtoms:     maxAtoms,
		MaxBonds:     maxBonds,
		LatentToHidden:  quantum.NewVQCLayer(latentDim, hiddenDim, 3),
		AtomTypeDecoder: quantum.NewVQCLayer(hiddenDim, maxAtoms*10, 3), // 10 atom types
		BondDecoder:     quantum.NewVQCLayer(hiddenDim, maxAtoms*maxAtoms*4, 3), // 4 bond types
		PropertyDecoder: quantum.NewVQCLayer(hiddenDim, 8, 3), // 8 properties
	}

	return &GraphVAE{
		Encoder:     encoder,
		Decoder:     decoder,
		LatentDim:   latentDim,
		MaxAtoms:    maxAtoms,
		MaxBonds:    maxBonds,
		KLWeight:    0.1,  // Balance KL divergence
		ReconWeight: 1.0,  // Balance reconstruction
	}
}

// Encode encodes a molecular graph to latent space
func (vae *GraphVAE) Encode(mol *graph.MoleculeGraph) (*LatentCode, error) {
	// Pass through encoder
	output, err := vae.Encoder.Forward(mol)
	if err != nil {
		return nil, fmt.Errorf("encoder failed: %w", err)
	}

	// Split output into μ and log(σ²)
	mean := output[:vae.LatentDim]
	logVar := output[vae.LatentDim:]

	// Reparameterization trick: z = μ + σ * ε, where ε ~ N(0, 1)
	sample := make([]float64, vae.LatentDim)
	for i := 0; i < vae.LatentDim; i++ {
		epsilon := rand.NormFloat64() // ε ~ N(0, 1)
		sigma := math.Exp(0.5 * logVar[i])
		sample[i] = mean[i] + sigma*epsilon
	}

	return &LatentCode{
		Mean:   mean,
		LogVar: logVar,
		Sample: sample,
	}, nil
}

// Decode decodes a latent vector to a molecular graph
func (vae *GraphVAE) Decode(latentCode []float64) (*graph.MoleculeGraph, error) {
	return vae.Decoder.Decode(latentCode)
}

// Forward performs full VAE forward pass (encode → decode)
func (vae *GraphVAE) Forward(mol *graph.MoleculeGraph) (*graph.MoleculeGraph, *LatentCode, error) {
	// Encode
	latentCode, err := vae.Encode(mol)
	if err != nil {
		return nil, nil, err
	}

	// Decode
	reconstructed, err := vae.Decode(latentCode.Sample)
	if err != nil {
		return nil, nil, err
	}

	return reconstructed, latentCode, nil
}

// ComputeLoss computes VAE loss = Reconstruction Loss + KL Divergence
func (vae *GraphVAE) ComputeLoss(original, reconstructed *graph.MoleculeGraph, latentCode *LatentCode) float64 {
	// Reconstruction loss (simplified: atom and bond count difference)
	reconLoss := vae.reconstructionLoss(original, reconstructed)

	// KL divergence: KL(N(μ, σ²) || N(0, 1))
	// KL = -0.5 * Σ(1 + log(σ²) - μ² - σ²)
	klLoss := 0.0
	for i := 0; i < vae.LatentDim; i++ {
		mu := latentCode.Mean[i]
		logVar := latentCode.LogVar[i]
		klLoss += -0.5 * (1.0 + logVar - mu*mu - math.Exp(logVar))
	}

	// Total loss
	totalLoss := vae.ReconWeight*reconLoss + vae.KLWeight*klLoss

	return totalLoss
}

// reconstructionLoss computes how different original and reconstructed graphs are
func (vae *GraphVAE) reconstructionLoss(original, reconstructed *graph.MoleculeGraph) float64 {
	loss := 0.0

	// Atom count difference
	atomDiff := float64(original.NumAtoms - reconstructed.NumAtoms)
	loss += atomDiff * atomDiff

	// Bond count difference
	bondDiff := float64(original.NumBonds - reconstructed.NumBonds)
	loss += bondDiff * bondDiff

	// Atom type differences (for matching atoms)
	minAtoms := original.NumAtoms
	if reconstructed.NumAtoms < minAtoms {
		minAtoms = reconstructed.NumAtoms
	}

	for i := 0; i < minAtoms; i++ {
		if original.Atoms[i].Element != reconstructed.Atoms[i].Element {
			loss += 1.0
		}
	}

	return loss / float64(vae.MaxAtoms+vae.MaxBonds) // Normalize
}

// Generate generates a new molecule from random latent code
func (vae *GraphVAE) Generate() (*graph.MoleculeGraph, error) {
	// Sample from prior: z ~ N(0, 1)
	latentCode := make([]float64, vae.LatentDim)
	for i := 0; i < vae.LatentDim; i++ {
		latentCode[i] = rand.NormFloat64()
	}

	return vae.Decode(latentCode)
}

// GenerateWithProperties generates a molecule with target properties
func (vae *GraphVAE) GenerateWithProperties(targetProps map[string]float64) (*graph.MoleculeGraph, error) {
	// Use conditional generation (simplified: sample and filter)
	maxAttempts := 100
	bestMol := (*graph.MoleculeGraph)(nil)
	bestScore := math.Inf(1)

	for attempt := 0; attempt < maxAttempts; attempt++ {
		mol, err := vae.Generate()
		if err != nil {
			continue
		}

		// Score based on property differences
		props := mol.ComputeProperties()
		score := 0.0

		if target, ok := targetProps["MW"]; ok {
			diff := props.MolecularWeight - target
			score += diff * diff
		}

		if score < bestScore {
			bestScore = score
			bestMol = mol
		}
	}

	if bestMol == nil {
		return nil, fmt.Errorf("failed to generate valid molecule")
	}

	return bestMol, nil
}

// Interpolate interpolates between two molecules in latent space
func (vae *GraphVAE) Interpolate(mol1, mol2 *graph.MoleculeGraph, steps int) ([]*graph.MoleculeGraph, error) {
	// Encode both molecules
	latent1, err := vae.Encode(mol1)
	if err != nil {
		return nil, err
	}

	latent2, err := vae.Encode(mol2)
	if err != nil {
		return nil, err
	}

	// Interpolate in latent space
	interpolated := make([]*graph.MoleculeGraph, steps)
	for i := 0; i < steps; i++ {
		alpha := float64(i) / float64(steps-1)

		// Linear interpolation: z = (1-α)*z1 + α*z2
		latentInterp := make([]float64, vae.LatentDim)
		for j := 0; j < vae.LatentDim; j++ {
			latentInterp[j] = (1-alpha)*latent1.Sample[j] + alpha*latent2.Sample[j]
		}

		// Decode
		mol, err := vae.Decode(latentInterp)
		if err != nil {
			return nil, err
		}
		interpolated[i] = mol
	}

	return interpolated, nil
}

// Decode decodes latent vector to molecular graph
func (gd *GraphDecoder) Decode(latentCode []float64) (*graph.MoleculeGraph, error) {
	// Project latent to hidden
	hidden, err := gd.LatentToHidden.Forward(latentCode)
	if err != nil {
		return nil, err
	}

	// Decode atom types
	atomLogits, err := gd.AtomTypeDecoder.Forward(hidden)
	if err != nil {
		return nil, err
	}

	// Decode bonds
	bondLogits, err := gd.BondDecoder.Forward(hidden)
	if err != nil {
		return nil, err
	}

	// Build molecule graph
	mol := graph.NewMoleculeGraph()

	// Add atoms (simplified: use top-k atoms)
	atomTypes := []graph.AtomType{
		graph.AtomC, graph.AtomN, graph.AtomO, graph.AtomF,
		graph.AtomP, graph.AtomS, graph.AtomCl, graph.AtomBr,
		graph.AtomI, graph.AtomH,
	}

	numAtoms := 0
	for i := 0; i < gd.MaxAtoms && i*10 < len(atomLogits); i++ {
		// Get atom type with highest probability
		maxIdx := 0
		maxVal := atomLogits[i*10]
		for j := 1; j < 10 && i*10+j < len(atomLogits); j++ {
			if atomLogits[i*10+j] > maxVal {
				maxVal = atomLogits[i*10+j]
				maxIdx = j
			}
		}

		// Only add if probability is high enough
		if maxVal > 0.5 && maxIdx < len(atomTypes) {
			mol.AddAtom(atomTypes[maxIdx])
			numAtoms++
		}
	}

	// Add bonds (simplified: threshold on bond probabilities)
	bondTypes := []graph.BondType{
		graph.Single, graph.Double, graph.Triple, graph.Aromatic,
	}

	for i := 0; i < numAtoms; i++ {
		for j := i + 1; j < numAtoms; j++ {
			// Get bond type with highest probability
			idx := (i*gd.MaxAtoms+j)*4
			if idx+3 >= len(bondLogits) {
				continue
			}

			maxBondIdx := -1
			maxBondVal := 0.3 // Threshold

			for b := 0; b < 4; b++ {
				if bondLogits[idx+b] > maxBondVal {
					maxBondVal = bondLogits[idx+b]
					maxBondIdx = b
				}
			}

			// Add bond if probability is high enough
			if maxBondIdx >= 0 {
				mol.AddBond(i, j, bondTypes[maxBondIdx])
			}
		}
	}

	// Validate molecule has at least some structure
	if mol.NumAtoms == 0 {
		return nil, fmt.Errorf("decoder produced empty molecule")
	}

	return mol, nil
}

// Train trains the VAE on a dataset of molecules
func (vae *GraphVAE) Train(molecules []*graph.MoleculeGraph, epochs int, learningRate float64) error {
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0

		for _, mol := range molecules {
			// Forward pass
			reconstructed, latentCode, err := vae.Forward(mol)
			if err != nil {
				continue // Skip problematic molecules
			}

			// Compute loss
			loss := vae.ComputeLoss(mol, reconstructed, latentCode)
			totalLoss += loss

			// Backward pass (simplified: just track loss for now)
			// In full implementation, compute gradients and update weights
		}

		avgLoss := totalLoss / float64(len(molecules))
		if epoch%10 == 0 {
			fmt.Printf("Epoch %d: Loss = %.4f\n", epoch, avgLoss)
		}
	}

	return nil
}
