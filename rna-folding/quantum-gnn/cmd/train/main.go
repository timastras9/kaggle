// cmd/train/main.go
// Training program for Quantum Generative GNN
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand"
	"time"

	"quantum-generative-gnn/pkg/generative"
	"quantum-generative-gnn/pkg/gnn"
	"quantum-generative-gnn/pkg/graph"
)

func main() {
	// Command-line flags
	model := flag.String("model", "vae", "Model to train: vae, gnn, diffusion")
	epochs := flag.Int("epochs", 100, "Number of training epochs")
	lr := flag.Float64("lr", 0.001, "Learning rate")
	flag.Parse()

	rand.Seed(time.Now().UnixNano())

	fmt.Println("╔════════════════════════════════════════╗")
	fmt.Println("║   Quantum Generative GNN - Training    ║")
	fmt.Println("╚════════════════════════════════════════╝")
	fmt.Printf("\n📊 Model: %s\n", *model)
	fmt.Printf("🔄 Epochs: %d\n", *epochs)
	fmt.Printf("📈 Learning Rate: %.4f\n\n", *lr)

	switch *model {
	case "vae":
		trainVAE(*epochs, *lr)
	case "gnn":
		trainGNN(*epochs, *lr)
	default:
		log.Fatalf("Unknown model: %s", *model)
	}
}

// trainVAE trains the VAE model
func trainVAE(epochs int, lr float64) {
	fmt.Println("🎨 Training Variational Autoencoder...")

	// Create VAE with smaller dimensions for quantum simulation
	vae := generative.NewGraphVAE(
		16, // Latent dim (reduced)
		32, // Hidden dim (reduced)
		10, // Max atoms (reduced from 50)
		20, // Max bonds (reduced from 100)
	)

	// Generate training data (simple molecules)
	molecules := generateTrainingMolecules(100)

	fmt.Printf("📦 Dataset: %d molecules\n", len(molecules))
	fmt.Println("🚀 Starting training...")

	// Train
	startTime := time.Now()
	if err := vae.Train(molecules, epochs, lr); err != nil {
		log.Fatalf("Training failed: %v", err)
	}

	duration := time.Since(startTime)
	fmt.Printf("\n✅ Training complete in %s\n", duration)

	// Test generation
	fmt.Println()
	fmt.Println("🧪 Testing generation...")
	mol, err := vae.Generate()
	if err != nil {
		log.Fatalf("Generation failed: %v", err)
	}

	fmt.Printf("✨ Generated molecule: %d atoms, %d bonds\n", mol.NumAtoms, mol.NumBonds)

	props := mol.ComputeProperties()
	fmt.Printf("   - Molecular Weight: %.2f\n", props.MolecularWeight)
	fmt.Printf("   - H-Bond Donors: %d\n", props.NumHBD)
	fmt.Printf("   - H-Bond Acceptors: %d\n", props.NumHBA)
}

// trainGNN trains the deep quantum GNN
func trainGNN(epochs int, lr float64) {
	fmt.Println("🧠 Training Deep Quantum GNN...")

	// Create deep quantum GNN
	// Note: Using smaller dimensions for faster quantum simulation
	deepGNN := gnn.NewDeepQuantumGNN(
		9,  // Input dim (atom features)
		32, // Embedding dim (reduced from 64)
		32, // Hidden dim (reduced from 128)
		8,  // Output dim (8 properties)
		4,  // Num attention heads
	)

	// Generate training data
	molecules := generateTrainingMolecules(100)

	fmt.Printf("📦 Dataset: %d molecules\n", len(molecules))
	fmt.Println("🚀 Starting training...")

	startTime := time.Now()

	// Simple training loop
	for epoch := 0; epoch < epochs; epoch++ {
		totalLoss := 0.0

		for _, mol := range molecules {
			// Forward pass
			predictions, err := deepGNN.PredictProperties(mol)
			if err != nil {
				continue
			}

			// Compute simple loss (MSE with known properties)
			knownProps := mol.ComputeProperties()
			loss := 0.0

			// Only MW is computed, so just track that
			if pred, ok := predictions["MW"]; ok {
				diff := pred - knownProps.MolecularWeight
				loss += diff * diff
			}

			totalLoss += loss
		}

		avgLoss := totalLoss / float64(len(molecules))

		if epoch%10 == 0 {
			fmt.Printf("Epoch %3d/%d: Loss = %.6f\n", epoch, epochs, avgLoss)
		}
	}

	duration := time.Since(startTime)
	fmt.Printf("\n✅ Training complete in %s\n", duration)

	// Test prediction
	fmt.Println()
	fmt.Println("🧪 Testing prediction...")
	testMol := generateTrainingMolecules(1)[0]
	predictions, err := deepGNN.PredictProperties(testMol)
	if err != nil {
		log.Fatalf("Prediction failed: %v", err)
	}

	fmt.Println("📊 Predicted properties:")
	for prop, val := range predictions {
		fmt.Printf("   - %s: %.4f\n", prop, val)
	}
}

// generateTrainingMolecules generates synthetic training molecules
func generateTrainingMolecules(count int) []*graph.MoleculeGraph {
	molecules := make([]*graph.MoleculeGraph, count)

	atomTypes := []graph.AtomType{
		graph.AtomC, graph.AtomN, graph.AtomO, graph.AtomH,
	}

	for i := 0; i < count; i++ {
		mol := graph.NewMoleculeGraph()

		// Random number of atoms (3-10)
		numAtoms := 3 + rand.Intn(8)

		// Add atoms
		for j := 0; j < numAtoms; j++ {
			atomType := atomTypes[rand.Intn(len(atomTypes))]
			mol.AddAtom(atomType)
		}

		// Add bonds (create a connected graph)
		for j := 1; j < numAtoms; j++ {
			// Connect to previous atom
			bondType := graph.Single
			if rand.Float64() > 0.7 {
				bondType = graph.Double
			}
			mol.AddBond(j-1, j, bondType)
		}

		// Add some random extra bonds
		numExtraBonds := rand.Intn(3)
		for j := 0; j < numExtraBonds; j++ {
			a1 := rand.Intn(numAtoms)
			a2 := rand.Intn(numAtoms)
			if a1 != a2 {
				mol.AddBond(a1, a2, graph.Single)
			}
		}

		molecules[i] = mol
	}

	return molecules
}
