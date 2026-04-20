// pkg/quantum/vqc_layer.go
// Variational Quantum Circuit Layer for Graph Neural Networks
package quantum

import (
	"fmt"
	"math"
)

// VQCLayer represents a variational quantum circuit layer for GNN nodes
// Maps classical node features to quantum states and back
type VQCLayer struct {
	InputDim  int               // Classical input dimension
	OutputDim int               // Classical output dimension
	NumQubits int               // Number of qubits (log2(features))
	Depth     int               // Circuit depth
	Circuits  []*QuantumCircuit // One circuit per output dimension
}

// NewVQCLayer creates a new variational quantum circuit layer
func NewVQCLayer(inputDim, outputDim, circuitDepth int) *VQCLayer {
	// Determine number of qubits needed
	// Each qubit doubles the state space: 2^n >= inputDim
	numQubits := int(math.Ceil(math.Log2(float64(inputDim))))
	if numQubits < 2 {
		numQubits = 2 // Minimum 2 qubits
	}

	// Create multiple circuits for multi-dimensional output
	circuits := make([]*QuantumCircuit, outputDim)
	for i := 0; i < outputDim; i++ {
		circuits[i] = NewQuantumCircuit(numQubits, circuitDepth)
	}

	return &VQCLayer{
		InputDim:  inputDim,
		OutputDim: outputDim,
		NumQubits: numQubits,
		Depth:     circuitDepth,
		Circuits:  circuits,
	}
}

// Forward applies quantum transformation to input features
func (vqc *VQCLayer) Forward(input []float64) ([]float64, error) {
	if len(input) != vqc.InputDim {
		return nil, fmt.Errorf("input dim mismatch: got %d, expected %d", len(input), vqc.InputDim)
	}

	// Normalize input to [0, 1] for quantum encoding
	normalizedInput := normalizeFeatures(input)

	// Pad to match number of qubits (2^n)
	quantumInput := make([]float64, vqc.NumQubits)
	for i := 0; i < vqc.NumQubits && i < len(normalizedInput); i++ {
		quantumInput[i] = normalizedInput[i]
	}

	// Run each quantum circuit to get multi-dimensional output
	output := make([]float64, vqc.OutputDim)
	for i := 0; i < vqc.OutputDim; i++ {
		measurements, err := vqc.Circuits[i].Forward(quantumInput)
		if err != nil {
			return nil, fmt.Errorf("circuit %d failed: %w", i, err)
		}

		// Aggregate measurements to single output value
		output[i] = aggregateMeasurements(measurements)
	}

	return output, nil
}

// BatchForward processes multiple inputs in parallel
func (vqc *VQCLayer) BatchForward(inputs [][]float64) ([][]float64, error) {
	batchSize := len(inputs)
	outputs := make([][]float64, batchSize)

	for i := 0; i < batchSize; i++ {
		output, err := vqc.Forward(inputs[i])
		if err != nil {
			return nil, fmt.Errorf("batch item %d failed: %w", i, err)
		}
		outputs[i] = output
	}

	return outputs, nil
}

// Backward computes gradients for quantum parameters
func (vqc *VQCLayer) Backward(input []float64, outputGrad []float64, learningRate float64) error {
	if len(outputGrad) != vqc.OutputDim {
		return fmt.Errorf("output gradient dim mismatch: got %d, expected %d", len(outputGrad), vqc.OutputDim)
	}

	// Normalize input
	normalizedInput := normalizeFeatures(input)
	quantumInput := make([]float64, vqc.NumQubits)
	for i := 0; i < vqc.NumQubits && i < len(normalizedInput); i++ {
		quantumInput[i] = normalizedInput[i]
	}

	// Compute gradients for each circuit
	for i := 0; i < vqc.OutputDim; i++ {
		// Target is current output + gradient direction
		currentOutput, _ := vqc.Circuits[i].Forward(quantumInput)
		target := make([]float64, len(currentOutput))
		for j := 0; j < len(currentOutput); j++ {
			target[j] = currentOutput[j] + outputGrad[i]
		}

		// Compute parameter gradients using parameter shift rule
		grads, err := vqc.Circuits[i].ComputeGradients(quantumInput, target)
		if err != nil {
			return fmt.Errorf("gradient computation failed for circuit %d: %w", i, err)
		}

		// Update parameters
		vqc.Circuits[i].UpdateParameters(grads, learningRate)
	}

	return nil
}

// normalizeFeatures maps input to [0, 1] using tanh
func normalizeFeatures(input []float64) []float64 {
	normalized := make([]float64, len(input))
	for i, val := range input {
		// tanh maps (-∞, ∞) → (-1, 1), then shift to [0, 1]
		normalized[i] = (math.Tanh(val) + 1.0) / 2.0
	}
	return normalized
}

// aggregateMeasurements combines qubit measurements into single value
func aggregateMeasurements(measurements []float64) float64 {
	// Weighted sum with exponential decay
	result := 0.0
	totalWeight := 0.0

	for i, m := range measurements {
		weight := math.Exp(-float64(i) / 3.0) // Decay factor
		result += m * weight
		totalWeight += weight
	}

	if totalWeight > 0 {
		result /= totalWeight
	}

	// Map from [0, 1] to [-1, 1] for neural network compatibility
	return 2.0*result - 1.0
}

// QuantumAttention applies quantum-inspired attention mechanism
// Uses quantum interference for adaptive neighbor weighting
type QuantumAttention struct {
	NumHeads     int
	EmbeddingDim int
	VQCLayers    [][]*VQCLayer // [num_heads][Q, K, V]
}

// NewQuantumAttention creates multi-head quantum attention
func NewQuantumAttention(numHeads, embeddingDim, circuitDepth int) *QuantumAttention {
	headDim := embeddingDim / numHeads
	vqcLayers := make([][]*VQCLayer, numHeads)

	for h := 0; h < numHeads; h++ {
		// Q, K, V projections using VQC
		vqcLayers[h] = []*VQCLayer{
			NewVQCLayer(embeddingDim, headDim, circuitDepth), // Query
			NewVQCLayer(embeddingDim, headDim, circuitDepth), // Key
			NewVQCLayer(embeddingDim, headDim, circuitDepth), // Value
		}
	}

	return &QuantumAttention{
		NumHeads:     numHeads,
		EmbeddingDim: embeddingDim,
		VQCLayers:    vqcLayers,
	}
}

// Forward computes quantum multi-head attention
func (qa *QuantumAttention) Forward(query, key, value [][]float64) ([][]float64, error) {
	numNodes := len(query)
	headOutputs := make([][][]float64, qa.NumHeads)

	// Process each attention head
	for h := 0; h < qa.NumHeads; h++ {
		Q, err := qa.VQCLayers[h][0].BatchForward(query)
		if err != nil {
			return nil, fmt.Errorf("query projection failed: %w", err)
		}

		K, err := qa.VQCLayers[h][1].BatchForward(key)
		if err != nil {
			return nil, fmt.Errorf("key projection failed: %w", err)
		}

		V, err := qa.VQCLayers[h][2].BatchForward(value)
		if err != nil {
			return nil, fmt.Errorf("value projection failed: %w", err)
		}

		// Compute attention scores with quantum interference
		headOutput := make([][]float64, numNodes)
		for i := 0; i < numNodes; i++ {
			headOutput[i] = make([]float64, len(V[0]))

			// Attention weights via quantum dot product
			weights := make([]float64, numNodes)
			sumWeights := 0.0

			for j := 0; j < numNodes; j++ {
				// Quantum interference pattern
				score := dotProduct(Q[i], K[j])
				weights[j] = math.Exp(score) // Softmax numerator
				sumWeights += weights[j]
			}

			// Normalize weights
			for j := 0; j < numNodes; j++ {
				weights[j] /= sumWeights
			}

			// Weighted sum of values
			for j := 0; j < numNodes; j++ {
				for k := 0; k < len(V[0]); k++ {
					headOutput[i][k] += weights[j] * V[j][k]
				}
			}
		}

		headOutputs[h] = headOutput
	}

	// Concatenate all heads
	output := make([][]float64, numNodes)
	for i := 0; i < numNodes; i++ {
		output[i] = make([]float64, 0, qa.EmbeddingDim)
		for h := 0; h < qa.NumHeads; h++ {
			output[i] = append(output[i], headOutputs[h][i]...)
		}
	}

	return output, nil
}

// dotProduct computes dot product of two vectors
func dotProduct(a, b []float64) float64 {
	sum := 0.0
	for i := 0; i < len(a) && i < len(b); i++ {
		sum += a[i] * b[i]
	}
	return sum
}
