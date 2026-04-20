// pkg/quantum/fast_mode.go
// Fast mode support for quantum layers - uses classical approximation instead of full quantum simulation
package quantum

import (
	"math"
	"math/rand"
	"sync"
)

var (
	// Global fast mode flag
	fastModeEnabled = false
	fastModeMu      sync.RWMutex
)

// EnableFastMode enables fast classical approximation mode
func EnableFastMode() {
	fastModeMu.Lock()
	defer fastModeMu.Unlock()
	fastModeEnabled = true
}

// DisableFastMode disables fast mode (uses full quantum simulation)
func DisableFastMode() {
	fastModeMu.Lock()
	defer fastModeMu.Unlock()
	fastModeEnabled = false
}

// IsFastModeEnabled returns whether fast mode is enabled
func IsFastModeEnabled() bool {
	fastModeMu.RLock()
	defer fastModeMu.RUnlock()
	return fastModeEnabled
}

// FastVQCLayer is a fast classical approximation of quantum VQC layer
type FastVQCLayer struct {
	InputDim  int
	OutputDim int
	Depth     int
	Circuits  []*FastQuantumCircuit // One circuit per output dimension
	mu        sync.RWMutex
}

// NewFastVQCLayer creates a fast VQC layer using classical approximation
func NewFastVQCLayer(inputDim, outputDim, depth int) (*FastVQCLayer, error) {
	numQubits := fastMax(8, fastMinQubitsForDim(inputDim)) // Use minimum 8 qubits

	circuits := make([]*FastQuantumCircuit, outputDim)
	for i := 0; i < outputDim; i++ {
		circuits[i] = NewFastQuantumCircuit(numQubits, depth)
	}

	return &FastVQCLayer{
		InputDim:  inputDim,
		OutputDim: outputDim,
		Depth:     depth,
		Circuits:  circuits,
	}, nil
}

// Forward performs fast forward pass
func (fvqc *FastVQCLayer) Forward(input []float64) ([]float64, error) {
	// Normalize input to [0, 1] range for quantum encoding
	normalizedInput := make([]float64, len(input))
	for i := range input {
		normalizedInput[i] = sigmoid(input[i])
	}

	output := make([]float64, fvqc.OutputDim)

	// Parallel execution for each output dimension
	var wg sync.WaitGroup
	for i := 0; i < fvqc.OutputDim; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			result, _ := fvqc.Circuits[idx].Forward(normalizedInput)
			if len(result) > 0 {
				// Aggregate circuit output to single value
				sum := 0.0
				for _, v := range result {
					sum += v
				}
				output[idx] = sum / float64(len(result))
			}
		}(i)
	}
	wg.Wait()

	return output, nil
}

// FastPooledVQCLayer is a fast version of PooledVQCLayer
type FastPooledVQCLayer struct {
	InputDim  int
	OutputDim int
	Depth     int
	Weights   [][]float64 // Classical weights [outputDim][inputDim]
	Biases    []float64
	mu        sync.RWMutex
}

// NewFastPooledVQCLayer creates a fast pooled VQC layer
func NewFastPooledVQCLayer(inputDim, outputDim, depth int) (*FastPooledVQCLayer, error) {
	// Initialize weights with quantum-inspired initialization
	weights := make([][]float64, outputDim)
	biases := make([]float64, outputDim)

	scale := math.Sqrt(2.0 / float64(inputDim+outputDim))

	for i := 0; i < outputDim; i++ {
		weights[i] = make([]float64, inputDim)
		for j := 0; j < inputDim; j++ {
			// Quantum-inspired: use phase factors for initialization
			phase := 2.0 * math.Pi * float64(i*j) / float64(inputDim*outputDim)
			weights[i][j] = math.Cos(phase) * scale * (rand.Float64()*2 - 1)
		}
		biases[i] = 0.01 * (rand.Float64()*2 - 1)
	}

	return &FastPooledVQCLayer{
		InputDim:  inputDim,
		OutputDim: outputDim,
		Depth:     depth,
		Weights:   weights,
		Biases:    biases,
	}, nil
}

// Forward performs fast forward pass mimicking quantum behavior
func (fpvqc *FastPooledVQCLayer) Forward(input []float64) ([]float64, error) {
	output := make([]float64, fpvqc.OutputDim)

	// Apply quantum-inspired transformation multiple times (mimics circuit depth)
	currentInput := make([]float64, len(input))
	copy(currentInput, input)

	for d := 0; d < fpvqc.Depth; d++ {
		// Hadamard-like transformation (superposition)
		if d == 0 {
			for i := range currentInput {
				currentInput[i] = (currentInput[i] + 1.0) / math.Sqrt2
			}
		}

		// Rotation-like transformation
		for i := range currentInput {
			phase := float64(d) * math.Pi / float64(fpvqc.Depth)
			currentInput[i] = currentInput[i]*math.Cos(phase) + math.Sin(phase)*0.1
		}
	}

	// Linear transformation with quantum-inspired weights
	for i := 0; i < fpvqc.OutputDim; i++ {
		sum := fpvqc.Biases[i]
		for j := 0; j < fpvqc.InputDim && j < len(currentInput); j++ {
			sum += currentInput[j] * fpvqc.Weights[i][j]
		}
		// Apply nonlinearity (mimics measurement probability)
		output[i] = math.Tanh(sum)
	}

	return output, nil
}

// FastParallelQuantumAttention is a fast attention layer
type FastParallelQuantumAttention struct {
	NumHeads  int
	HeadDim   int
	QueryW    [][]float64
	KeyW      [][]float64
	ValueW    [][]float64
	OutputW   [][]float64
}

// NewFastParallelQuantumAttention creates fast attention layer
func NewFastParallelQuantumAttention(numHeads, dim, depth int) (*FastParallelQuantumAttention, error) {
	headDim := dim / numHeads
	if headDim < 1 {
		headDim = 1
	}

	scale := math.Sqrt(2.0 / float64(dim))

	// Initialize projection weights
	queryW := make([][]float64, dim)
	keyW := make([][]float64, dim)
	valueW := make([][]float64, dim)
	outputW := make([][]float64, dim)

	for i := 0; i < dim; i++ {
		queryW[i] = make([]float64, dim)
		keyW[i] = make([]float64, dim)
		valueW[i] = make([]float64, dim)
		outputW[i] = make([]float64, dim)

		for j := 0; j < dim; j++ {
			queryW[i][j] = (rand.Float64()*2 - 1) * scale
			keyW[i][j] = (rand.Float64()*2 - 1) * scale
			valueW[i][j] = (rand.Float64()*2 - 1) * scale
			outputW[i][j] = (rand.Float64()*2 - 1) * scale
		}
	}

	return &FastParallelQuantumAttention{
		NumHeads: numHeads,
		HeadDim:  headDim,
		QueryW:   queryW,
		KeyW:     keyW,
		ValueW:   valueW,
		OutputW:  outputW,
	}, nil
}

// Forward performs fast attention computation
func (fqa *FastParallelQuantumAttention) Forward(q, k, v [][]float64) ([][]float64, error) {
	numTokens := len(q)
	dim := len(q[0])

	output := make([][]float64, numTokens)
	for i := range output {
		output[i] = make([]float64, dim)
	}

	// Simplified attention: use scaled dot-product
	scaleFactor := 1.0 / math.Sqrt(float64(dim))

	for i := 0; i < numTokens; i++ {
		// Compute attention weights
		weights := make([]float64, numTokens)
		weightSum := 0.0

		for j := 0; j < numTokens; j++ {
			// Dot product Q_i . K_j
			dot := 0.0
			for d := 0; d < dim; d++ {
				dot += q[i][d] * k[j][d]
			}
			// Scaled softmax
			weights[j] = math.Exp(dot * scaleFactor)
			weightSum += weights[j]
		}

		// Normalize
		for j := range weights {
			weights[j] /= weightSum
		}

		// Weighted sum of values
		for d := 0; d < dim; d++ {
			for j := 0; j < numTokens; j++ {
				output[i][d] += weights[j] * v[j][d]
			}
		}
	}

	return output, nil
}

// Helper functions for fast mode

func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func fastMax(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func fastMinQubitsForDim(dim int) int {
	// ceil(log2(dim))
	if dim <= 1 {
		return 1
	}
	n := 0
	v := dim - 1
	for v > 0 {
		v >>= 1
		n++
	}
	return n
}
