// pkg/quantum/circuit_pool.go
// Circuit pool for efficient quantum circuit reuse
package quantum

import (
	"fmt"
	"math/rand"
	"sync"
)

// CircuitPool manages a pool of reusable quantum circuits
type CircuitPool struct {
	numQubits  int
	poolSize   int
	circuits   []*ParallelCPU
	available  chan *ParallelCPU
	mu         sync.Mutex
}

// NewCircuitPool creates a new circuit pool
func NewCircuitPool(numQubits, poolSize int) (*CircuitPool, error) {
	if poolSize < 1 {
		poolSize = 8 // Default pool size
	}

	pool := &CircuitPool{
		numQubits: numQubits,
		poolSize:  poolSize,
		circuits:  make([]*ParallelCPU, poolSize),
		available: make(chan *ParallelCPU, poolSize),
	}

	// Pre-initialize all circuits in parallel (async)
	fmt.Printf("🔧 Initializing circuit pool (%d circuits, %d qubits) in parallel...\n", poolSize, numQubits)

	var wg sync.WaitGroup
	errors := make(chan error, poolSize)

	for i := 0; i < poolSize; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			circuit, err := NewParallelCPU(numQubits)
			if err != nil {
				errors <- fmt.Errorf("failed to create circuit %d: %w", idx, err)
				return
			}
			pool.circuits[idx] = circuit
		}(i)
	}

	wg.Wait()
	close(errors)

	// Check for errors
	if err := <-errors; err != nil {
		return nil, err
	}

	// Add all circuits to available channel
	for i := 0; i < poolSize; i++ {
		pool.available <- pool.circuits[i]
	}

	fmt.Printf("✅ Circuit pool ready (%d circuits initialized in parallel)\n", poolSize)

	return pool, nil
}

// Acquire gets a circuit from the pool (blocks if none available)
func (cp *CircuitPool) Acquire() *ParallelCPU {
	return <-cp.available
}

// Release returns a circuit to the pool
func (cp *CircuitPool) Release(circuit *ParallelCPU) {
	// Reset circuit state for reuse
	circuit.ResetState()
	cp.available <- circuit
}

// Execute runs a function with a pooled circuit
func (cp *CircuitPool) Execute(fn func(*ParallelCPU) ([]float64, error)) ([]float64, error) {
	circuit := cp.Acquire()
	defer cp.Release(circuit)
	return fn(circuit)
}

// Size returns the pool size
func (cp *CircuitPool) Size() int {
	return cp.poolSize
}

// PooledVQCLayer is a VQC layer that uses circuit pooling
type PooledVQCLayer struct {
	InputDim  int
	OutputDim int
	NumQubits int
	Depth     int
	Pool      *CircuitPool
	Params    [][][]float64 // [circuit][layer][param]
	mu        sync.RWMutex
}

// NewPooledVQCLayer creates a VQC layer with circuit pooling
func NewPooledVQCLayer(inputDim, outputDim, depth int) (*PooledVQCLayer, error) {
	numQubits := max(8, minQubitsForDim(inputDim)) // Use minimum 8 qubits for more expressive power

	// Use small pool instead of creating outputDim circuits
	poolSize := min(8, outputDim) // Max 8 circuits in pool

	pool, err := NewCircuitPool(numQubits, poolSize)
	if err != nil {
		return nil, err
	}

	// Initialize parameters for all output dimensions
	params := make([][][]float64, outputDim)
	for i := 0; i < outputDim; i++ {
		params[i] = make([][]float64, depth)
		for j := 0; j < depth; j++ {
			numParams := numQubits * 3 // H + RY + RZ per qubit
			params[i][j] = make([]float64, numParams)

			// Random initialization
			for k := 0; k < numParams; k++ {
				params[i][j][k] = (rand.Float64() - 0.5) * 2.0
			}
		}
	}

	return &PooledVQCLayer{
		InputDim:  inputDim,
		OutputDim: outputDim,
		NumQubits: numQubits,
		Depth:     depth,
		Pool:      pool,
		Params:    params,
	}, nil
}

// Forward performs forward pass using pooled circuits
func (pvqc *PooledVQCLayer) Forward(input []float64) ([]float64, error) {
	if len(input) != pvqc.InputDim {
		return nil, fmt.Errorf("input dimension mismatch: got %d, expected %d", len(input), pvqc.InputDim)
	}

	output := make([]float64, pvqc.OutputDim)
	var wg sync.WaitGroup
	errors := make(chan error, pvqc.OutputDim)

	// Process outputs in parallel using pooled circuits
	for i := 0; i < pvqc.OutputDim; i++ {
		wg.Add(1)
		go func(circuitIdx int) {
			defer wg.Done()

			// Acquire circuit from pool
			result, err := pvqc.Pool.Execute(func(circuit *ParallelCPU) ([]float64, error) {
				// Flatten parameters for this circuit
				allParams := make([]float64, 0)
				for layer := 0; layer < pvqc.Depth; layer++ {
					allParams = append(allParams, pvqc.Params[circuitIdx][layer]...)
				}

				// Run forward pass
				return circuit.Forward(input, allParams)
			})

			if err != nil {
				errors <- err
				return
			}

			// Aggregate measurements
			output[circuitIdx] = aggregateMeasurements(result)
		}(i)
	}

	wg.Wait()
	close(errors)

	// Check for errors
	if err := <-errors; err != nil {
		return nil, err
	}

	return output, nil
}

// Helper functions

func minQubitsForDim(dim int) int {
	qubits := 1
	for (1 << qubits) < dim {
		qubits++
	}
	return qubits
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// aggregateMeasurements is defined in vqc_layer.go
