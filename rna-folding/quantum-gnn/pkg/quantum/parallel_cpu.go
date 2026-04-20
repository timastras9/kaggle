package quantum

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
)

// ParallelCPU represents a multi-threaded CPU-accelerated quantum circuit
type ParallelCPU struct {
	numQubits  int
	stateSize  int
	state      []complex128
	numThreads int
	mu         sync.RWMutex
}

// NewParallelCPU creates a new multi-threaded quantum circuit
func NewParallelCPU(numQubits int) (*ParallelCPU, error) {
	stateSize := 1 << numQubits
	numThreads := runtime.NumCPU()

	fmt.Printf("✅ Parallel CPU quantum circuit initialized (%d qubits, %d threads)\n", numQubits, numThreads)

	pc := &ParallelCPU{
		numQubits:  numQubits,
		stateSize:  stateSize,
		state:      make([]complex128, stateSize),
		numThreads: numThreads,
	}

	// Initialize to |0...0⟩
	pc.state[0] = 1.0

	return pc, nil
}

// parallelMap applies a function to each element in parallel
func (pc *ParallelCPU) parallelMap(fn func(int)) {
	var wg sync.WaitGroup
	chunkSize := (pc.stateSize + pc.numThreads - 1) / pc.numThreads

	for thread := 0; thread < pc.numThreads; thread++ {
		wg.Add(1)
		start := thread * chunkSize
		end := start + chunkSize
		if end > pc.stateSize {
			end = pc.stateSize
		}

		go func(start, end int) {
			defer wg.Done()
			for i := start; i < end; i++ {
				fn(i)
			}
		}(start, end)
	}

	wg.Wait()
}

// ApplyHadamard applies Hadamard gate using parallel execution
func (pc *ParallelCPU) ApplyHadamard(qubitIdx int) error {
	if qubitIdx < 0 || qubitIdx >= pc.numQubits {
		return fmt.Errorf("qubit index out of range")
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	bitMask := 1 << qubitIdx
	inv_sqrt2 := 1.0 / math.Sqrt(2)

	// Create temporary state to avoid race conditions
	newState := make([]complex128, pc.stateSize)

	pc.parallelMap(func(i int) {
		if i&bitMask == 0 {
			// This thread handles i with qubitIdx = 0
			i0 := i
			i1 := i | bitMask

			a0 := pc.state[i0]
			a1 := pc.state[i1]

			newState[i0] = complex(inv_sqrt2, 0) * (a0 + a1)
			newState[i1] = complex(inv_sqrt2, 0) * (a0 - a1)
		}
	})

	pc.state = newState
	return nil
}

// ApplyRY applies RY rotation gate in parallel
func (pc *ParallelCPU) ApplyRY(qubitIdx int, theta float64) error {
	if qubitIdx < 0 || qubitIdx >= pc.numQubits {
		return fmt.Errorf("qubit index out of range")
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	bitMask := 1 << qubitIdx
	cosHalf := math.Cos(theta / 2)
	sinHalf := math.Sin(theta / 2)

	newState := make([]complex128, pc.stateSize)

	pc.parallelMap(func(i int) {
		if i&bitMask == 0 {
			i0 := i
			i1 := i | bitMask

			a0 := pc.state[i0]
			a1 := pc.state[i1]

			newState[i0] = complex(cosHalf, 0)*a0 - complex(sinHalf, 0)*a1
			newState[i1] = complex(sinHalf, 0)*a0 + complex(cosHalf, 0)*a1
		}
	})

	pc.state = newState
	return nil
}

// ApplyRZ applies RZ rotation gate in parallel
func (pc *ParallelCPU) ApplyRZ(qubitIdx int, theta float64) error {
	if qubitIdx < 0 || qubitIdx >= pc.numQubits {
		return fmt.Errorf("qubit index out of range")
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	bitMask := 1 << qubitIdx
	halfTheta := theta / 2
	phase0 := complex(math.Cos(-halfTheta), math.Sin(-halfTheta))
	phase1 := complex(math.Cos(halfTheta), math.Sin(halfTheta))

	pc.parallelMap(func(i int) {
		if i&bitMask == 0 {
			pc.state[i] *= phase0
		} else {
			pc.state[i] *= phase1
		}
	})

	return nil
}

// ApplyCNOT applies CNOT gate in parallel
func (pc *ParallelCPU) ApplyCNOT(controlIdx, targetIdx int) error {
	if controlIdx < 0 || controlIdx >= pc.numQubits {
		return fmt.Errorf("control qubit index out of range")
	}
	if targetIdx < 0 || targetIdx >= pc.numQubits {
		return fmt.Errorf("target qubit index out of range")
	}
	if controlIdx == targetIdx {
		return fmt.Errorf("control and target must be different")
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	controlMask := 1 << controlIdx
	targetMask := 1 << targetIdx

	newState := make([]complex128, pc.stateSize)
	copy(newState, pc.state)

	pc.parallelMap(func(i int) {
		// Only swap when control bit is 1 and target bit is 0
		if (i&controlMask) != 0 && (i&targetMask) == 0 {
			i0 := i
			i1 := i | targetMask

			// Swap amplitudes
			newState[i0], newState[i1] = pc.state[i1], pc.state[i0]
		}
	})

	pc.state = newState
	return nil
}

// ComputeProbabilities returns measurement probabilities in parallel
func (pc *ParallelCPU) ComputeProbabilities() []float64 {
	pc.mu.RLock()
	defer pc.mu.RUnlock()

	probs := make([]float64, pc.stateSize)

	pc.parallelMap(func(i int) {
		amp := pc.state[i]
		probs[i] = real(amp)*real(amp) + imag(amp)*imag(amp)
	})

	return probs
}

// GetState returns the current quantum state
func (pc *ParallelCPU) GetState() []complex128 {
	pc.mu.RLock()
	defer pc.mu.RUnlock()

	stateCopy := make([]complex128, pc.stateSize)
	copy(stateCopy, pc.state)
	return stateCopy
}

// SetState sets the quantum state
func (pc *ParallelCPU) SetState(state []complex128) error {
	if len(state) != pc.stateSize {
		return fmt.Errorf("state size mismatch")
	}

	pc.mu.Lock()
	defer pc.mu.Unlock()

	copy(pc.state, state)
	return nil
}

// ResetState resets to |0...0⟩
func (pc *ParallelCPU) ResetState() {
	pc.mu.Lock()
	defer pc.mu.Unlock()

	for i := range pc.state {
		pc.state[i] = 0
	}
	pc.state[0] = 1.0
}

// ApplyParameterizedLayer applies a VQC layer in parallel
func (pc *ParallelCPU) ApplyParameterizedLayer(params []float64) error {
	if len(params) < pc.numQubits*2 {
		return fmt.Errorf("insufficient parameters")
	}

	// Apply RY gates in parallel
	for i := 0; i < pc.numQubits; i++ {
		pc.ApplyRY(i, params[i])
	}

	// Apply RZ gates in parallel
	for i := 0; i < pc.numQubits; i++ {
		pc.ApplyRZ(i, params[pc.numQubits+i])
	}

	// Apply CNOT entangling layer
	for i := 0; i < pc.numQubits-1; i++ {
		pc.ApplyCNOT(i, i+1)
	}

	// Ring closure
	if pc.numQubits > 2 {
		pc.ApplyCNOT(pc.numQubits-1, 0)
	}

	return nil
}

// Forward performs forward pass through the circuit
func (pc *ParallelCPU) Forward(input []float64, params []float64) ([]float64, error) {
	pc.ResetState()

	// Encode input
	for i := 0; i < len(input) && i < pc.numQubits; i++ {
		theta := math.Pi * input[i]
		pc.ApplyRY(i, theta)
	}

	// Apply parameterized layers
	paramsPerLayer := pc.numQubits * 2
	numLayers := len(params) / paramsPerLayer

	for layer := 0; layer < numLayers; layer++ {
		layerParams := params[layer*paramsPerLayer : (layer+1)*paramsPerLayer]
		if err := pc.ApplyParameterizedLayer(layerParams); err != nil {
			return nil, err
		}
	}

	// Return probabilities as output
	return pc.ComputeProbabilities(), nil
}

// ComputeGradient computes gradient for a single parameter using parameter shift rule
func (pc *ParallelCPU) ComputeGradient(input []float64, params []float64, targetOutput []float64, paramIdx int) (float64, error) {
	// Save current state
	originalState := pc.GetState()

	// Forward pass with θ + π/2
	paramsPlus := make([]float64, len(params))
	copy(paramsPlus, params)
	paramsPlus[paramIdx] += math.Pi / 2

	outputPlus, err := pc.Forward(input, paramsPlus)
	if err != nil {
		return 0, err
	}

	// Restore state
	pc.SetState(originalState)

	// Forward pass with θ - π/2
	paramsMinus := make([]float64, len(params))
	copy(paramsMinus, params)
	paramsMinus[paramIdx] -= math.Pi / 2

	outputMinus, err := pc.Forward(input, paramsMinus)
	if err != nil {
		return 0, err
	}

	// Compute loss difference
	lossPlus := 0.0
	lossMinus := 0.0
	for i := range outputPlus {
		if i < len(targetOutput) {
			lossPlus += (outputPlus[i] - targetOutput[i]) * (outputPlus[i] - targetOutput[i])
			lossMinus += (outputMinus[i] - targetOutput[i]) * (outputMinus[i] - targetOutput[i])
		}
	}

	// Gradient via parameter shift rule
	gradient := (lossPlus - lossMinus) / 2.0

	// Restore original state
	pc.SetState(originalState)

	return gradient, nil
}

// Benchmark measures performance
func (pc *ParallelCPU) Benchmark() {
	fmt.Printf("\n🧪 Benchmarking Parallel CPU Performance (%d threads)\n", pc.numThreads)
	fmt.Println("═══════════════════════════════════════════")

	// Benchmark Hadamard
	start := time.Now()
	for i := 0; i < 1000; i++ {
		pc.ApplyHadamard(0)
	}
	hadamardTime := time.Since(start).Seconds()

	// Benchmark RY
	start = time.Now()
	for i := 0; i < 1000; i++ {
		pc.ApplyRY(0, 1.57)
	}
	ryTime := time.Since(start).Seconds()

	// Benchmark CNOT
	start = time.Now()
	for i := 0; i < 1000; i++ {
		if pc.numQubits >= 2 {
			pc.ApplyCNOT(0, 1)
		}
	}
	cnotTime := time.Since(start).Seconds()

	fmt.Printf("Hadamard: %.2f µs per gate (%.1fK gates/s)\n",
		hadamardTime*1000, 1000.0/hadamardTime/1000.0)
	fmt.Printf("RY:       %.2f µs per gate (%.1fK gates/s)\n",
		ryTime*1000, 1000.0/ryTime/1000.0)
	fmt.Printf("CNOT:     %.2f µs per gate (%.1fK gates/s)\n",
		cnotTime*1000, 1000.0/cnotTime/1000.0)
	fmt.Println("═══════════════════════════════════════════")
}
