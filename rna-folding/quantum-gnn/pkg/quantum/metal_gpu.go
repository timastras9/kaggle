// +build darwin,metal

package quantum

/*
#cgo CFLAGS: -I${SRCDIR}/../../metal-quantum/src
#cgo LDFLAGS: -framework Metal -framework Foundation -framework CoreGraphics
#include "quantum_metal.h"
#include <stdlib.h>

// Forward declarations
typedef struct MetalQuantumContext MetalQuantumContext;

MetalQuantumContext* quantum_metal_init(const char *shaderPath, uint32_t numQubits);
void quantum_metal_cleanup(MetalQuantumContext *ctx);
void quantum_metal_set_state(MetalQuantumContext *ctx, Complex *state);
void quantum_metal_get_state(MetalQuantumContext *ctx, Complex *state);
void quantum_metal_reset_state(MetalQuantumContext *ctx);
void quantum_metal_apply_hadamard(MetalQuantumContext *ctx, uint32_t qubitIdx);
void quantum_metal_apply_rx(MetalQuantumContext *ctx, uint32_t qubitIdx, float theta);
void quantum_metal_apply_ry(MetalQuantumContext *ctx, uint32_t qubitIdx, float theta);
void quantum_metal_apply_rz(MetalQuantumContext *ctx, uint32_t qubitIdx, float theta);
void quantum_metal_apply_cnot(MetalQuantumContext *ctx, uint32_t controlIdx, uint32_t targetIdx);
void quantum_metal_compute_probabilities(MetalQuantumContext *ctx, float *probabilities);
void quantum_metal_benchmark(MetalQuantumContext *ctx);
*/
import "C"
import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"
)

// MetalGPU represents a Metal GPU-accelerated quantum circuit
type MetalGPU struct {
	ctx       *C.MetalQuantumContext
	numQubits int
	stateSize int
	useGPU    bool
}

// NewMetalGPU creates a new GPU-accelerated quantum circuit
func NewMetalGPU(numQubits int) (*MetalGPU, error) {
	// Check if running on macOS
	if runtime.GOOS != "darwin" {
		return nil, fmt.Errorf("Metal GPU acceleration only available on macOS")
	}

	// Find the shader library
	shaderPath := filepath.Join("metal-quantum", "build", "quantum_circuits.metallib")
	if _, err := os.Stat(shaderPath); os.IsNotExist(err) {
		return nil, fmt.Errorf("Metal shader library not found at %s (run 'make' in metal-quantum directory)", shaderPath)
	}

	cShaderPath := C.CString(shaderPath)
	defer C.free(unsafe.Pointer(cShaderPath))

	// Initialize Metal context
	ctx := C.quantum_metal_init(cShaderPath, C.uint32_t(numQubits))
	if ctx == nil {
		return nil, fmt.Errorf("failed to initialize Metal GPU context")
	}

	stateSize := 1 << numQubits

	gpu := &MetalGPU{
		ctx:       ctx,
		numQubits: numQubits,
		stateSize: stateSize,
		useGPU:    true,
	}

	// Initialize state to |0...0⟩
	C.quantum_metal_reset_state(ctx)

	fmt.Printf("✅ Metal GPU quantum circuit initialized (%d qubits, %d state size)\n", numQubits, stateSize)

	return gpu, nil
}

// Close releases GPU resources
func (g *MetalGPU) Close() {
	if g.ctx != nil {
		C.quantum_metal_cleanup(g.ctx)
		g.ctx = nil
	}
}

// SetState sets the quantum state from CPU memory
func (g *MetalGPU) SetState(state []complex128) error {
	if len(state) != g.stateSize {
		return fmt.Errorf("state size mismatch: got %d, expected %d", len(state), g.stateSize)
	}

	// Convert Go complex128 to C Complex (float32)
	cState := make([]C.Complex, g.stateSize)
	for i, amp := range state {
		cState[i].real = C.float(real(amp))
		cState[i].imag = C.float(imag(amp))
	}

	C.quantum_metal_set_state(g.ctx, (*C.Complex)(unsafe.Pointer(&cState[0])))
	return nil
}

// GetState retrieves the quantum state to CPU memory
func (g *MetalGPU) GetState() ([]complex128, error) {
	cState := make([]C.Complex, g.stateSize)
	C.quantum_metal_get_state(g.ctx, (*C.Complex)(unsafe.Pointer(&cState[0])))

	// Convert C Complex to Go complex128
	state := make([]complex128, g.stateSize)
	for i, amp := range cState {
		state[i] = complex(float64(amp.real), float64(amp.imag))
	}

	return state, nil
}

// ResetState resets to |0...0⟩
func (g *MetalGPU) ResetState() {
	C.quantum_metal_reset_state(g.ctx)
}

// ApplyHadamard applies Hadamard gate on GPU
func (g *MetalGPU) ApplyHadamard(qubitIdx int) error {
	if qubitIdx < 0 || qubitIdx >= g.numQubits {
		return fmt.Errorf("qubit index %d out of range [0, %d)", qubitIdx, g.numQubits)
	}
	C.quantum_metal_apply_hadamard(g.ctx, C.uint32_t(qubitIdx))
	return nil
}

// ApplyRX applies RX(theta) gate on GPU
func (g *MetalGPU) ApplyRX(qubitIdx int, theta float64) error {
	if qubitIdx < 0 || qubitIdx >= g.numQubits {
		return fmt.Errorf("qubit index %d out of range [0, %d)", qubitIdx, g.numQubits)
	}
	C.quantum_metal_apply_rx(g.ctx, C.uint32_t(qubitIdx), C.float(theta))
	return nil
}

// ApplyRY applies RY(theta) gate on GPU
func (g *MetalGPU) ApplyRY(qubitIdx int, theta float64) error {
	if qubitIdx < 0 || qubitIdx >= g.numQubits {
		return fmt.Errorf("qubit index %d out of range [0, %d)", qubitIdx, g.numQubits)
	}
	C.quantum_metal_apply_ry(g.ctx, C.uint32_t(qubitIdx), C.float(theta))
	return nil
}

// ApplyRZ applies RZ(theta) gate on GPU
func (g *MetalGPU) ApplyRZ(qubitIdx int, theta float64) error {
	if qubitIdx < 0 || qubitIdx >= g.numQubits {
		return fmt.Errorf("qubit index %d out of range [0, %d)", qubitIdx, g.numQubits)
	}
	C.quantum_metal_apply_rz(g.ctx, C.uint32_t(qubitIdx), C.float(theta))
	return nil
}

// ApplyCNOT applies CNOT gate on GPU
func (g *MetalGPU) ApplyCNOT(controlIdx, targetIdx int) error {
	if controlIdx < 0 || controlIdx >= g.numQubits {
		return fmt.Errorf("control qubit index %d out of range [0, %d)", controlIdx, g.numQubits)
	}
	if targetIdx < 0 || targetIdx >= g.numQubits {
		return fmt.Errorf("target qubit index %d out of range [0, %d)", targetIdx, g.numQubits)
	}
	if controlIdx == targetIdx {
		return fmt.Errorf("control and target qubits must be different")
	}
	C.quantum_metal_apply_cnot(g.ctx, C.uint32_t(controlIdx), C.uint32_t(targetIdx))
	return nil
}

// ComputeProbabilities computes measurement probabilities on GPU
func (g *MetalGPU) ComputeProbabilities() ([]float64, error) {
	cProbs := make([]C.float, g.stateSize)
	C.quantum_metal_compute_probabilities(g.ctx, (*C.float)(unsafe.Pointer(&cProbs[0])))

	// Convert to Go float64
	probs := make([]float64, g.stateSize)
	for i, p := range cProbs {
		probs[i] = float64(p)
	}

	return probs, nil
}

// Measure performs a measurement and collapses the state
func (g *MetalGPU) Measure() (int, error) {
	probs, err := g.ComputeProbabilities()
	if err != nil {
		return 0, err
	}

	// Sample from probability distribution
	r := randomFloat()
	cumulative := 0.0
	for i, p := range probs {
		cumulative += p
		if r < cumulative {
			// Collapse to this state
			newState := make([]complex128, g.stateSize)
			newState[i] = 1.0
			g.SetState(newState)
			return i, nil
		}
	}

	// Shouldn't reach here, but return last state
	return g.stateSize - 1, nil
}

// Benchmark runs performance benchmarks
func (g *MetalGPU) Benchmark() {
	C.quantum_metal_benchmark(g.ctx)
}

// ApplyParameterizedLayer applies a layer of parameterized gates (for VQC)
func (g *MetalGPU) ApplyParameterizedLayer(params []float64) error {
	if len(params) < g.numQubits*2 {
		return fmt.Errorf("insufficient parameters: got %d, need at least %d", len(params), g.numQubits*2)
	}

	// Apply RY gates
	for i := 0; i < g.numQubits; i++ {
		g.ApplyRY(i, params[i])
	}

	// Apply RZ gates
	for i := 0; i < g.numQubits; i++ {
		g.ApplyRZ(i, params[g.numQubits+i])
	}

	// Apply CNOT entangling layer
	for i := 0; i < g.numQubits-1; i++ {
		g.ApplyCNOT(i, i+1)
	}
	// Ring closure
	if g.numQubits > 2 {
		g.ApplyCNOT(g.numQubits-1, 0)
	}

	return nil
}

// Forward performs a forward pass through the quantum circuit (for neural network integration)
func (g *MetalGPU) Forward(input []float64, params []float64) ([]float64, error) {
	// Reset to |0⟩ state
	g.ResetState()

	// Encode input using RY rotations
	for i := 0; i < len(input) && i < g.numQubits; i++ {
		theta := math.Pi * input[i] // Map [0,1] to [0, π]
		g.ApplyRY(i, theta)
	}

	// Apply parameterized layers
	paramsPerLayer := g.numQubits * 2
	numLayers := len(params) / paramsPerLayer

	for layer := 0; layer < numLayers; layer++ {
		layerParams := params[layer*paramsPerLayer : (layer+1)*paramsPerLayer]
		if err := g.ApplyParameterizedLayer(layerParams); err != nil {
			return nil, err
		}
	}

	// Measure probabilities as output
	return g.ComputeProbabilities()
}

// ComputeGradient computes gradient using parameter shift rule on GPU
func (g *MetalGPU) ComputeGradient(input []float64, params []float64, targetOutput []float64, paramIdx int) (float64, error) {
	// Save current state
	originalState, err := g.GetState()
	if err != nil {
		return 0, err
	}

	// Forward pass with θ + π/2
	paramsPlus := make([]float64, len(params))
	copy(paramsPlus, params)
	paramsPlus[paramIdx] += math.Pi / 2

	outputPlus, err := g.Forward(input, paramsPlus)
	if err != nil {
		return 0, err
	}

	// Restore state
	g.SetState(originalState)

	// Forward pass with θ - π/2
	paramsMinus := make([]float64, len(params))
	copy(paramsMinus, params)
	paramsMinus[paramIdx] -= math.Pi / 2

	outputMinus, err := g.Forward(input, paramsMinus)
	if err != nil {
		return 0, err
	}

	// Compute loss difference
	lossPlus := 0.0
	lossMinus := 0.0
	for i := range outputPlus {
		lossPlus += (outputPlus[i] - targetOutput[i]) * (outputPlus[i] - targetOutput[i])
		lossMinus += (outputMinus[i] - targetOutput[i]) * (outputMinus[i] - targetOutput[i])
	}

	// Gradient via parameter shift rule
	gradient := (lossPlus - lossMinus) / 2.0

	// Restore original state
	g.SetState(originalState)

	return gradient, nil
}

// Helper function for random sampling
func randomFloat() float64 {
	// Simple random number generator (replace with crypto/rand for production)
	return math.Abs(math.Sin(float64(C.random())))
}
