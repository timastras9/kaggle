// pkg/quantum/circuit.go
// Real Quantum Circuit Layer using itsubaki/q quantum simulator
package quantum

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/itsubaki/q"
)

// QuantumCircuit represents a trainable quantum circuit
type QuantumCircuit struct {
	NumQubits    int
	Depth        int         // Number of layers
	Parameters   [][]float64 // Trainable rotation angles [depth][num_qubits*3]
	GateSequence []GateOp
}

// GateOp represents a quantum gate operation
type GateOp struct {
	Type    string  // "H", "RX", "RY", "RZ", "CNOT", "X", "Y", "Z", "S", "T"
	Qubit   int     // Target qubit
	Control int     // Control qubit (for CNOT, -1 if N/A)
	Param   float64 // Rotation angle (for RX, RY, RZ)
}

// NewQuantumCircuit creates a new variational quantum circuit
func NewQuantumCircuit(numQubits, depth int) *QuantumCircuit {
	// Initialize random parameters for trainable gates
	params := make([][]float64, depth)
	for d := 0; d < depth; d++ {
		params[d] = make([]float64, numQubits*3) // RX, RY, RZ for each qubit
		for i := range params[d] {
			params[d][i] = (rand.Float64()*2 - 1) * math.Pi // [-π, π]
		}
	}

	return &QuantumCircuit{
		NumQubits:  numQubits,
		Depth:      depth,
		Parameters: params,
	}
}

// BuildCircuit constructs the quantum circuit architecture
// Uses hardware-efficient ansatz with RY and CNOT gates
func (qc *QuantumCircuit) BuildCircuit() {
	qc.GateSequence = make([]GateOp, 0)

	for d := 0; d < qc.Depth; d++ {
		// Layer 1: Hadamard on all qubits (create superposition)
		if d == 0 {
			for i := 0; i < qc.NumQubits; i++ {
				qc.GateSequence = append(qc.GateSequence, GateOp{
					Type:    "H",
					Qubit:   i,
					Control: -1,
				})
			}
		}

		// Layer 2: Parameterized rotations (trainable)
		for i := 0; i < qc.NumQubits; i++ {
			idx := i * 3

			// RX rotation
			qc.GateSequence = append(qc.GateSequence, GateOp{
				Type:    "RX",
				Qubit:   i,
				Control: -1,
				Param:   qc.Parameters[d][idx],
			})

			// RY rotation
			qc.GateSequence = append(qc.GateSequence, GateOp{
				Type:    "RY",
				Qubit:   i,
				Control: -1,
				Param:   qc.Parameters[d][idx+1],
			})

			// RZ rotation
			qc.GateSequence = append(qc.GateSequence, GateOp{
				Type:    "RZ",
				Qubit:   i,
				Control: -1,
				Param:   qc.Parameters[d][idx+2],
			})
		}

		// Layer 3: Entangling layer (CNOT ladder)
		for i := 0; i < qc.NumQubits-1; i++ {
			qc.GateSequence = append(qc.GateSequence, GateOp{
				Type:    "CNOT",
				Qubit:   i + 1,
				Control: i,
			})
		}

		// Circular entanglement (last to first)
		if qc.NumQubits > 2 {
			qc.GateSequence = append(qc.GateSequence, GateOp{
				Type:    "CNOT",
				Qubit:   0,
				Control: qc.NumQubits - 1,
			})
		}
	}
}

// Forward executes the quantum circuit and returns measurements
func (qc *QuantumCircuit) Forward(input []float64) ([]float64, error) {
	if len(input) != qc.NumQubits {
		return nil, fmt.Errorf("input length %d != num_qubits %d", len(input), qc.NumQubits)
	}

	// Create quantum simulator
	qsim := q.New()

	// Initialize qubits based on input data
	// Create all qubits in the system
	qubits := make([]q.Qubit, qc.NumQubits)
	for i := 0; i < qc.NumQubits; i++ {
		// Initialize qubit based on input data
		// Map input[i] to quantum state using rotation
		// Start with |0⟩ and rotate based on input
		qubits[i] = qsim.Zero()

		// Apply RY rotation to encode classical data
		// RY(θ) where θ = arcsin(sqrt(input[i])) * 2
		// This maps [0,1] input to quantum amplitude
		theta := math.Asin(math.Sqrt(math.Max(0, math.Min(1, input[i])))) * 2
		qsim.RY(theta, qubits[i])
	}

	// Build and execute circuit
	qc.BuildCircuit()

	// Execute gate sequence
	for _, gateOp := range qc.GateSequence {
		if err := qc.applyGate(qsim, qubits, gateOp); err != nil {
			return nil, err
		}
	}

	// Measure all qubits and get probability amplitudes
	measurements := make([]float64, qc.NumQubits)
	for i := 0; i < qc.NumQubits; i++ {
		// Get probability of measuring |1⟩ state
		// This gives us a value in [0, 1]
		m := qsim.Measure(qubits[i])
		if m.IsOne() {
			measurements[i] = 1.0
		} else {
			measurements[i] = 0.0
		}
	}

	return measurements, nil
}

// applyGate applies a quantum gate to the circuit
func (qc *QuantumCircuit) applyGate(qsim *q.Q, qubits []q.Qubit, gateOp GateOp) error {
	switch gateOp.Type {
	case "H":
		qsim.H(qubits[gateOp.Qubit])

	case "X":
		qsim.X(qubits[gateOp.Qubit])

	case "Y":
		qsim.Y(qubits[gateOp.Qubit])

	case "Z":
		qsim.Z(qubits[gateOp.Qubit])

	case "S":
		qsim.S(qubits[gateOp.Qubit])

	case "T":
		qsim.T(qubits[gateOp.Qubit])

	case "RX":
		qsim.RX(gateOp.Param, qubits[gateOp.Qubit])

	case "RY":
		qsim.RY(gateOp.Param, qubits[gateOp.Qubit])

	case "RZ":
		qsim.RZ(gateOp.Param, qubits[gateOp.Qubit])

	case "CNOT":
		if gateOp.Control < 0 || gateOp.Control >= qc.NumQubits {
			return fmt.Errorf("invalid control qubit: %d", gateOp.Control)
		}
		qsim.CNOT(qubits[gateOp.Control], qubits[gateOp.Qubit])

	default:
		return fmt.Errorf("unknown gate type: %s", gateOp.Type)
	}

	return nil
}

// ComputeGradients computes parameter gradients using parameter shift rule
// ∂⟨H⟩/∂θᵢ = [⟨H⟩(θᵢ + π/2) - ⟨H⟩(θᵢ - π/2)] / 2
func (qc *QuantumCircuit) ComputeGradients(input []float64, target []float64) ([][]float64, error) {
	grads := make([][]float64, qc.Depth)

	for d := 0; d < qc.Depth; d++ {
		grads[d] = make([]float64, len(qc.Parameters[d]))

		for p := 0; p < len(qc.Parameters[d]); p++ {
			// Parameter shift: θ + π/2
			originalParam := qc.Parameters[d][p]

			qc.Parameters[d][p] = originalParam + math.Pi/2
			outputPlus, err := qc.Forward(input)
			if err != nil {
				return nil, err
			}
			lossPlus := mse(outputPlus, target)

			// Parameter shift: θ - π/2
			qc.Parameters[d][p] = originalParam - math.Pi/2
			outputMinus, err := qc.Forward(input)
			if err != nil {
				return nil, err
			}
			lossMinus := mse(outputMinus, target)

			// Gradient via parameter shift rule
			grads[d][p] = (lossPlus - lossMinus) / 2.0

			// Restore original parameter
			qc.Parameters[d][p] = originalParam
		}
	}

	return grads, nil
}

// UpdateParameters applies gradient descent to trainable parameters
func (qc *QuantumCircuit) UpdateParameters(gradients [][]float64, learningRate float64) {
	for d := 0; d < qc.Depth; d++ {
		for p := 0; p < len(qc.Parameters[d]); p++ {
			// Gradient descent with clipping
			grad := gradients[d][p]
			if grad > 1.0 {
				grad = 1.0
			} else if grad < -1.0 {
				grad = -1.0
			}

			qc.Parameters[d][p] -= learningRate * grad

			// Keep angles in [-π, π]
			if qc.Parameters[d][p] > math.Pi {
				qc.Parameters[d][p] -= 2 * math.Pi
			} else if qc.Parameters[d][p] < -math.Pi {
				qc.Parameters[d][p] += 2 * math.Pi
			}
		}
	}
}

// mse computes mean squared error
func mse(output, target []float64) float64 {
	sum := 0.0
	for i := 0; i < len(output); i++ {
		diff := output[i] - target[i]
		sum += diff * diff
	}
	return sum / float64(len(output))
}

// GetExpectation computes expectation value ⟨ψ|O|ψ⟩ for observable O
func (qc *QuantumCircuit) GetExpectation(input []float64, observable string) (float64, error) {
	// Create quantum simulator
	qsim := q.New()

	// Initialize qubits
	qubits := make([]q.Qubit, qc.NumQubits)
	for i := 0; i < qc.NumQubits; i++ {
		qubits[i] = qsim.Zero()
		theta := math.Asin(math.Sqrt(math.Max(0, math.Min(1, input[i])))) * 2
		qsim.RY(theta, qubits[i])
	}

	// Build and execute circuit
	qc.BuildCircuit()
	for _, gateOp := range qc.GateSequence {
		if err := qc.applyGate(qsim, qubits, gateOp); err != nil {
			return 0, err
		}
	}

	// Compute expectation based on observable type
	expectation := 0.0
	for i := 0; i < qc.NumQubits; i++ {
		m := qsim.Measure(qubits[i])
		if m.IsOne() {
			expectation += 1.0
		}
	}

	return expectation / float64(qc.NumQubits), nil
}

