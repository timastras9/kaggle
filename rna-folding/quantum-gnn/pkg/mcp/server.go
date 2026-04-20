// pkg/mcp/server.go
// Model Context Protocol Server for Quantum Generative GNN
package mcp

import (
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"quantum-generative-gnn/pkg/generative"
	"quantum-generative-gnn/pkg/gnn"
	"quantum-generative-gnn/pkg/graph"
	"quantum-generative-gnn/pkg/quantum"
)

// MCPServer provides Model Context Protocol interface
type MCPServer struct {
	DeepQGNN *gnn.DeepQuantumGNN
	VAE      *generative.GraphVAE
	Port     int
}

// MCPRequest represents an incoming MCP request
type MCPRequest struct {
	Tool   string                 `json:"tool"`
	Params map[string]interface{} `json:"params"`
}

// MCPResponse represents an MCP response
type MCPResponse struct {
	Success bool        `json:"success"`
	Data    interface{} `json:"data,omitempty"`
	Error   string      `json:"error,omitempty"`
}

// NewMCPServer creates a new MCP server
func NewMCPServer(port int) *MCPServer {
	// Initialize models
	deepQGNN := gnn.NewDeepQuantumGNN(
		9,   // Input dim (atom features)
		64,  // Embedding dim
		128, // Hidden dim
		8,   // Output dim (properties)
		4,   // Num attention heads
	)

	vae := generative.NewGraphVAE(
		32,  // Latent dim
		128, // Hidden dim
		50,  // Max atoms
		100, // Max bonds
	)

	return &MCPServer{
		DeepQGNN: deepQGNN,
		VAE:      vae,
		Port:     port,
	}
}

// Start starts the MCP server
func (s *MCPServer) Start() error {
	http.HandleFunc("/mcp", s.handleMCP)
	http.HandleFunc("/health", s.handleHealth)

	addr := fmt.Sprintf(":%d", s.Port)
	fmt.Printf("🚀 MCP Server starting on %s\n", addr)
	fmt.Printf("📡 Available tools:\n")
	fmt.Printf("   - generate_molecule\n")
	fmt.Printf("   - optimize_molecule\n")
	fmt.Printf("   - predict_properties\n")
	fmt.Printf("   - run_quantum_circuit\n")
	fmt.Printf("   - interpolate_molecules\n")
	fmt.Printf("   - batch_predict\n")
	fmt.Printf("   - latent_space_sample\n")
	fmt.Printf("   - encode_molecule\n")

	return http.ListenAndServe(addr, nil)
}

// handleMCP handles MCP tool requests
func (s *MCPServer) handleMCP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		s.sendError(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req MCPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		s.sendError(w, fmt.Sprintf("Invalid request: %v", err), http.StatusBadRequest)
		return
	}

	// Route to appropriate tool
	var result interface{}
	var err error

	switch req.Tool {
	case "generate_molecule":
		result, err = s.toolGenerateMolecule(req.Params)
	case "optimize_molecule":
		result, err = s.toolOptimizeMolecule(req.Params)
	case "predict_properties":
		result, err = s.toolPredictProperties(req.Params)
	case "run_quantum_circuit":
		result, err = s.toolRunQuantumCircuit(req.Params)
	case "interpolate_molecules":
		result, err = s.toolInterpolateMolecules(req.Params)
	case "batch_predict":
		result, err = s.toolBatchPredict(req.Params)
	case "latent_space_sample":
		result, err = s.toolLatentSpaceSample(req.Params)
	case "encode_molecule":
		result, err = s.toolEncodeMolecule(req.Params)
	default:
		s.sendError(w, fmt.Sprintf("Unknown tool: %s", req.Tool), http.StatusBadRequest)
		return
	}

	if err != nil {
		s.sendError(w, err.Error(), http.StatusInternalServerError)
		return
	}

	s.sendSuccess(w, result)
}

// toolGenerateMolecule generates a new molecule
func (s *MCPServer) toolGenerateMolecule(params map[string]interface{}) (interface{}, error) {
	// Check if target properties specified
	targetProps := make(map[string]float64)
	if props, ok := params["target_properties"].(map[string]interface{}); ok {
		for k, v := range props {
			if val, ok := v.(float64); ok {
				targetProps[k] = val
			}
		}
	}

	var mol *graph.MoleculeGraph
	var err error

	if len(targetProps) > 0 {
		// Generate with target properties
		mol, err = s.VAE.GenerateWithProperties(targetProps)
	} else {
		// Generate random molecule
		mol, err = s.VAE.Generate()
	}

	if err != nil {
		return nil, err
	}

	// Compute properties
	props := mol.ComputeProperties()

	return map[string]interface{}{
		"num_atoms":    mol.NumAtoms,
		"num_bonds":    mol.NumBonds,
		"molecular_weight": props.MolecularWeight,
		"num_hbd":      props.NumHBD,
		"num_hba":      props.NumHBA,
		"rotatable_bonds": props.NumRotatableBonds,
		"generated_at": time.Now().Unix(),
	}, nil
}

// toolOptimizeMolecule optimizes a molecule for target properties
func (s *MCPServer) toolOptimizeMolecule(params map[string]interface{}) (interface{}, error) {
	iterations := 10
	if iter, ok := params["iterations"].(float64); ok {
		iterations = int(iter)
	}

	targetProps := make(map[string]float64)
	if props, ok := params["target_properties"].(map[string]interface{}); ok {
		for k, v := range props {
			if val, ok := v.(float64); ok {
				targetProps[k] = val
			}
		}
	}

	// Optimization loop
	bestMol := (*graph.MoleculeGraph)(nil)
	bestScore := 1e10

	for i := 0; i < iterations; i++ {
		mol, err := s.VAE.GenerateWithProperties(targetProps)
		if err != nil {
			continue
		}

		// Score molecule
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
		return nil, fmt.Errorf("optimization failed")
	}

	props := bestMol.ComputeProperties()

	return map[string]interface{}{
		"num_atoms":        bestMol.NumAtoms,
		"num_bonds":        bestMol.NumBonds,
		"molecular_weight": props.MolecularWeight,
		"optimization_score": bestScore,
		"iterations":       iterations,
	}, nil
}

// toolPredictProperties predicts properties of a molecule
func (s *MCPServer) toolPredictProperties(params map[string]interface{}) (interface{}, error) {
	// In real implementation, would parse SMILES or molecule structure
	// For now, create a simple test molecule
	mol := graph.NewMoleculeGraph()
	mol.AddAtom(graph.AtomC)
	mol.AddAtom(graph.AtomC)
	mol.AddBond(0, 1, graph.Single)

	// Predict using deep quantum GNN
	predictions, err := s.DeepQGNN.PredictProperties(mol)
	if err != nil {
		return nil, err
	}

	return map[string]interface{}{
		"predicted_properties": predictions,
		"num_atoms":            mol.NumAtoms,
		"num_bonds":            mol.NumBonds,
	}, nil
}

// toolRunQuantumCircuit runs a quantum circuit simulation
func (s *MCPServer) toolRunQuantumCircuit(params map[string]interface{}) (interface{}, error) {
	numQubits := 4
	if n, ok := params["num_qubits"].(float64); ok {
		numQubits = int(n)
	}

	depth := 3
	if d, ok := params["depth"].(float64); ok {
		depth = int(d)
	}

	// Create and run quantum circuit
	vqc := quantum.NewVQCLayer(numQubits, numQubits, depth)

	// Random input
	input := make([]float64, numQubits)
	for i := 0; i < numQubits; i++ {
		input[i] = 0.5 // Balanced superposition
	}

	output, err := vqc.Forward(input)
	if err != nil {
		return nil, err
	}

	return map[string]interface{}{
		"num_qubits": numQubits,
		"depth":      depth,
		"output":     output,
		"circuit_type": "VQC",
	}, nil
}

// toolInterpolateMolecules interpolates between two molecules
func (s *MCPServer) toolInterpolateMolecules(params map[string]interface{}) (interface{}, error) {
	steps := 5
	if s, ok := params["steps"].(float64); ok {
		steps = int(s)
	}

	// Create two simple molecules for demo
	mol1 := graph.NewMoleculeGraph()
	mol1.AddAtom(graph.AtomC)
	mol1.AddAtom(graph.AtomC)
	mol1.AddBond(0, 1, graph.Single)

	mol2 := graph.NewMoleculeGraph()
	mol2.AddAtom(graph.AtomC)
	mol2.AddAtom(graph.AtomN)
	mol2.AddAtom(graph.AtomO)
	mol2.AddBond(0, 1, graph.Double)
	mol2.AddBond(1, 2, graph.Single)

	// Interpolate
	interpolated, err := s.VAE.Interpolate(mol1, mol2, steps)
	if err != nil {
		return nil, err
	}

	// Return summary
	results := make([]map[string]interface{}, len(interpolated))
	for i, mol := range interpolated {
		props := mol.ComputeProperties()
		results[i] = map[string]interface{}{
			"step":             i,
			"num_atoms":        mol.NumAtoms,
			"num_bonds":        mol.NumBonds,
			"molecular_weight": props.MolecularWeight,
		}
	}

	return map[string]interface{}{
		"interpolation_steps": results,
		"total_steps":         steps,
	}, nil
}

// toolBatchPredict predicts properties for multiple molecules
func (s *MCPServer) toolBatchPredict(params map[string]interface{}) (interface{}, error) {
	batchSize := 10
	if b, ok := params["batch_size"].(float64); ok {
		batchSize = int(b)
	}

	results := make([]map[string]interface{}, batchSize)

	for i := 0; i < batchSize; i++ {
		// Generate a molecule
		mol, err := s.VAE.Generate()
		if err != nil {
			continue
		}

		// Predict properties
		predictions, err := s.DeepQGNN.PredictProperties(mol)
		if err != nil {
			continue
		}

		results[i] = map[string]interface{}{
			"molecule_id":  i,
			"properties":   predictions,
			"num_atoms":    mol.NumAtoms,
			"num_bonds":    mol.NumBonds,
		}
	}

	return map[string]interface{}{
		"batch_size":    batchSize,
		"predictions":   results,
		"processed_at":  time.Now().Unix(),
	}, nil
}

// toolLatentSpaceSample samples from latent space
func (s *MCPServer) toolLatentSpaceSample(params map[string]interface{}) (interface{}, error) {
	numSamples := 5
	if n, ok := params["num_samples"].(float64); ok {
		numSamples = int(n)
	}

	samples := make([]map[string]interface{}, numSamples)

	for i := 0; i < numSamples; i++ {
		mol, err := s.VAE.Generate()
		if err != nil {
			continue
		}

		props := mol.ComputeProperties()
		samples[i] = map[string]interface{}{
			"sample_id":        i,
			"num_atoms":        mol.NumAtoms,
			"num_bonds":        mol.NumBonds,
			"molecular_weight": props.MolecularWeight,
		}
	}

	return map[string]interface{}{
		"samples":      samples,
		"num_samples":  numSamples,
		"latent_dim":   s.VAE.LatentDim,
	}, nil
}

// toolEncodeMolecule encodes a molecule to latent space
func (s *MCPServer) toolEncodeMolecule(params map[string]interface{}) (interface{}, error) {
	// Create a test molecule
	mol := graph.NewMoleculeGraph()
	mol.AddAtom(graph.AtomC)
	mol.AddAtom(graph.AtomC)
	mol.AddBond(0, 1, graph.Single)

	// Encode
	latentCode, err := s.VAE.Encode(mol)
	if err != nil {
		return nil, err
	}

	return map[string]interface{}{
		"latent_mean":     latentCode.Mean,
		"latent_log_var":  latentCode.LogVar,
		"latent_sample":   latentCode.Sample,
		"latent_dim":      len(latentCode.Mean),
	}, nil
}

// handleHealth handles health check requests
func (s *MCPServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "healthy",
		"service": "quantum-generative-gnn",
		"version": "1.0.0",
	})
}

// sendSuccess sends a success response
func (s *MCPServer) sendSuccess(w http.ResponseWriter, data interface{}) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(MCPResponse{
		Success: true,
		Data:    data,
	})
}

// sendError sends an error response
func (s *MCPServer) sendError(w http.ResponseWriter, message string, statusCode int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(statusCode)
	json.NewEncoder(w).Encode(MCPResponse{
		Success: false,
		Error:   message,
	})
}
