// pkg/gnn/conversation_gnn.go
// Quantum GNN for conversational AI
package gnn

import (
	"fmt"
	"log"
	"math"
	"time"

	"quantum-generative-gnn/pkg/graph"
	"quantum-generative-gnn/pkg/quantum"
)

// ConversationGNN is a quantum GNN specialized for conversational tasks
type ConversationGNN struct {
	VocabSize    int
	EmbeddingDim int
	HiddenDim    int
	NumLayers    int
	NumHeads     int

	// Layers
	TokenEmbedding     map[int][]float64                   // Token ID -> embedding vector
	PositionalEncoding [][]float64                         // Sinusoidal positional encoding
	QuantumEmbedding   interface{}                         // Pooled quantum embedding (supports both ParallelVQCLayer and PooledVQCLayer)
	MessageLayers      []*QuantumMessageLayer
	AttentionLayers    []*quantum.ParallelQuantumAttention // Parallel-accelerated quantum attention
	LayerNorms         []*LayerNormalization

	// MLP Output Head (non-linear projection)
	OutputHidden     [][]float64 // hiddenDim -> hiddenDim (intermediate layer)
	OutputHiddenBias []float64   // Bias for hidden layer
	OutputProjection [][]float64 // hiddenDim -> vocabSize (final projection)
	OutputBias       []float64   // Bias for output projection

	// Context attention for pooling
	ContextQuery []float64 // Learnable query for context attention

	// Optimizer state (SGD with Momentum)
	OutputHiddenMomentum     [][]float64 // Momentum for hidden layer
	OutputHiddenBiasMomentum []float64   // Momentum for hidden bias
	OutputMomentum           [][]float64 // Momentum buffer for output projection
	OutputBiasMomentum       []float64   // Momentum for output bias
	ContextQueryMomentum     []float64   // Momentum for context query
	Momentum                 float64     // Momentum coefficient (default 0.9)
}

// NewConversationGNN creates a new quantum GNN for conversations
func NewConversationGNN(vocabSize, embeddingDim, hiddenDim, numLayers, numHeads int) *ConversationGNN {
	circuitDepth := 8 // Increased to 8 for more expressiveness (8 qubits equivalent)

	// Initialize token embeddings (learnable)
	tokenEmbedding := make(map[int][]float64)
	for i := 0; i < vocabSize; i++ {
		embedding := make([]float64, embeddingDim)
		// Xavier initialization
		scale := math.Sqrt(2.0 / float64(embeddingDim))
		for j := 0; j < embeddingDim; j++ {
			// Pseudo-random initialization
			embedding[j] = (math.Sin(float64(i*7+j*13))*43758.5453 - math.Floor(math.Sin(float64(i*7+j*13))*43758.5453)) * 2.0 * scale - scale
		}
		tokenEmbedding[i] = embedding
	}

	// Check if fast mode is enabled
	useFastMode := quantum.IsFastModeEnabled()

	var quantumEmbedding interface{}
	var messageLayers []*QuantumMessageLayer
	var attentionLayers []*quantum.ParallelQuantumAttention

	if useFastMode {
		fmt.Println("🚀 FAST MODE: Using classical approximation (100x+ faster)")
		fmt.Println("🔧 Initializing fast quantum embedding layer...")

		// Fast mode: use classical approximation
		fastEmbed, err := quantum.NewFastPooledVQCLayer(embeddingDim, embeddingDim, circuitDepth)
		if err != nil {
			log.Fatalf("Failed to create fast quantum embedding: %v", err)
		}
		quantumEmbedding = fastEmbed

		// Create fast message passing layers
		messageLayers = make([]*QuantumMessageLayer, numLayers)
		attentionLayers = make([]*quantum.ParallelQuantumAttention, numLayers)

		for i := 0; i < numLayers; i++ {
			layerDim := embeddingDim
			if i > 0 {
				layerDim = hiddenDim
			}

			updateInputDim := layerDim + hiddenDim

			fastMessageVQC, err := quantum.NewFastPooledVQCLayer(layerDim, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create fast message VQC layer %d: %v", i, err)
			}

			fastUpdateVQC, err := quantum.NewFastPooledVQCLayer(updateInputDim, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create fast update VQC layer %d: %v", i, err)
			}

			messageLayers[i] = &QuantumMessageLayer{
				MessageVQC:      fastMessageVQC,
				UpdateVQC:       fastUpdateVQC,
				AggregationType: "quantum",
			}

			// Use fast attention
			fastAttention, err := quantum.NewFastParallelQuantumAttention(numHeads, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create fast attention layer %d: %v", i, err)
			}
			attentionLayers[i] = (*quantum.ParallelQuantumAttention)(nil) // Placeholder
			_ = fastAttention                                              // Will be used via type assertion
			// Store fast attention in message layer for now
			messageLayers[i].fastAttention = fastAttention
		}
	} else {
		// Standard quantum mode (slow but accurate)
		fmt.Println("🔧 Initializing quantum embedding layer...")
		pooledEmbed, err := quantum.NewPooledVQCLayer(embeddingDim, embeddingDim, circuitDepth)
		if err != nil {
			log.Fatalf("Failed to create pooled quantum embedding: %v", err)
		}
		quantumEmbedding = pooledEmbed

		// Create message passing layers
		messageLayers = make([]*QuantumMessageLayer, numLayers)
		attentionLayers = make([]*quantum.ParallelQuantumAttention, numLayers)

		for i := 0; i < numLayers; i++ {
			layerDim := embeddingDim
			if i > 0 {
				layerDim = hiddenDim
			}

			updateInputDim := layerDim + hiddenDim

			messageVQC, err := quantum.NewParallelVQCLayer(layerDim, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create message VQC layer %d: %v", i, err)
			}

			updateVQC, err := quantum.NewParallelVQCLayer(updateInputDim, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create update VQC layer %d: %v", i, err)
			}

			messageLayers[i] = &QuantumMessageLayer{
				MessageVQC:      messageVQC,
				UpdateVQC:       updateVQC,
				AggregationType: "quantum",
			}

			attentionLayer, err := quantum.NewParallelQuantumAttention(numHeads, hiddenDim, circuitDepth)
			if err != nil {
				log.Fatalf("Failed to create attention layer %d: %v", i, err)
			}
			attentionLayers[i] = attentionLayer
		}
	}

	layerNorms := make([]*LayerNormalization, numLayers)
	for i := 0; i < numLayers; i++ {
		layerNorms[i] = NewLayerNormalization(hiddenDim)
	}

	// Initialize sinusoidal positional encoding (max 512 positions)
	maxPositions := 512
	positionalEncoding := make([][]float64, maxPositions)
	for pos := 0; pos < maxPositions; pos++ {
		positionalEncoding[pos] = make([]float64, embeddingDim)
		for i := 0; i < embeddingDim; i++ {
			if i%2 == 0 {
				// sin for even dimensions
				positionalEncoding[pos][i] = math.Sin(float64(pos) / math.Pow(10000.0, float64(i)/float64(embeddingDim)))
			} else {
				// cos for odd dimensions
				positionalEncoding[pos][i] = math.Cos(float64(pos) / math.Pow(10000.0, float64(i-1)/float64(embeddingDim)))
			}
		}
	}

	// MLP Output Head: hiddenDim -> hiddenDim -> vocabSize
	outputHidden := make([][]float64, hiddenDim)
	outputHiddenMomentum := make([][]float64, hiddenDim)
	outputHiddenBias := make([]float64, hiddenDim)
	outputHiddenBiasMomentum := make([]float64, hiddenDim)
	hiddenScale := math.Sqrt(2.0 / float64(hiddenDim)) // He initialization for ReLU
	for i := 0; i < hiddenDim; i++ {
		outputHidden[i] = make([]float64, hiddenDim)
		outputHiddenMomentum[i] = make([]float64, hiddenDim)
		for j := 0; j < hiddenDim; j++ {
			outputHidden[i][j] = (math.Sin(float64(i*11+j*17))*43758.5453 - math.Floor(math.Sin(float64(i*11+j*17))*43758.5453)) * 2.0 * hiddenScale - hiddenScale
		}
		outputHiddenBias[i] = 0.0
	}

	// Output projection: hiddenDim -> vocabSize
	outputProjection := make([][]float64, hiddenDim)
	outputMomentum := make([][]float64, hiddenDim)
	outputBias := make([]float64, vocabSize)
	outputBiasMomentum := make([]float64, vocabSize)
	scale := math.Sqrt(6.0 / float64(hiddenDim+vocabSize))
	for i := 0; i < hiddenDim; i++ {
		outputProjection[i] = make([]float64, vocabSize)
		outputMomentum[i] = make([]float64, vocabSize)
		for j := 0; j < vocabSize; j++ {
			outputProjection[i][j] = (math.Sin(float64(i*7+j*13))*43758.5453 - math.Floor(math.Sin(float64(i*7+j*13))*43758.5453)) * 2.0 * scale - scale
		}
	}

	// Context attention query (learnable)
	contextQuery := make([]float64, hiddenDim)
	contextQueryMomentum := make([]float64, hiddenDim)
	queryScale := 1.0 / math.Sqrt(float64(hiddenDim))
	for i := 0; i < hiddenDim; i++ {
		contextQuery[i] = (math.Sin(float64(i*19))*43758.5453 - math.Floor(math.Sin(float64(i*19))*43758.5453)) * 2.0 * queryScale - queryScale
	}

	return &ConversationGNN{
		VocabSize:                vocabSize,
		EmbeddingDim:             embeddingDim,
		HiddenDim:                hiddenDim,
		NumLayers:                numLayers,
		NumHeads:                 numHeads,
		TokenEmbedding:           tokenEmbedding,
		PositionalEncoding:       positionalEncoding,
		QuantumEmbedding:         quantumEmbedding,
		MessageLayers:            messageLayers,
		AttentionLayers:          attentionLayers,
		LayerNorms:               layerNorms,
		OutputHidden:             outputHidden,
		OutputHiddenBias:         outputHiddenBias,
		OutputProjection:         outputProjection,
		OutputBias:               outputBias,
		ContextQuery:             contextQuery,
		OutputHiddenMomentum:     outputHiddenMomentum,
		OutputHiddenBiasMomentum: outputHiddenBiasMomentum,
		OutputMomentum:           outputMomentum,
		OutputBiasMomentum:       outputBiasMomentum,
		ContextQueryMomentum:     contextQueryMomentum,
		Momentum:                 0.9,
	}
}

// Forward processes a conversation graph and returns hidden states for each token
func (cgnn *ConversationGNN) Forward(convGraph *graph.ConversationGraph) ([][]float64, error) {
	numTokens := convGraph.NumTokens
	if numTokens == 0 {
		return nil, fmt.Errorf("empty conversation graph")
	}

	// 1. Token embedding lookup with positional encoding
	tokenEmbeddings := make([][]float64, numTokens)
	for i := 0; i < numTokens; i++ {
		tokenID := convGraph.Tokens[i].ID
		if emb, exists := cgnn.TokenEmbedding[tokenID]; exists {
			tokenEmbeddings[i] = make([]float64, len(emb))
			copy(tokenEmbeddings[i], emb)
		} else {
			// Unknown token - use zero embedding
			tokenEmbeddings[i] = make([]float64, cgnn.EmbeddingDim)
		}

		// Add positional encoding (critical for sequence understanding)
		if i < len(cgnn.PositionalEncoding) {
			for j := 0; j < cgnn.EmbeddingDim; j++ {
				tokenEmbeddings[i][j] += cgnn.PositionalEncoding[i][j]
			}
		}
	}

	// 2. Quantum embedding transformation
	hiddenStates := make([][]float64, numTokens)
	for i := 0; i < numTokens; i++ {
		embedded, err := cgnn.forwardQuantumEmbedding(tokenEmbeddings[i])
		if err != nil {
			return nil, fmt.Errorf("quantum embedding failed: %w", err)
		}
		hiddenStates[i] = embedded
	}

	// 3. Message passing layers with attention
	adjacency := convGraph.GetAdjacencyList()

	for layer := 0; layer < cgnn.NumLayers; layer++ {
		// Message passing
		newStates, err := cgnn.messagePass(hiddenStates, adjacency, layer)
		if err != nil {
			return nil, fmt.Errorf("message passing failed at layer %d: %w", layer, err)
		}

		// Multi-head self-attention (query = key = value)
		var attentionOut [][]float64

		// Check if fast attention is available
		if cgnn.MessageLayers[layer].fastAttention != nil {
			attentionOut, err = cgnn.MessageLayers[layer].fastAttention.Forward(newStates, newStates, newStates)
		} else if cgnn.AttentionLayers[layer] != nil {
			attentionOut, err = cgnn.AttentionLayers[layer].Forward(newStates, newStates, newStates)
		} else {
			// Fallback: just use newStates
			attentionOut = newStates
			err = nil
		}

		if err != nil {
			return nil, fmt.Errorf("attention failed at layer %d: %w", layer, err)
		}

		// Residual connection
		for i := 0; i < numTokens; i++ {
			for j := 0; j < cgnn.HiddenDim; j++ {
				attentionOut[i][j] += newStates[i][j]
			}
		}

		// Layer normalization
		hiddenStates = cgnn.LayerNorms[layer].Normalize(attentionOut)
	}

	return hiddenStates, nil
}

// messagePass performs quantum message passing
func (cgnn *ConversationGNN) messagePass(hiddenStates [][]float64, adjacency [][]int, layer int) ([][]float64, error) {
	numNodes := len(hiddenStates)
	newStates := make([][]float64, numNodes)

	for i := 0; i < numNodes; i++ {
		neighbors := adjacency[i]
		if len(neighbors) == 0 {
			// No neighbors - just pass through
			newStates[i] = hiddenStates[i]
			continue
		}

		// Aggregate messages from neighbors
		messages := make([][]float64, len(neighbors))
		for j, neighborIdx := range neighbors {
			if neighborIdx >= numNodes {
				continue
			}
			msg, err := cgnn.MessageLayers[layer].forwardMessageVQC(hiddenStates[neighborIdx])
			if err != nil {
				return nil, err
			}
			messages[j] = msg
		}

		// Quantum aggregation
		aggregated := quantumAggregate(messages, cgnn.HiddenDim)

		// Update node state
		combined := append(hiddenStates[i], aggregated...)
		updated, err := cgnn.MessageLayers[layer].forwardUpdateVQC(combined)
		if err != nil {
			return nil, err
		}

		newStates[i] = updated
	}

	return newStates, nil
}

// PredictNextToken predicts the next token given conversation context
func (cgnn *ConversationGNN) PredictNextToken(convGraph *graph.ConversationGraph) (map[int]float64, error) {
	// Forward pass
	hiddenStates, err := cgnn.Forward(convGraph)
	if err != nil {
		return nil, err
	}

	// Context attention pooling: attend over all hidden states, not just last
	// Compute attention weights using learnable query
	attentionWeights := make([]float64, len(hiddenStates))
	attentionSum := 0.0
	scale := 1.0 / math.Sqrt(float64(cgnn.HiddenDim))

	for i, hidden := range hiddenStates {
		// Dot product attention with learnable query
		score := 0.0
		for j := 0; j < cgnn.HiddenDim; j++ {
			score += cgnn.ContextQuery[j] * hidden[j]
		}
		score *= scale
		attentionWeights[i] = math.Exp(score)
		attentionSum += attentionWeights[i]
	}

	// Normalize attention weights
	for i := range attentionWeights {
		attentionWeights[i] /= attentionSum
	}

	// Compute weighted sum of hidden states (context vector)
	contextVector := make([]float64, cgnn.HiddenDim)
	for i, hidden := range hiddenStates {
		for j := 0; j < cgnn.HiddenDim; j++ {
			contextVector[j] += attentionWeights[i] * hidden[j]
		}
	}

	// Also include last token for direct autoregressive signal
	lastHidden := hiddenStates[len(hiddenStates)-1]
	for j := 0; j < cgnn.HiddenDim; j++ {
		contextVector[j] = 0.7*contextVector[j] + 0.3*lastHidden[j] // Blend context and last token
	}

	// MLP Output Head: context -> hidden -> vocab
	// Layer 1: Linear + ReLU
	mlpHidden := make([]float64, cgnn.HiddenDim)
	for i := 0; i < cgnn.HiddenDim; i++ {
		sum := cgnn.OutputHiddenBias[i]
		for j := 0; j < cgnn.HiddenDim; j++ {
			sum += contextVector[j] * cgnn.OutputHidden[j][i]
		}
		// ReLU activation
		if sum > 0 {
			mlpHidden[i] = sum
		} else {
			mlpHidden[i] = 0.0
		}
	}

	// Layer 2: Linear projection to vocabulary
	logits := make([]float64, cgnn.VocabSize)
	for i := 0; i < cgnn.VocabSize; i++ {
		logits[i] = cgnn.OutputBias[i]
		for j := 0; j < cgnn.HiddenDim; j++ {
			logits[i] += mlpHidden[j] * cgnn.OutputProjection[j][i]
		}
	}

	// Softmax
	probabilities := softmax(logits)

	// Convert to map
	result := make(map[int]float64)
	for i, prob := range probabilities {
		result[i] = prob
	}

	return result, nil
}

// GenerateResponse generates a response given a conversation context
func (cgnn *ConversationGNN) GenerateResponse(context *graph.ConversationGraph, maxLength int, temperature float64) (string, error) {
	vocab := context.Vocabulary
	generatedTokenIDs := make([]int, 0, maxLength)

	// Create working graph starting with context
	workingGraph := graph.NewConversationGraph(vocab, context.MaxSeqLength)

	// Copy context tokens
	for i := 0; i < context.NumTokens; i++ {
		workingGraph.AddTokenFromText(context.Tokens[i].Text, i)
	}

	// Copy edges
	workingGraph.Edges = make([]graph.Edge, len(context.Edges))
	copy(workingGraph.Edges, context.Edges)
	workingGraph.Adjacency = make([][]int, workingGraph.MaxSeqLength)
	for i := range workingGraph.Adjacency {
		if i < len(context.Adjacency) && context.Adjacency[i] != nil {
			workingGraph.Adjacency[i] = make([]int, len(context.Adjacency[i]))
			copy(workingGraph.Adjacency[i], context.Adjacency[i])
		}
	}

	// Generate tokens
	for step := 0; step < maxLength; step++ {
		// Predict next token
		probs, err := cgnn.PredictNextToken(workingGraph)
		if err != nil {
			return "", err
		}

		// Sample from distribution with temperature
		tokenID := sampleFromDistribution(probs, temperature)

		// Check for end token
		if vocab.GetToken(tokenID) == "[END]" {
			break
		}

		generatedTokenIDs = append(generatedTokenIDs, tokenID)

		// Add token to working graph
		tokenText := vocab.GetToken(tokenID)
		if err := workingGraph.AddTokenFromText(tokenText, workingGraph.NumTokens); err != nil {
			break
		}

		// Add sequential edge from last token
		if workingGraph.NumTokens > 1 {
			workingGraph.AddEdge(workingGraph.NumTokens-2, workingGraph.NumTokens-1, graph.EdgeSequential, 1.0)
		}
	}

	// Convert token IDs to text
	var words []string
	for _, tokenID := range generatedTokenIDs {
		words = append(words, vocab.GetToken(tokenID))
	}

	return fmt.Sprintf("%s", joinWords(words)), nil
}

// Helper functions

func quantumAggregate(messages [][]float64, hiddenDim int) []float64 {
	if len(messages) == 0 {
		return make([]float64, hiddenDim)
	}

	dim := len(messages[0])
	aggregated := make([]float64, dim)

	// Quantum superposition
	for i := 0; i < dim; i++ {
		realPart := 0.0
		imagPart := 0.0

		for j, msg := range messages {
			phase := 2.0 * math.Pi * float64(j) / float64(len(messages))
			weight := 1.0 / math.Sqrt(float64(len(messages)))

			realPart += msg[i] * math.Cos(phase) * weight
			imagPart += msg[i] * math.Sin(phase) * weight
		}

		aggregated[i] = math.Sqrt(realPart*realPart + imagPart*imagPart)
	}

	return aggregated
}

func softmax(logits []float64) []float64 {
	maxLogit := logits[0]
	for _, l := range logits {
		if l > maxLogit {
			maxLogit = l
		}
	}

	expSum := 0.0
	expLogits := make([]float64, len(logits))
	for i, l := range logits {
		expLogits[i] = math.Exp(l - maxLogit) // Subtract max for numerical stability
		expSum += expLogits[i]
	}

	probs := make([]float64, len(logits))
	for i := range probs {
		probs[i] = expLogits[i] / expSum
	}

	return probs
}

func sampleFromDistribution(probs map[int]float64, temperature float64) int {
	// Temperature scaling
	if temperature != 1.0 {
		sum := 0.0
		scaledProbs := make(map[int]float64)
		for id, prob := range probs {
			scaled := math.Pow(prob, 1.0/temperature)
			scaledProbs[id] = scaled
			sum += scaled
		}
		// Normalize
		for id := range scaledProbs {
			scaledProbs[id] /= sum
		}
		probs = scaledProbs
	}

	// Top-p (nucleus) sampling - sample from tokens whose cumulative prob exceeds p
	topP := 0.9 // Use top 90% of probability mass

	// Sort by probability
	type tokenProb struct {
		id   int
		prob float64
	}
	sorted := make([]tokenProb, 0, len(probs))
	for id, prob := range probs {
		sorted = append(sorted, tokenProb{id, prob})
	}
	// Sort descending by probability
	for i := 0; i < len(sorted)-1; i++ {
		for j := i + 1; j < len(sorted); j++ {
			if sorted[j].prob > sorted[i].prob {
				sorted[i], sorted[j] = sorted[j], sorted[i]
			}
		}
	}

	// Find cutoff for nucleus
	cumProb := 0.0
	cutoffIdx := 0
	for i, tp := range sorted {
		cumProb += tp.prob
		cutoffIdx = i
		if cumProb >= topP {
			break
		}
	}

	// Renormalize within nucleus
	nucleusSum := 0.0
	for i := 0; i <= cutoffIdx; i++ {
		nucleusSum += sorted[i].prob
	}

	// Sample from nucleus using pseudo-random (based on current time nanoseconds)
	randVal := float64(time.Now().UnixNano()%10000) / 10000.0
	cumulative := 0.0
	for i := 0; i <= cutoffIdx; i++ {
		cumulative += sorted[i].prob / nucleusSum
		if randVal <= cumulative {
			return sorted[i].id
		}
	}

	// Fallback to top token
	return sorted[0].id
}

func joinWords(words []string) string {
	result := ""
	for i, word := range words {
		if i > 0 && word != "." && word != "," && word != "?" && word != "!" {
			result += " "
		}
		result += word
	}
	return result
}

// forwardQuantumEmbedding handles both PooledVQCLayer and ParallelVQCLayer
func (cgnn *ConversationGNN) forwardQuantumEmbedding(input []float64) ([]float64, error) {
	if fast, ok := cgnn.QuantumEmbedding.(*quantum.FastPooledVQCLayer); ok {
		return fast.Forward(input)
	} else if pooled, ok := cgnn.QuantumEmbedding.(*quantum.PooledVQCLayer); ok {
		return pooled.Forward(input)
	} else if parallel, ok := cgnn.QuantumEmbedding.(*quantum.ParallelVQCLayer); ok {
		return parallel.Forward(input)
	}
	return nil, fmt.Errorf("unsupported quantum embedding type")
}
