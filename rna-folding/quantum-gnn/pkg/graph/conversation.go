// pkg/graph/conversation.go
// Conversation graph structures for quantum GNN
package graph

import (
	"fmt"
	"strings"
)

// TokenType represents different types of tokens in conversation
type TokenType int

const (
	TokenWord TokenType = iota
	TokenPunctuation
	TokenSpecial // [START], [END], [PAD], [UNK]
	TokenNumber
)

// Token represents a single token in a conversation
type Token struct {
	ID       int
	Text     string
	Type     TokenType
	Position int       // Position in sequence
	Features []float64 // Embedding features
}

// ConversationGraph represents a conversation as a graph
// Tokens are nodes, edges represent relationships (sequential, semantic, attention)
type ConversationGraph struct {
	Tokens       []*Token
	Edges        []Edge
	Adjacency    [][]int     // Adjacency list
	NumTokens    int
	MaxSeqLength int
	Vocabulary   *Vocabulary
}

// Edge represents connection between tokens
type Edge struct {
	From   int
	To     int
	Type   EdgeType
	Weight float64
}

// EdgeType defines relationship between tokens
type EdgeType int

const (
	EdgeSequential EdgeType = iota // Sequential connection (next word)
	EdgeAttention                   // Learned attention connection
	EdgeSemantic                    // Semantic similarity
	EdgeDependency                  // Grammatical dependency
)

// Vocabulary manages token-to-ID mapping
type Vocabulary struct {
	TokenToID map[string]int
	IDToToken map[int]string
	NextID    int
}

// NewVocabulary creates a new vocabulary with special tokens
func NewVocabulary() *Vocabulary {
	vocab := &Vocabulary{
		TokenToID: make(map[string]int),
		IDToToken: make(map[int]string),
		NextID:    0,
	}

	// Add special tokens
	vocab.AddToken("[PAD]")
	vocab.AddToken("[UNK]")
	vocab.AddToken("[START]")
	vocab.AddToken("[END]")
	vocab.AddToken("[SEP]") // Separator between turns

	return vocab
}

// AddToken adds a token to vocabulary
func (v *Vocabulary) AddToken(token string) int {
	if id, exists := v.TokenToID[token]; exists {
		return id
	}

	id := v.NextID
	v.TokenToID[token] = id
	v.IDToToken[id] = token
	v.NextID++
	return id
}

// GetID returns ID for token, or UNK if not found
func (v *Vocabulary) GetID(token string) int {
	if id, exists := v.TokenToID[token]; exists {
		return id
	}
	return v.TokenToID["[UNK]"]
}

// GetToken returns token for ID
func (v *Vocabulary) GetToken(id int) string {
	if token, exists := v.IDToToken[id]; exists {
		return token
	}
	return "[UNK]"
}

// Size returns vocabulary size
func (v *Vocabulary) Size() int {
	return v.NextID
}

// NewConversationGraph creates a new conversation graph
func NewConversationGraph(vocab *Vocabulary, maxSeqLength int) *ConversationGraph {
	return &ConversationGraph{
		Tokens:       make([]*Token, 0),
		Edges:        make([]Edge, 0),
		Adjacency:    make([][]int, maxSeqLength),
		NumTokens:    0,
		MaxSeqLength: maxSeqLength,
		Vocabulary:   vocab,
	}
}

// Tokenize converts text to tokens (simple word-level tokenization)
// DEPRECATED: Use BPETokenizer for better subword tokenization
func Tokenize(text string) []string {
	text = strings.ToLower(text)

	// Simple split by spaces and basic punctuation
	text = strings.ReplaceAll(text, ".", " .")
	text = strings.ReplaceAll(text, ",", " ,")
	text = strings.ReplaceAll(text, "?", " ?")
	text = strings.ReplaceAll(text, "!", " !")

	words := strings.Fields(text)
	return words
}

// AddTokenFromText adds a token from text
func (cg *ConversationGraph) AddTokenFromText(text string, position int) error {
	if cg.NumTokens >= cg.MaxSeqLength {
		return fmt.Errorf("max sequence length reached")
	}

	tokenID := cg.Vocabulary.GetID(text)

	// Determine token type
	tokenType := TokenWord
	if text == "." || text == "," || text == "?" || text == "!" {
		tokenType = TokenPunctuation
	} else if strings.HasPrefix(text, "[") && strings.HasSuffix(text, "]") {
		tokenType = TokenSpecial
	}

	token := &Token{
		ID:       tokenID,
		Text:     text,
		Type:     tokenType,
		Position: position,
		Features: make([]float64, 32), // Initial embedding size
	}

	// Initialize features based on token ID (simple embedding initialization)
	for i := range token.Features {
		// Simple deterministic initialization based on token ID
		token.Features[i] = float64((tokenID*7+i*13)%100) / 100.0
	}

	cg.Tokens = append(cg.Tokens, token)
	cg.NumTokens++

	return nil
}

// AddEdge adds an edge between two tokens
func (cg *ConversationGraph) AddEdge(from, to int, edgeType EdgeType, weight float64) {
	if from >= cg.NumTokens || to >= cg.NumTokens {
		return
	}

	edge := Edge{
		From:   from,
		To:     to,
		Type:   edgeType,
		Weight: weight,
	}

	cg.Edges = append(cg.Edges, edge)

	// Update adjacency list
	if cg.Adjacency[from] == nil {
		cg.Adjacency[from] = make([]int, 0)
	}
	cg.Adjacency[from] = append(cg.Adjacency[from], to)
}

// BuildFromText creates a conversation graph from text
func (cg *ConversationGraph) BuildFromText(text string) error {
	// Tokenize
	tokens := Tokenize(text)

	// Add [START] token
	if err := cg.AddTokenFromText("[START]", 0); err != nil {
		return err
	}

	// Add tokens to vocabulary and graph
	for i, tokenText := range tokens {
		// Add token to vocabulary
		cg.Vocabulary.AddToken(tokenText)

		// Add to graph
		if err := cg.AddTokenFromText(tokenText, i+1); err != nil {
			break // Stop if max length reached
		}
	}

	// Add [END] token
	if cg.NumTokens < cg.MaxSeqLength {
		cg.AddTokenFromText("[END]", cg.NumTokens)
	}

	// Build edges
	// 1. Sequential edges (each token to next)
	for i := 0; i < cg.NumTokens-1; i++ {
		cg.AddEdge(i, i+1, EdgeSequential, 1.0)
	}

	// 2. Attention edges (each token can attend to all previous tokens)
	for i := 1; i < cg.NumTokens; i++ {
		for j := 0; j < i; j++ {
			// Add bidirectional attention edges
			weight := 1.0 / float64(i-j) // Distance-based weight
			cg.AddEdge(i, j, EdgeAttention, weight)
			cg.AddEdge(j, i, EdgeAttention, weight)
		}
	}

	return nil
}

// BuildFromTextWithBPE creates a conversation graph from text using BPE tokenization
func (cg *ConversationGraph) BuildFromTextWithBPE(text string, tokenizer *BPETokenizer) error {
	// Tokenize with BPE
	tokens := TokenizeWithBPE(text, tokenizer)

	// Add [START] token
	if err := cg.AddTokenFromText(START_TOKEN, 0); err != nil {
		return err
	}

	// Add tokens to graph (already in vocabulary via BPE)
	for i, tokenText := range tokens {
		// Skip special tokens from tokenizer output (they're already added)
		if tokenText == START_TOKEN || tokenText == END_TOKEN {
			continue
		}

		// Add to graph
		if err := cg.AddTokenFromText(tokenText, i+1); err != nil {
			break // Stop if max length reached
		}
	}

	// Add [END] token
	if cg.NumTokens < cg.MaxSeqLength {
		cg.AddTokenFromText(END_TOKEN, cg.NumTokens)
	}

	// Build edges
	// 1. Sequential edges (each token to next)
	for i := 0; i < cg.NumTokens-1; i++ {
		cg.AddEdge(i, i+1, EdgeSequential, 1.0)
	}

	// 2. Attention edges (each token can attend to all previous tokens)
	for i := 1; i < cg.NumTokens; i++ {
		for j := 0; j < i; j++ {
			// Add bidirectional attention edges
			weight := 1.0 / float64(i-j) // Distance-based weight
			cg.AddEdge(i, j, EdgeAttention, weight)
			cg.AddEdge(j, i, EdgeAttention, weight)
		}
	}

	return nil
}

// GetFeatures returns feature matrix for all tokens
func (cg *ConversationGraph) GetFeatures() [][]float64 {
	features := make([][]float64, cg.NumTokens)
	for i := 0; i < cg.NumTokens; i++ {
		features[i] = cg.Tokens[i].Features
	}
	return features
}

// GetAdjacencyList returns adjacency list
func (cg *ConversationGraph) GetAdjacencyList() [][]int {
	return cg.Adjacency[:cg.NumTokens]
}

// ToText converts graph back to text
func (cg *ConversationGraph) ToText() string {
	var words []string
	for _, token := range cg.Tokens {
		if token.Type != TokenSpecial {
			words = append(words, token.Text)
		}
	}
	return strings.Join(words, " ")
}

// DialogTurn represents one turn in a conversation
type DialogTurn struct {
	Speaker string // "user" or "assistant"
	Text    string
	Graph   *ConversationGraph
}

// Dialog represents a full conversation
type Dialog struct {
	Turns      []*DialogTurn
	Vocabulary *Vocabulary
}

// NewDialog creates a new dialog
func NewDialog(vocab *Vocabulary) *Dialog {
	return &Dialog{
		Turns:      make([]*DialogTurn, 0),
		Vocabulary: vocab,
	}
}

// AddTurn adds a turn to the dialog
func (d *Dialog) AddTurn(speaker, text string, maxSeqLength int) error {
	graph := NewConversationGraph(d.Vocabulary, maxSeqLength)
	if err := graph.BuildFromText(text); err != nil {
		return err
	}

	turn := &DialogTurn{
		Speaker: speaker,
		Text:    text,
		Graph:   graph,
	}

	d.Turns = append(d.Turns, turn)
	return nil
}

// AddTurnWithBPE adds a turn to the dialog using BPE tokenization
func (d *Dialog) AddTurnWithBPE(speaker, text string, maxSeqLength int, tokenizer *BPETokenizer) error {
	graph := NewConversationGraph(d.Vocabulary, maxSeqLength)
	if err := graph.BuildFromTextWithBPE(text, tokenizer); err != nil {
		return err
	}

	turn := &DialogTurn{
		Speaker: speaker,
		Text:    text,
		Graph:   graph,
	}

	d.Turns = append(d.Turns, turn)
	return nil
}

// GetConversationContext builds a graph representing the full conversation context
func (d *Dialog) GetConversationContext(maxTokens int) (*ConversationGraph, error) {
	contextGraph := NewConversationGraph(d.Vocabulary, maxTokens)

	// Combine all turns into one sequence
	var allText []string
	for _, turn := range d.Turns {
		allText = append(allText, turn.Text)
		allText = append(allText, "[SEP]") // Separator between turns
	}

	combinedText := strings.Join(allText, " ")
	return contextGraph, contextGraph.BuildFromText(combinedText)
}
