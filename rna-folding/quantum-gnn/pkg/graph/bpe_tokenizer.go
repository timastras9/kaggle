// pkg/graph/bpe_tokenizer.go
// Byte-Pair Encoding tokenizer for better subword representation
package graph

import (
	"sort"
	"strings"
	"unicode"
)

// BPETokenizer implements Byte-Pair Encoding for subword tokenization
type BPETokenizer struct {
	Vocab       map[string]int    // Token -> ID
	InverseVocab map[int]string   // ID -> Token
	Merges      []Merge           // BPE merge operations
	SpecialTokens map[string]int  // Special tokens
}

// Merge represents a BPE merge operation
type Merge struct {
	Pair  [2]string
	Token string
	Freq  int
}

// Special token constants
const (
	PAD_TOKEN   = "[PAD]"
	UNK_TOKEN   = "[UNK]"
	START_TOKEN = "[START]"
	END_TOKEN   = "[END]"
	SEP_TOKEN   = "[SEP]"
)

// NewBPETokenizer creates a new BPE tokenizer
func NewBPETokenizer(vocabSize int) *BPETokenizer {
	tokenizer := &BPETokenizer{
		Vocab:        make(map[string]int),
		InverseVocab: make(map[int]string),
		Merges:       make([]Merge, 0),
		SpecialTokens: make(map[string]int),
	}

	// Add special tokens first
	specialTokens := []string{PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN, SEP_TOKEN}
	for i, token := range specialTokens {
		tokenizer.Vocab[token] = i
		tokenizer.InverseVocab[i] = token
		tokenizer.SpecialTokens[token] = i
	}

	return tokenizer
}

// Train learns BPE vocabulary from corpus with accurate frequency pairing
func (bpe *BPETokenizer) Train(corpus []string, vocabSize int) {
	// Build word-level corpus with frequencies
	wordFreqs := make(map[string]int)
	for _, text := range corpus {
		words := PreTokenize(text)
		for _, word := range words {
			wordFreqs[word+"</w>"]++
		}
	}

	// Sort words by frequency (descending) for better cache efficiency
	type wordFreqPair struct {
		word string
		freq int
	}
	sortedWords := make([]wordFreqPair, 0, len(wordFreqs))
	for word, freq := range wordFreqs {
		sortedWords = append(sortedWords, wordFreqPair{word, freq})
	}
	sort.Slice(sortedWords, func(i, j int) bool {
		return sortedWords[i].freq > sortedWords[j].freq
	})

	// Convert words to character-level tokens (process by frequency order)
	wordTokens := make(map[string][]string)
	for _, wp := range sortedWords {
		chars := strings.Split(wp.word, "")
		wordTokens[wp.word] = chars

		// Add characters to vocab
		for _, char := range chars {
			if _, exists := bpe.Vocab[char]; !exists && !isSpecialToken(char) {
				id := len(bpe.Vocab)
				bpe.Vocab[char] = id
				bpe.InverseVocab[id] = char
			}
		}
	}

	// Iteratively merge most frequent pairs
	currentVocabSize := len(bpe.Vocab)
	for currentVocabSize < vocabSize {
		// Count all pair frequencies in current corpus representation
		pairFreqs := make(map[[2]string]int)

		for word, tokens := range wordTokens {
			wordFreq := wordFreqs[word]
			for i := 0; i < len(tokens)-1; i++ {
				pair := [2]string{tokens[i], tokens[i+1]}
				pairFreqs[pair] += wordFreq
			}
		}

		if len(pairFreqs) == 0 {
			break
		}

		// Find most frequent pair
		var maxPair [2]string
		maxFreq := 0
		for pair, freq := range pairFreqs {
			if freq > maxFreq {
				maxPair = pair
				maxFreq = freq
			}
		}

		if maxFreq < 2 { // Stop if no pair appears more than once
			break
		}

		// Create new merged token
		newToken := maxPair[0] + maxPair[1]

		// Add to vocabulary
		if _, exists := bpe.Vocab[newToken]; !exists {
			id := len(bpe.Vocab)
			bpe.Vocab[newToken] = id
			bpe.InverseVocab[id] = newToken

			bpe.Merges = append(bpe.Merges, Merge{
				Pair:  maxPair,
				Token: newToken,
				Freq:  maxFreq,
			})

			currentVocabSize++
		} else {
			// Token already exists, just record the merge
			bpe.Merges = append(bpe.Merges, Merge{
				Pair:  maxPair,
				Token: newToken,
				Freq:  maxFreq,
			})
		}

		// Update word representations by applying the merge
		for word, tokens := range wordTokens {
			newTokens := make([]string, 0, len(tokens))
			i := 0
			for i < len(tokens) {
				// Check if we can merge at this position
				if i < len(tokens)-1 && tokens[i] == maxPair[0] && tokens[i+1] == maxPair[1] {
					newTokens = append(newTokens, newToken)
					i += 2
				} else {
					newTokens = append(newTokens, tokens[i])
					i++
				}
			}
			wordTokens[word] = newTokens
		}
	}

	// Sort merges by frequency for better compression
	sort.Slice(bpe.Merges, func(i, j int) bool {
		return bpe.Merges[i].Freq > bpe.Merges[j].Freq
	})
}

// Encode converts text to token IDs
func (bpe *BPETokenizer) Encode(text string) []int {
	words := PreTokenize(text)
	tokens := make([]int, 0)

	// Add START token
	tokens = append(tokens, bpe.SpecialTokens[START_TOKEN])

	for _, word := range words {
		// Convert word to subword tokens using BPE
		subwords := bpe.tokenizeWord(word + "</w>")
		for _, subword := range subwords {
			if id, exists := bpe.Vocab[subword]; exists {
				tokens = append(tokens, id)
			} else {
				// Unknown token
				tokens = append(tokens, bpe.SpecialTokens[UNK_TOKEN])
			}
		}
	}

	// Add END token
	tokens = append(tokens, bpe.SpecialTokens[END_TOKEN])

	return tokens
}

// tokenizeWord applies BPE merges to a word
func (bpe *BPETokenizer) tokenizeWord(word string) []string {
	// Start with character-level
	tokens := strings.Split(word, "")

	// Apply merges
	for _, merge := range bpe.Merges {
		newTokens := make([]string, 0)
		i := 0
		for i < len(tokens) {
			// Check if we can merge
			if i < len(tokens)-1 && tokens[i] == merge.Pair[0] && tokens[i+1] == merge.Pair[1] {
				newTokens = append(newTokens, merge.Token)
				i += 2
			} else {
				newTokens = append(newTokens, tokens[i])
				i++
			}
		}
		tokens = newTokens
	}

	return tokens
}

// Decode converts token IDs back to text
func (bpe *BPETokenizer) Decode(ids []int) string {
	tokens := make([]string, 0)

	for _, id := range ids {
		if token, exists := bpe.InverseVocab[id]; exists {
			// Skip special tokens in output
			if !isSpecialToken(token) {
				// Remove end-of-word markers
				token = strings.ReplaceAll(token, "</w>", " ")
				tokens = append(tokens, token)
			}
		}
	}

	// Join and clean up
	text := strings.Join(tokens, "")
	text = strings.TrimSpace(text)

	return text
}

// PreTokenize splits text into words (pre-tokenization)
func PreTokenize(text string) []string {
	// Normalize: lowercase and handle punctuation
	text = strings.ToLower(text)

	// Separate punctuation
	for _, punct := range []string{".", ",", "!", "?", ";", ":", "'", "\"", "(", ")", "[", "]"} {
		text = strings.ReplaceAll(text, punct, " "+punct+" ")
	}

	// Split on whitespace and filter empty
	words := strings.Fields(text)
	filtered := make([]string, 0)
	for _, word := range words {
		if len(word) > 0 {
			filtered = append(filtered, word)
		}
	}

	return filtered
}

// isSpecialToken checks if a token is special
func isSpecialToken(token string) bool {
	return token == PAD_TOKEN || token == UNK_TOKEN ||
	       token == START_TOKEN || token == END_TOKEN ||
	       token == SEP_TOKEN
}

// GetVocabSize returns the vocabulary size
func (bpe *BPETokenizer) GetVocabSize() int {
	return len(bpe.Vocab)
}

// TokenizeWithBPE is a wrapper for backward compatibility
func TokenizeWithBPE(text string, tokenizer *BPETokenizer) []string {
	ids := tokenizer.Encode(text)
	tokens := make([]string, len(ids))
	for i, id := range ids {
		if token, exists := tokenizer.InverseVocab[id]; exists {
			tokens[i] = token
		} else {
			tokens[i] = UNK_TOKEN
		}
	}
	return tokens
}

// Helper: Check if character is punctuation
func isPunctuation(r rune) bool {
	return unicode.IsPunct(r) || unicode.IsSymbol(r)
}
