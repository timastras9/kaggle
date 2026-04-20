// cmd/train-lstm/main.go
// LSTM-based sequence model training for Linux command dialogs
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"strings"
	"time"

	"quantum-generative-gnn/pkg/embeddings"
	"quantum-generative-gnn/pkg/lstm"
)

// Dialog represents a single conversation turn
type Dialog struct {
	User      string `json:"user"`
	Assistant string `json:"assistant"`
}

func main() {
	// Parse flags
	epochs := flag.Int("epochs", 100, "Number of training epochs")
	lr := flag.Float64("lr", 0.01, "Learning rate")
	dataPath := flag.String("data", "data/linux_cmd_dialogs.json", "Path to dialog data")
	glovePath := flag.String("glove", "data/embeddings/glove.6B.100d.txt", "Path to GloVe embeddings")
	vocabSize := flag.Int("vocab", 500, "BPE vocabulary size")
	hiddenDim := flag.Int("hidden", 256, "LSTM hidden dimension")
	numLayers := flag.Int("layers", 2, "Number of LSTM layers")
	maxLen := flag.Int("maxlen", 30, "Maximum generation length")
	decay := flag.Bool("decay", false, "Use linear learning rate decay")
	version := flag.Int("version", 1, "Training version number for log file")
	flag.Parse()

	fmt.Println("╔═══════════════════════════════════════════╗")
	fmt.Println("║  LSTM Sequence Model Training             ║")
	fmt.Println("╚═══════════════════════════════════════════╝")
	fmt.Println()

	fmt.Printf("🔄 Epochs: %d\n", *epochs)
	fmt.Printf("📈 Learning Rate: %.4f\n", *lr)
	fmt.Printf("📁 Data: %s\n", *dataPath)
	fmt.Printf("🧠 Hidden Dim: %d\n", *hiddenDim)
	fmt.Printf("📚 Layers: %d\n", *numLayers)
	if *decay {
		fmt.Printf("📉 Using Linear Decay (%.4f -> %.5f)\n", *lr, *lr*0.1)
	}
	fmt.Println()

	// Load dialog data
	fmt.Printf("📦 Loading dialogs from %s...\n", *dataPath)
	data, err := os.ReadFile(*dataPath)
	if err != nil {
		log.Fatalf("Failed to load data: %v", err)
	}

	var dialogs []Dialog
	if err := json.Unmarshal(data, &dialogs); err != nil {
		log.Fatalf("Failed to parse JSON: %v", err)
	}
	fmt.Printf("✅ Loaded %d dialog pairs\n", len(dialogs))

	// Build word-level vocabulary (simpler, better for small datasets)
	fmt.Println("📝 Building word-level vocabulary...")
	wordToID := make(map[string]int)
	idToWord := make(map[int]string)

	// Add special tokens
	specialTokens := []string{"<PAD>", "<UNK>", "<START>", "<END>"}
	for i, tok := range specialTokens {
		wordToID[tok] = i
		idToWord[i] = tok
	}
	nextID := len(specialTokens)

	// Build vocabulary from all words
	wordFreq := make(map[string]int)
	for _, d := range dialogs {
		for _, word := range strings.Fields(strings.ToLower(d.User)) {
			wordFreq[word]++
		}
		for _, word := range strings.Fields(strings.ToLower(d.Assistant)) {
			wordFreq[word]++
		}
	}

	// Add words to vocab (up to vocabSize)
	for word := range wordFreq {
		if nextID < *vocabSize {
			wordToID[word] = nextID
			idToWord[nextID] = word
			nextID++
		}
	}
	actualVocabSize := nextID
	fmt.Printf("✅ Word vocabulary built: %d tokens\n", actualVocabSize)

	// Load GloVe embeddings
	fmt.Printf("📚 Loading GloVe embeddings from %s...\n", *glovePath)
	gloveEmbed, err := embeddings.LoadGloVe(*glovePath, 0) // 0 = load all
	if err != nil {
		log.Fatalf("Failed to load GloVe: %v", err)
	}
	embeddingDim := gloveEmbed.Dimension
	fmt.Printf("✅ GloVe dimension: %d\n", embeddingDim)

	// Create LSTM model
	fmt.Println("🧠 Initializing LSTM model...")
	model := lstm.NewSequenceLSTM(actualVocabSize, embeddingDim, *hiddenDim, *numLayers)

	// Initialize embeddings from GloVe
	fmt.Println("🔄 Initializing embeddings from GloVe...")
	initialized := 0
	for word, id := range wordToID {
		if vec := gloveEmbed.GetVector(word); vec != nil {
			copy(model.Embeddings[id], vec)
			initialized++
		}
	}
	coverage := float64(initialized) / float64(actualVocabSize) * 100
	fmt.Printf("✅ Initialized %d/%d tokens from GloVe (%.1f%% coverage)\n", initialized, actualVocabSize, coverage)

	// Prepare training data with word-level tokenization
	fmt.Println("🔨 Tokenizing dialog pairs...")
	type TokenizedPair struct {
		InputIDs  []int
		TargetIDs []int
	}
	tokenizedPairs := make([]TokenizedPair, 0, len(dialogs))

	unkID := wordToID["<UNK>"]
	startID := wordToID["<START>"]
	endID := wordToID["<END>"]

	for _, d := range dialogs {
		// Tokenize user input
		inputWords := strings.Fields(strings.ToLower(d.User))
		inputIDs := []int{startID}
		for _, word := range inputWords {
			if id, ok := wordToID[word]; ok {
				inputIDs = append(inputIDs, id)
			} else {
				inputIDs = append(inputIDs, unkID)
			}
		}
		inputIDs = append(inputIDs, endID)

		// Tokenize assistant response
		targetWords := strings.Fields(strings.ToLower(d.Assistant))
		targetIDs := []int{startID}
		for _, word := range targetWords {
			if id, ok := wordToID[word]; ok {
				targetIDs = append(targetIDs, id)
			} else {
				targetIDs = append(targetIDs, unkID)
			}
		}
		targetIDs = append(targetIDs, endID)

		if len(inputIDs) > 2 && len(targetIDs) > 2 {
			tokenizedPairs = append(tokenizedPairs, TokenizedPair{
				InputIDs:  inputIDs,
				TargetIDs: targetIDs,
			})
		}
	}
	fmt.Printf("✅ Tokenized %d pairs\n", len(tokenizedPairs))

	// Open log file
	logFileName := fmt.Sprintf("training%d.log", *version)
	logFile, err := os.Create(logFileName)
	if err != nil {
		log.Fatalf("Failed to create log file: %v", err)
	}
	defer logFile.Close()

	// Write header to log
	header := fmt.Sprintf("LSTM Training Log v%d\nStarted: %s\nEpochs: %d, LR: %.4f, Hidden: %d, Layers: %d\nData: %s (%d pairs)\nVocab Size: %d\n\n",
		*version, time.Now().Format(time.RFC3339), *epochs, *lr, *hiddenDim, *numLayers, *dataPath, len(tokenizedPairs), actualVocabSize)
	logFile.WriteString(header)
	fmt.Print(header)

	// Training loop with adaptive hyperparameters
	fmt.Println("🚀 Starting training with adaptive hyperparameters...")
	fmt.Println()

	bestLoss := math.MaxFloat64
	currentLR := *lr
	prevLoss := math.MaxFloat64
	stagnantCount := 0
	improvementThreshold := 0.001 // Minimum improvement to consider progress
	logFrequency := 5             // Log every N epochs (throttled)

	for epoch := 0; epoch < *epochs; epoch++ {
		epochLoss := 0.0
		numSamples := 0

		// Train on each dialog pair
		for _, pair := range tokenizedPairs {
			loss := model.TrainStep(pair.InputIDs, pair.TargetIDs, currentLR)
			if !math.IsNaN(loss) && !math.IsInf(loss, 0) {
				epochLoss += loss
				numSamples++
			}
		}

		avgLoss := epochLoss / float64(numSamples)

		// === ADAPTIVE HYPERPARAMETER TUNING ===
		// Check improvement
		improvement := prevLoss - avgLoss
		relativeImprovement := improvement / prevLoss

		if avgLoss < bestLoss {
			bestLoss = avgLoss
			stagnantCount = 0
		} else {
			stagnantCount++
		}

		// Adaptive LR adjustment based on loss behavior
		if relativeImprovement < improvementThreshold {
			// Loss is stagnating, reduce LR
			currentLR *= 0.8
			if currentLR < *lr*0.001 {
				currentLR = *lr * 0.001 // Floor at 0.1% of initial
			}
		} else if relativeImprovement > 0.05 {
			// Good progress, slightly increase LR
			currentLR *= 1.05
			if currentLR > *lr*2.0 {
				currentLR = *lr * 2.0 // Cap at 2x initial
			}
		}

		// Early stopping if stuck for too long
		if stagnantCount > 20 {
			fmt.Printf("\n⚠️  Early stopping: No improvement for %d epochs\n", stagnantCount)
			logFile.WriteString(fmt.Sprintf("\nEarly stopping at epoch %d\n", epoch))
			break
		}

		prevLoss = avgLoss

		// Throttled logging (only every N epochs or significant events)
		if epoch%logFrequency == 0 || epoch == *epochs-1 || stagnantCount == 0 {
			logLine := fmt.Sprintf("Epoch %3d/%d: Loss = %.4f (Best: %.4f) LR = %.6f [Imp: %.4f%%]\n",
				epoch, *epochs, avgLoss, bestLoss, currentLR, relativeImprovement*100)
			fmt.Print(logLine)
			logFile.WriteString(logLine)
		}

		// Generate sample every 20 epochs (throttled)
		if epoch%20 == 0 && epoch > 0 {
			fmt.Println("\n   [Test Generation]")
			logFile.WriteString("\n   [Test Generation]\n")

			testPrompt := "what is ls?"
			testWords := strings.Fields(strings.ToLower(testPrompt))
			testIDs := []int{startID}
			for _, word := range testWords {
				if id, ok := wordToID[word]; ok {
					testIDs = append(testIDs, id)
				} else {
					testIDs = append(testIDs, unkID)
				}
			}
			testIDs = append(testIDs, endID)

			if len(testIDs) > 2 {
				outputIDs := model.Generate(testIDs, *maxLen)
				outputTokens := make([]string, 0, len(outputIDs))
				for _, id := range outputIDs {
					if word, ok := idToWord[id]; ok && word != "<START>" && word != "<END>" && word != "<PAD>" {
						outputTokens = append(outputTokens, word)
					}
				}
				response := strings.Join(outputTokens, " ")

				genLine := fmt.Sprintf("   Q: %s\n   A: %s\n\n", testPrompt, response)
				fmt.Print(genLine)
				logFile.WriteString(genLine)
			}
		}
	}

	// Final summary
	summary := fmt.Sprintf("\n✅ Training complete!\nFinal Loss: %.4f\nBest Loss: %.4f\nLog saved to: %s\n",
		bestLoss, bestLoss, logFileName)
	fmt.Print(summary)
	logFile.WriteString(summary)
}
