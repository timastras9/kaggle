// pkg/gnn/checkpoint.go
// Model checkpointing for saving and loading trained weights
package gnn

import (
	"encoding/json"
	"fmt"
	"os"
	"time"
)

// ModelCheckpoint contains all trainable parameters
type ModelCheckpoint struct {
	Version          string               `json:"version"`
	Timestamp        time.Time            `json:"timestamp"`
	VocabSize        int                  `json:"vocabSize"`
	EmbeddingDim     int                  `json:"embeddingDim"`
	HiddenDim        int                  `json:"hiddenDim"`
	NumLayers        int                  `json:"numLayers"`
	NumHeads         int                  `json:"numHeads"`
	TokenEmbedding   map[int][]float64    `json:"tokenEmbedding"`
	OutputProjection [][]float64          `json:"outputProjection"`
	OutputMomentum   [][]float64          `json:"outputMomentum"`
	Momentum         float64              `json:"momentum"`
	BestLoss         float64              `json:"bestLoss"`
	TotalEpochs      int                  `json:"totalEpochs"`
	TrainingHistory  []float64            `json:"trainingHistory"`
}

// SaveCheckpoint saves the model weights to a file
func (cgnn *ConversationGNN) SaveCheckpoint(filePath string, bestLoss float64, totalEpochs int) error {
	checkpoint := ModelCheckpoint{
		Version:          "1.0",
		Timestamp:        time.Now(),
		VocabSize:        cgnn.VocabSize,
		EmbeddingDim:     cgnn.EmbeddingDim,
		HiddenDim:        cgnn.HiddenDim,
		NumLayers:        cgnn.NumLayers,
		NumHeads:         cgnn.NumHeads,
		TokenEmbedding:   cgnn.TokenEmbedding,
		OutputProjection: cgnn.OutputProjection,
		OutputMomentum:   cgnn.OutputMomentum,
		Momentum:         cgnn.Momentum,
		BestLoss:         bestLoss,
		TotalEpochs:      totalEpochs,
	}

	data, err := json.MarshalIndent(checkpoint, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal checkpoint: %w", err)
	}

	err = os.WriteFile(filePath, data, 0644)
	if err != nil {
		return fmt.Errorf("failed to write checkpoint: %w", err)
	}

	return nil
}

// LoadCheckpoint loads model weights from a file
func (cgnn *ConversationGNN) LoadCheckpoint(filePath string) (*ModelCheckpoint, error) {
	data, err := os.ReadFile(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to read checkpoint: %w", err)
	}

	var checkpoint ModelCheckpoint
	err = json.Unmarshal(data, &checkpoint)
	if err != nil {
		return nil, fmt.Errorf("failed to unmarshal checkpoint: %w", err)
	}

	// Validate dimensions match
	if checkpoint.HiddenDim != cgnn.HiddenDim {
		return nil, fmt.Errorf("hidden dim mismatch: checkpoint=%d, model=%d", checkpoint.HiddenDim, cgnn.HiddenDim)
	}

	// Load token embeddings (only for tokens that exist in both)
	loadedEmbeddings := 0
	for tokenID, embedding := range checkpoint.TokenEmbedding {
		if tokenID < cgnn.VocabSize && len(embedding) == cgnn.EmbeddingDim {
			cgnn.TokenEmbedding[tokenID] = embedding
			loadedEmbeddings++
		}
	}

	// Load output projection if dimensions match
	if len(checkpoint.OutputProjection) == cgnn.HiddenDim {
		for i := 0; i < cgnn.HiddenDim; i++ {
			if len(checkpoint.OutputProjection[i]) >= cgnn.VocabSize {
				// Copy only up to current vocab size
				for j := 0; j < cgnn.VocabSize; j++ {
					cgnn.OutputProjection[i][j] = checkpoint.OutputProjection[i][j]
				}
			} else if len(checkpoint.OutputProjection[i]) > 0 {
				// Copy what we can
				for j := 0; j < len(checkpoint.OutputProjection[i]) && j < cgnn.VocabSize; j++ {
					cgnn.OutputProjection[i][j] = checkpoint.OutputProjection[i][j]
				}
			}
		}
	}

	// Load momentum buffers
	if len(checkpoint.OutputMomentum) == cgnn.HiddenDim {
		for i := 0; i < cgnn.HiddenDim; i++ {
			if len(checkpoint.OutputMomentum[i]) >= cgnn.VocabSize {
				for j := 0; j < cgnn.VocabSize; j++ {
					cgnn.OutputMomentum[i][j] = checkpoint.OutputMomentum[i][j]
				}
			} else if len(checkpoint.OutputMomentum[i]) > 0 {
				for j := 0; j < len(checkpoint.OutputMomentum[i]) && j < cgnn.VocabSize; j++ {
					cgnn.OutputMomentum[i][j] = checkpoint.OutputMomentum[i][j]
				}
			}
		}
	}

	// Load momentum coefficient
	if checkpoint.Momentum > 0 {
		cgnn.Momentum = checkpoint.Momentum
	}

	fmt.Printf("✅ Loaded checkpoint: %d token embeddings, hidden=%d, best_loss=%.4f, epochs=%d\n",
		loadedEmbeddings, checkpoint.HiddenDim, checkpoint.BestLoss, checkpoint.TotalEpochs)

	return &checkpoint, nil
}

// CheckpointExists checks if a checkpoint file exists
func CheckpointExists(filePath string) bool {
	_, err := os.Stat(filePath)
	return err == nil
}
