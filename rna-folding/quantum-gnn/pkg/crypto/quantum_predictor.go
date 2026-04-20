// pkg/crypto/quantum_predictor.go
// Quantum-enhanced trading predictor using VQC layers
package crypto

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"time"

	"quantum-generative-gnn/pkg/quantum"
)

// QuantumTradingPredictor uses quantum VQC layers for price prediction
type QuantumTradingPredictor struct {
	// Network architecture
	InputDim    int
	HiddenDim   int
	OutputDim   int // 3: BUY, HOLD, SELL probabilities

	// Quantum layers (6 layers total for deeper network)
	FeatureVQC   *quantum.ParallelVQCLayer // Input feature processing
	HiddenVQC1   *quantum.ParallelVQCLayer // Hidden layer 1
	HiddenVQC2   *quantum.ParallelVQCLayer // Hidden layer 2
	HiddenVQC3   *quantum.ParallelVQCLayer // Hidden layer 3
	HiddenVQC4   *quantum.ParallelVQCLayer // Hidden layer 4
	OutputVQC    *quantum.ParallelVQCLayer // Output layer

	// Training state
	LearningRate float64
	Trained      bool
	Epochs       int
}

// NewQuantumTradingPredictor creates a new quantum trading predictor
func NewQuantumTradingPredictor() (*QuantumTradingPredictor, error) {
	inputDim := 28   // Key indicators + frequency features
	hiddenDim := 20  // Larger hidden dimension for more complex patterns
	outputDim := 3   // BUY, HOLD, SELL
	circuitDepth := 4 // Deeper circuits for better learning

	featureVQC, err := quantum.NewParallelVQCLayer(inputDim, hiddenDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	hiddenVQC1, err := quantum.NewParallelVQCLayer(hiddenDim, hiddenDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	hiddenVQC2, err := quantum.NewParallelVQCLayer(hiddenDim, hiddenDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	hiddenVQC3, err := quantum.NewParallelVQCLayer(hiddenDim, hiddenDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	hiddenVQC4, err := quantum.NewParallelVQCLayer(hiddenDim, hiddenDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	outputVQC, err := quantum.NewParallelVQCLayer(hiddenDim, outputDim, circuitDepth)
	if err != nil {
		return nil, err
	}

	return &QuantumTradingPredictor{
		InputDim:     inputDim,
		HiddenDim:    hiddenDim,
		OutputDim:    outputDim,
		FeatureVQC:   featureVQC,
		HiddenVQC1:   hiddenVQC1,
		HiddenVQC2:   hiddenVQC2,
		HiddenVQC3:   hiddenVQC3,
		HiddenVQC4:   hiddenVQC4,
		OutputVQC:    outputVQC,
		LearningRate: 0.01,
		Trained:      false,
		Epochs:       0,
	}, nil
}

// ExtractFeatures converts candles to quantum-ready feature vector
func (qtp *QuantumTradingPredictor) ExtractFeatures(candles []OHLCV) []float64 {
	if len(candles) < 50 {
		return make([]float64, qtp.InputDim)
	}

	features := make([]float64, qtp.InputDim)

	// Get recent candles
	recent := candles[len(candles)-20:]

	// Price momentum features (normalized)
	for i := 0; i < 5; i++ {
		if i < len(recent)-1 {
			// Price change ratio
			change := (recent[len(recent)-1-i].Close - recent[len(recent)-2-i].Close) / recent[len(recent)-2-i].Close
			features[i] = math.Tanh(change * 100) // Scale and bound
		}
	}

	// Volume features
	avgVolume := 0.0
	for _, c := range recent {
		avgVolume += c.Volume
	}
	avgVolume /= float64(len(recent))

	for i := 0; i < 3; i++ {
		if avgVolume > 0 {
			features[5+i] = math.Tanh((recent[len(recent)-1-i].Volume - avgVolume) / avgVolume)
		}
	}

	// Enhanced OHLC and Wick Analysis (features 8-13)
	for i := 0; i < 3; i++ {
		c := recent[len(recent)-1-i]
		bodySize := math.Abs(c.Close - c.Open)
		totalRange := c.High - c.Low
		if totalRange > 0 {
			// Body ratio (small body = indecision, large = conviction)
			features[8+i] = bodySize / totalRange

			// Upper wick ratio (large upper wick = selling pressure)
			upperWick := c.High - math.Max(c.Open, c.Close)
			features[11+i] = upperWick / totalRange * 2 - 1 // -1 to 1

			// Lower wick ratio (large lower wick = buying pressure)
			lowerWick := math.Min(c.Open, c.Close) - c.Low
			if i == 0 {
				// Extra feature: lower wick strength for most recent candle
				features[14] = lowerWick / totalRange * 2 - 1
			}
		}
		// Close position within range (1 = closed at high, -1 = closed at low)
		if totalRange > 0 && i < 2 {
			closePos := (c.Close - c.Low) / totalRange * 2 - 1
			features[15+i] = closePos
		}
	}

	// RSI-like feature (feature 17)
	gains := 0.0
	losses := 0.0
	for i := 1; i < len(recent); i++ {
		change := recent[i].Close - recent[i-1].Close
		if change > 0 {
			gains += change
		} else {
			losses -= change
		}
	}
	if gains+losses > 0 {
		features[17] = (gains - losses) / (gains + losses) // -1 to 1
	}

	// Moving average features
	shortMA := 0.0
	longMA := 0.0
	for i := 0; i < 5; i++ {
		shortMA += recent[len(recent)-1-i].Close
	}
	shortMA /= 5.0

	for i := 0; i < len(recent); i++ {
		longMA += recent[i].Close
	}
	longMA /= float64(len(recent))

	currentPrice := recent[len(recent)-1].Close
	if longMA > 0 {
		features[18] = math.Tanh((shortMA - longMA) / longMA * 100)
		features[19] = math.Tanh((currentPrice - longMA) / longMA * 100)
	}

	// Volatility (feature 20)
	variance := 0.0
	for _, c := range recent {
		diff := c.Close - longMA
		variance += diff * diff
	}
	variance /= float64(len(recent))
	volatility := math.Sqrt(variance)
	if longMA > 0 {
		features[20] = math.Tanh(volatility / longMA * 100)
	}

	// High/Low position (feature 21)
	highest := recent[0].High
	lowest := recent[0].Low
	for _, c := range recent {
		if c.High > highest {
			highest = c.High
		}
		if c.Low < lowest {
			lowest = c.Low
		}
	}
	if highest > lowest {
		features[21] = (currentPrice - lowest) / (highest - lowest)*2 - 1 // -1 to 1
	}

	// Trend strength (feature 22)
	upCandles := 0
	for _, c := range recent {
		if c.Close > c.Open {
			upCandles++
		}
	}
	features[22] = float64(upCandles)/float64(len(recent))*2 - 1 // -1 to 1

	// FREQUENCY FEATURES - DFT of price changes
	// Extract price series
	prices := make([]float64, len(recent))
	for i, c := range recent {
		prices[i] = c.Close
	}

	// Compute DFT coefficients for dominant frequencies
	dftReal, dftImag := computeDFT(prices)

	// Features 23-26: Amplitudes of first 4 frequency components (skip DC)
	for i := 0; i < 4; i++ {
		if i+1 < len(dftReal) {
			amplitude := math.Sqrt(dftReal[i+1]*dftReal[i+1] + dftImag[i+1]*dftImag[i+1])
			// Normalize by DC component
			if dftReal[0] != 0 {
				features[23+i] = math.Tanh(amplitude / math.Abs(dftReal[0]) * 10)
			}
		}
	}

	// Feature 27: Strongest frequency phase (timing indicator)
	if len(dftReal) > 1 {
		phase := math.Atan2(dftImag[1], dftReal[1])
		features[27] = phase / math.Pi // -1 to 1
	}

	return features
}

// computeDFT performs Discrete Fourier Transform
func computeDFT(x []float64) ([]float64, []float64) {
	n := len(x)
	realPart := make([]float64, n)
	imagPart := make([]float64, n)

	for k := 0; k < n; k++ {
		for t := 0; t < n; t++ {
			angle := 2 * math.Pi * float64(t) * float64(k) / float64(n)
			realPart[k] += x[t] * math.Cos(angle)
			imagPart[k] -= x[t] * math.Sin(angle)
		}
	}

	return realPart, imagPart
}

// Forward pass through quantum network (6 layers)
func (qtp *QuantumTradingPredictor) Forward(features []float64) ([]float64, error) {
	// Layer 1: Feature encoding
	hidden1, err := qtp.FeatureVQC.Forward(features)
	if err != nil {
		return nil, err
	}
	hidden1 = applyReLU(hidden1)

	// Layer 2: Hidden processing
	hidden2, err := qtp.HiddenVQC1.Forward(hidden1)
	if err != nil {
		return nil, err
	}
	// Residual connection
	for i := range hidden2 {
		hidden2[i] += hidden1[i]
	}
	hidden2 = applyReLU(hidden2)

	// Layer 3: Hidden processing
	hidden3, err := qtp.HiddenVQC2.Forward(hidden2)
	if err != nil {
		return nil, err
	}
	// Residual connection
	for i := range hidden3 {
		hidden3[i] += hidden2[i]
	}
	hidden3 = applyReLU(hidden3)

	// Layer 4: Hidden processing
	hidden4, err := qtp.HiddenVQC3.Forward(hidden3)
	if err != nil {
		return nil, err
	}
	// Residual connection
	for i := range hidden4 {
		hidden4[i] += hidden3[i]
	}
	hidden4 = applyReLU(hidden4)

	// Layer 5: Hidden processing
	hidden5, err := qtp.HiddenVQC4.Forward(hidden4)
	if err != nil {
		return nil, err
	}
	// Residual connection
	for i := range hidden5 {
		hidden5[i] += hidden4[i]
	}
	hidden5 = applyReLU(hidden5)

	// Layer 6: Output
	output, err := qtp.OutputVQC.Forward(hidden5)
	if err != nil {
		return nil, err
	}

	// Softmax for probabilities
	return softmax(output), nil
}

// Predict generates a trading signal from candles
func (qtp *QuantumTradingPredictor) Predict(candles []OHLCV) *Signal {
	features := qtp.ExtractFeatures(candles)

	output, err := qtp.Forward(features)
	if err != nil {
		return &Signal{
			Action:     "HOLD",
			Confidence: 0,
			Timestamp:  time.Now(),
		}
	}

	// output[0] = BUY, output[1] = HOLD, output[2] = SELL
	buyProb := output[0]
	holdProb := output[1]
	sellProb := output[2]

	var action string
	var confidence float64

	if buyProb > sellProb && buyProb > holdProb {
		action = "BUY"
		confidence = buyProb
	} else if sellProb > buyProb && sellProb > holdProb {
		action = "SELL"
		confidence = sellProb
	} else {
		action = "HOLD"
		confidence = holdProb
	}

	// Get current price
	price := 0.0
	if len(candles) > 0 {
		price = candles[len(candles)-1].Close
	}

	// FORECAST: Predict 5-minute price movement
	forecastedChange := qtp.ForecastPriceMovement(candles, output)
	forecastedPrice := price * (1 + forecastedChange)

	return &Signal{
		Action:     action,
		Confidence: confidence,
		Price:      price,
		Timestamp:  time.Now(),
		Indicators: map[string]float64{
			"BuyProb":          buyProb,
			"HoldProb":         holdProb,
			"SellProb":         sellProb,
			"Quantum":          1.0, // Flag that this is from quantum predictor
			"ForecastChange":   forecastedChange * 100, // percentage
			"ForecastedPrice":  forecastedPrice,
			"ForecastMinutes":  5.0,
		},
	}
}

// ForecastPriceMovement predicts the expected price change over the next 5 minutes
// Returns the expected percentage change (e.g., 0.005 = +0.5%)
func (qtp *QuantumTradingPredictor) ForecastPriceMovement(candles []OHLCV, probabilities []float64) float64 {
	if len(candles) == 0 || len(probabilities) < 3 {
		return 0.0
	}

	// Get recent volatility to scale predictions
	recent := candles
	if len(candles) > 20 {
		recent = candles[len(candles)-20:]
	}

	// Calculate average absolute price change over recent candles
	avgChange := 0.0
	count := 0
	for i := 1; i < len(recent); i++ {
		change := math.Abs((recent[i].Close - recent[i-1].Close) / recent[i-1].Close)
		avgChange += change
		count++
	}
	if count > 0 {
		avgChange /= float64(count)
	}

	// Scale factor for 5-minute forecast (5 candles ahead)
	// Typical 1-minute movement * 5 minutes * sqrt(5) for random walk scaling
	volatilityScale := avgChange * 5.0 * math.Sqrt(5.0)

	// Use quantum probabilities to predict direction and magnitude
	buyProb := probabilities[0]
	sellProb := probabilities[2]

	// Expected value calculation:
	// Positive forecast if BUY > SELL, negative if SELL > BUY
	// Magnitude based on confidence (probability difference)
	directionSignal := buyProb - sellProb // Range: -1 to +1

	// Expected price change = direction * volatility
	// Add sigmoid scaling to prevent extreme predictions
	forecastedChange := math.Tanh(directionSignal * 2.0) * volatilityScale

	// Clamp to reasonable range (±5% for 5 minutes)
	if forecastedChange > 0.05 {
		forecastedChange = 0.05
	}
	if forecastedChange < -0.05 {
		forecastedChange = -0.05
	}

	return forecastedChange
}

// PredictWithForecast generates a trading signal using 5-minute price forecast
// This is the new forecast-based trading decision method
func (qtp *QuantumTradingPredictor) PredictWithForecast(candles []OHLCV) *Signal {
	// Get base prediction with forecast
	signal := qtp.Predict(candles)

	// Extract forecast information
	forecastChange := signal.Indicators["ForecastChange"] / 100 // Convert back to decimal

	// Decision thresholds based on forecast
	minProfitThreshold := 0.003  // Need at least 0.3% expected profit
	highConfThreshold := 0.008   // 0.8% expected = very strong signal

	// Make trading decision based on forecasted price movement
	var action string
	var confidence float64

	if forecastChange > minProfitThreshold {
		// Forecast predicts price increase → BUY/LONG
		action = "BUY"
		// Confidence scales with expected profit
		confidence = math.Min(0.95, 0.5 + (forecastChange / highConfThreshold * 0.45))
	} else if forecastChange < -minProfitThreshold {
		// Forecast predicts price decrease → SELL/SHORT
		action = "SELL"
		// Confidence scales with expected decline
		confidence = math.Min(0.95, 0.5 + (math.Abs(forecastChange) / highConfThreshold * 0.45))
	} else {
		// Forecast is neutral or too small → HOLD
		action = "HOLD"
		confidence = 0.3 + math.Abs(forecastChange) / minProfitThreshold * 0.2
	}

	// Update signal with forecast-based decision
	signal.Action = action
	signal.Confidence = confidence
	signal.Indicators["ForecastBased"] = 1.0
	signal.Indicators["MinProfitThreshold"] = minProfitThreshold * 100
	signal.Indicators["ExpectedProfit"] = forecastChange * 100

	return signal
}

// Train trains the quantum predictor on historical data
func (qtp *QuantumTradingPredictor) Train(candles []OHLCV, epochs int) TrainingResult {
	if len(candles) < 100 {
		return TrainingResult{Success: false}
	}

	totalLoss := 0.0
	correctPredictions := 0
	totalPredictions := 0

	windowSize := 50
	lookahead := 10 // Look 10 candles ahead for label

	for epoch := 0; epoch < epochs; epoch++ {
		epochLoss := 0.0
		epochCorrect := 0

		// Iterate through training windows
		for i := windowSize; i < len(candles)-lookahead; i++ {
			window := candles[i-windowSize : i]
			features := qtp.ExtractFeatures(window)

			// Determine label from future price
			currentPrice := candles[i-1].Close
			futurePrice := candles[i+lookahead-1].Close
			priceChange := (futurePrice - currentPrice) / currentPrice

			// Create target: one-hot encoding
			target := make([]float64, 3)
			var targetClass int
			if priceChange > 0.001 { // >0.1% up
				target[0] = 1.0 // BUY
				targetClass = 0
			} else if priceChange < -0.001 { // >0.1% down
				target[2] = 1.0 // SELL
				targetClass = 2
			} else {
				target[1] = 1.0 // HOLD
				targetClass = 1
			}

			// Forward pass
			output, err := qtp.Forward(features)
			if err != nil {
				continue
			}

			// Calculate loss (cross-entropy)
			loss := 0.0
			for j := 0; j < 3; j++ {
				if target[j] > 0 {
					loss -= math.Log(math.Max(output[j], 1e-10))
				}
			}
			epochLoss += loss

			// Check prediction
			predicted := 0
			maxProb := output[0]
			for j := 1; j < 3; j++ {
				if output[j] > maxProb {
					maxProb = output[j]
					predicted = j
				}
			}
			if predicted == targetClass {
				epochCorrect++
			}

			// Backpropagation (simplified gradient update)
			// Calculate output gradients
			gradients := make([]float64, 3)
			for j := 0; j < 3; j++ {
				gradients[j] = output[j] - target[j]
			}

			// Update output layer
			qtp.UpdateVQCParameters(qtp.OutputVQC, gradients, qtp.LearningRate)

			totalPredictions++
		}

		totalLoss += epochLoss
		correctPredictions += epochCorrect
		qtp.Epochs++
	}

	qtp.Trained = true

	accuracy := 0.0
	if totalPredictions > 0 {
		accuracy = float64(correctPredictions) / float64(totalPredictions)
	}

	return TrainingResult{
		Success:    true,
		Epochs:     epochs,
		FinalLoss:  totalLoss / float64(epochs),
		Accuracy:   accuracy,
		Samples:    totalPredictions,
	}
}

// TrainingResult holds training metrics
type TrainingResult struct {
	Success   bool
	Epochs    int
	FinalLoss float64
	Accuracy  float64
	Samples   int
}

// updateVQCParameters performs simplified parameter update
// UpdateVQCParameters updates VQC parameters using simplified gradient descent
func (qtp *QuantumTradingPredictor) UpdateVQCParameters(vqc *quantum.ParallelVQCLayer, gradients []float64, lr float64) {
	// This is a simplified update - in practice would use proper backprop
	// The quantum circuit parameters are updated based on gradients
	params := vqc.GetParameters()
	gradMag := 0.0
	for _, g := range gradients {
		gradMag += g * g
	}
	gradMag = math.Sqrt(gradMag)

	if gradMag > 0 {
		for i := range params {
			// Distribute gradient across parameters
			params[i] -= lr * gradients[i%len(gradients)] / gradMag
		}
		vqc.SetParameters(params)
	}
}

// Save saves the quantum predictor to file
func (qtp *QuantumTradingPredictor) Save(path string) error {
	data := map[string]interface{}{
		"input_dim":     qtp.InputDim,
		"hidden_dim":    qtp.HiddenDim,
		"output_dim":    qtp.OutputDim,
		"learning_rate": qtp.LearningRate,
		"trained":       qtp.Trained,
		"epochs":        qtp.Epochs,
		"feature_params": qtp.FeatureVQC.GetParameters(),
		"hidden1_params": qtp.HiddenVQC1.GetParameters(),
		"hidden2_params": qtp.HiddenVQC2.GetParameters(),
		"output_params":  qtp.OutputVQC.GetParameters(),
	}

	jsonData, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(path, jsonData, 0644)
}

// Load loads the quantum predictor from file
func (qtp *QuantumTradingPredictor) Load(path string) error {
	jsonData, err := os.ReadFile(path)
	if err != nil {
		return err
	}

	var data map[string]interface{}
	if err := json.Unmarshal(jsonData, &data); err != nil {
		return err
	}

	if params, ok := data["feature_params"].([]interface{}); ok {
		floatParams := interfaceToFloats(params)
		qtp.FeatureVQC.SetParameters(floatParams)
	}
	if params, ok := data["hidden1_params"].([]interface{}); ok {
		floatParams := interfaceToFloats(params)
		qtp.HiddenVQC1.SetParameters(floatParams)
	}
	if params, ok := data["hidden2_params"].([]interface{}); ok {
		floatParams := interfaceToFloats(params)
		qtp.HiddenVQC2.SetParameters(floatParams)
	}
	if params, ok := data["output_params"].([]interface{}); ok {
		floatParams := interfaceToFloats(params)
		qtp.OutputVQC.SetParameters(floatParams)
	}

	if trained, ok := data["trained"].(bool); ok {
		qtp.Trained = trained
	}
	if epochs, ok := data["epochs"].(float64); ok {
		qtp.Epochs = int(epochs)
	}

	return nil
}

// Helper functions

func applyReLU(x []float64) []float64 {
	result := make([]float64, len(x))
	for i, v := range x {
		if v > 0 {
			result[i] = v
		} else {
			result[i] = 0.01 * v // Leaky ReLU
		}
	}
	return result
}

func softmax(x []float64) []float64 {
	result := make([]float64, len(x))
	maxVal := x[0]
	for _, v := range x {
		if v > maxVal {
			maxVal = v
		}
	}

	sum := 0.0
	for i, v := range x {
		result[i] = math.Exp(v - maxVal)
		sum += result[i]
	}

	for i := range result {
		result[i] /= sum
	}
	return result
}

func interfaceToFloats(arr []interface{}) []float64 {
	result := make([]float64, len(arr))
	for i, v := range arr {
		if f, ok := v.(float64); ok {
			result[i] = f
		}
	}
	return result
}

// TrainWithPatternKnowledge trains the quantum predictor using learned pattern knowledge
// This transfers knowledge from the traditional LearnedModel to the quantum model
func (qtp *QuantumTradingPredictor) TrainWithPatternKnowledge(candles []OHLCV, model *LearnedModel, epochs int) TrainingResult {
	if len(candles) < 100 {
		return TrainingResult{Success: false}
	}

	totalLoss := 0.0
	correctPredictions := 0
	totalPredictions := 0

	windowSize := 50
	lookahead := 10
	totalSamples := len(candles) - windowSize - lookahead

	for epoch := 0; epoch < epochs; epoch++ {
		epochLoss := 0.0
		epochCorrect := 0
		epochStart := time.Now()

		for i := windowSize; i < len(candles)-lookahead; i++ {
			// Progress logging every 1000 samples
			sampleNum := i - windowSize
			if sampleNum > 0 && sampleNum%1000 == 0 {
				progress := float64(sampleNum) / float64(totalSamples) * 100
				fmt.Printf("\r  Epoch %d/%d: %.1f%% (%d/%d samples)", epoch+1, epochs, progress, sampleNum, totalSamples)
			}
			window := candles[i-windowSize : i]
			features := qtp.ExtractFeatures(window)

			// Detect patterns in the window
			patterns := DetectCandlestickPatterns(window)

			// Calculate pattern weight based on learned reliability
			patternWeight := 1.0
			for _, p := range patterns {
				weight := model.GetPatternWeight(p.Name)
				patternWeight *= weight
			}
			// Clamp weight
			if patternWeight > 3.0 {
				patternWeight = 3.0
			}
			if patternWeight < 0.3 {
				patternWeight = 0.3
			}

			// Determine label from future price
			currentPrice := candles[i-1].Close
			futurePrice := candles[i+lookahead-1].Close
			priceChange := (futurePrice - currentPrice) / currentPrice

			// Create target with pattern-informed thresholds
			// Use model's learned thresholds if available
			buyThreshold := 0.001
			sellThreshold := -0.001

			target := make([]float64, 3)
			var targetClass int
			if priceChange > buyThreshold {
				target[0] = 1.0 // BUY
				targetClass = 0
			} else if priceChange < sellThreshold {
				target[2] = 1.0 // SELL
				targetClass = 2
			} else {
				target[1] = 1.0 // HOLD
				targetClass = 1
			}

			// Forward pass
			output, err := qtp.Forward(features)
			if err != nil {
				continue
			}

			// Calculate weighted loss (cross-entropy)
			loss := 0.0
			for j := 0; j < 3; j++ {
				if target[j] > 0 {
					loss -= math.Log(math.Max(output[j], 1e-10))
				}
			}
			// Apply pattern weight to loss - more reliable patterns = more important samples
			epochLoss += loss * patternWeight

			// Check prediction
			predicted := 0
			maxProb := output[0]
			for j := 1; j < 3; j++ {
				if output[j] > maxProb {
					maxProb = output[j]
					predicted = j
				}
			}
			if predicted == targetClass {
				epochCorrect++
			}

			// Weighted gradient update
			gradients := make([]float64, 3)
			for j := 0; j < 3; j++ {
				gradients[j] = (output[j] - target[j]) * patternWeight
			}

			// Update all layers with weighted gradients
			qtp.UpdateVQCParameters(qtp.OutputVQC, gradients, qtp.LearningRate)

			// Backprop through hidden layers (simplified)
			hiddenGrad := make([]float64, qtp.HiddenDim)
			for j := 0; j < qtp.HiddenDim && j < 3; j++ {
				hiddenGrad[j] = gradients[j%3] * 0.5 // Attenuated gradient
			}
			qtp.UpdateVQCParameters(qtp.HiddenVQC2, hiddenGrad, qtp.LearningRate*0.5)
			qtp.UpdateVQCParameters(qtp.HiddenVQC1, hiddenGrad, qtp.LearningRate*0.3)
			qtp.UpdateVQCParameters(qtp.FeatureVQC, hiddenGrad, qtp.LearningRate*0.1)

			totalPredictions++
		}

		// Epoch summary
		epochDuration := time.Since(epochStart)
		epochAccuracy := float64(epochCorrect) / float64(totalSamples)
		fmt.Printf("\n  Epoch %d/%d complete: Loss=%.4f, Accuracy=%.1f%%, Time=%s\n",
			epoch+1, epochs, epochLoss/float64(totalSamples), epochAccuracy*100, epochDuration.Round(time.Second))

		totalLoss += epochLoss
		correctPredictions += epochCorrect
		qtp.Epochs++
	}

	qtp.Trained = true

	accuracy := 0.0
	if totalPredictions > 0 {
		accuracy = float64(correctPredictions) / float64(totalPredictions)
	}

	return TrainingResult{
		Success:   true,
		Epochs:    epochs,
		FinalLoss: totalLoss / float64(epochs),
		Accuracy:  accuracy,
		Samples:   totalPredictions,
	}
}

// GetConfidenceAdjustedSignal returns a signal with confidence adjusted by quantum output
func (qtp *QuantumTradingPredictor) GetConfidenceAdjustedSignal(candles []OHLCV, baseSignal *Signal) *Signal {
	// Get quantum prediction
	quantumSignal := qtp.Predict(candles)

	// Blend quantum confidence with base signal
	adjustedSignal := &Signal{
		Action:     baseSignal.Action,
		Price:      baseSignal.Price,
		Timestamp:  baseSignal.Timestamp,
		Indicators: make(map[string]float64),
	}

	// Copy base indicators
	for k, v := range baseSignal.Indicators {
		adjustedSignal.Indicators[k] = v
	}

	// Add quantum indicators
	for k, v := range quantumSignal.Indicators {
		adjustedSignal.Indicators["Q_"+k] = v
	}

	// Check if quantum agrees with base signal
	if quantumSignal.Action == baseSignal.Action {
		// Agreement - boost confidence
		adjustedSignal.Confidence = math.Min(1.0, (baseSignal.Confidence+quantumSignal.Confidence)/2*1.3)
		adjustedSignal.Indicators["QuantumAgreement"] = 1.0
	} else {
		// Disagreement - use weighted average favoring pattern-based signal
		// Base signal gets 70% weight since patterns are well-validated
		adjustedSignal.Confidence = baseSignal.Confidence*0.7 + quantumSignal.Confidence*0.3
		adjustedSignal.Indicators["QuantumAgreement"] = 0.0

		// Only switch action if quantum is MUCH more confident
		if quantumSignal.Confidence > baseSignal.Confidence*1.5 {
			adjustedSignal.Action = quantumSignal.Action
			adjustedSignal.Confidence = quantumSignal.Confidence * 0.9
		}
	}

	return adjustedSignal
}

// OnlineUpdate performs a single gradient update based on trade outcome
// This allows the model to fine-tune from realtime trading results
func (qtp *QuantumTradingPredictor) OnlineUpdate(candles []OHLCV, action string, profitPercent float64) {
	if len(candles) < 50 {
		return
	}

	// Extract features from the market state at trade entry
	features := qtp.ExtractFeatures(candles)

	// Get current prediction
	output, err := qtp.Forward(features)
	if err != nil {
		return
	}

	// Create target based on actual outcome
	target := make([]float64, 3)
	if profitPercent > 0.1 { // Profitable trade
		// Reinforce the action taken
		switch action {
		case "LONG", "BUY":
			target[0] = 1.0 // BUY was correct
		case "SHORT", "SELL":
			target[2] = 1.0 // SELL was correct
		default:
			target[1] = 1.0 // HOLD
		}
	} else if profitPercent < -0.1 { // Losing trade
		// Penalize the action - should have done opposite or hold
		switch action {
		case "LONG", "BUY":
			// BUY was wrong - split between HOLD and SELL
			target[1] = 0.5
			target[2] = 0.5
		case "SHORT", "SELL":
			// SELL was wrong - split between HOLD and BUY
			target[0] = 0.5
			target[1] = 0.5
		}
	} else {
		// Near break-even - reinforce HOLD behavior
		target[1] = 1.0
	}

	// Use smaller learning rate for online updates
	onlineLR := qtp.LearningRate * 0.1

	// Calculate gradients with magnitude based on profit
	magnitude := math.Min(math.Abs(profitPercent)/0.5, 2.0) // Cap at 2x
	gradients := make([]float64, 3)
	for j := 0; j < 3; j++ {
		gradients[j] = (output[j] - target[j]) * magnitude
	}

	// Update all layers
	qtp.UpdateVQCParameters(qtp.OutputVQC, gradients, onlineLR)

	// Backprop through hidden layers
	hiddenGrad := make([]float64, qtp.HiddenDim)
	for j := 0; j < qtp.HiddenDim && j < 3; j++ {
		hiddenGrad[j] = gradients[j%3] * 0.5
	}
	qtp.UpdateVQCParameters(qtp.HiddenVQC2, hiddenGrad, onlineLR*0.5)
	qtp.UpdateVQCParameters(qtp.HiddenVQC1, hiddenGrad, onlineLR*0.3)
	qtp.UpdateVQCParameters(qtp.FeatureVQC, hiddenGrad, onlineLR*0.1)
}
