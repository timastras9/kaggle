// pkg/crypto/ensemble_ml.go
// Lightweight ensemble ML using statistical learning
package crypto

import (
	"math"
)

// EnsemblePredictor combines multiple indicators with learned weights
type EnsemblePredictor struct {
	// Learned weights for each indicator
	RSIWeight         float64
	MACDWeight        float64
	EMAWeight         float64
	VolumeWeight      float64
	BollingerWeight   float64
	MomentumWeight    float64
	
	// Performance tracking
	CorrectPredictions int
	TotalPredictions   int
}

// NewEnsemblePredictor creates a new ensemble predictor with default weights
func NewEnsemblePredictor() *EnsemblePredictor {
	return &EnsemblePredictor{
		// Start with equal weights
		RSIWeight:       1.0,
		MACDWeight:      1.0,
		EMAWeight:       1.0,
		VolumeWeight:    0.8,
		BollingerWeight: 0.9,
		MomentumWeight:  1.1,
	}
}

// PredictWithEnsemble generates signal using weighted ensemble
func (ep *EnsemblePredictor) PredictWithEnsemble(candles []OHLCV) *Signal {
	if len(candles) < 50 {
		return &Signal{Action: "HOLD", Confidence: 0}
	}

	// Use a predictor to calculate indicators
	p := NewPredictor()
	baseSignal := p.Predict(candles)

	// Extract indicators from base signal
	rsi := baseSignal.Indicators["RSI"]
	macd := baseSignal.Indicators["MACD"]
	signal := baseSignal.Indicators["Signal"]
	ema20 := baseSignal.Indicators["EMA20"]
	ema50 := baseSignal.Indicators["EMA50"]
	volume := baseSignal.Indicators["Volume"]
	avgVolume := baseSignal.Indicators["AvgVolume"]
	upper := baseSignal.Indicators["BBUpper"]
	lower := baseSignal.Indicators["BBLower"]
	currentPrice := baseSignal.Price

	// Calculate momentum
	momentum := 0.0
	if len(candles) >= 10 {
		momentum = (currentPrice - candles[len(candles)-10].Close) / candles[len(candles)-10].Close * 100
	}

	// Weighted voting system
	buyScore := 0.0
	sellScore := 0.0
	totalWeight := 0.0

	// RSI signals
	if rsi < 30 {
		buyScore += ep.RSIWeight * (30 - rsi) / 30  // Stronger signal when more oversold
		totalWeight += ep.RSIWeight
	} else if rsi > 70 {
		sellScore += ep.RSIWeight * (rsi - 70) / 30
		totalWeight += ep.RSIWeight
	}

	// MACD signals
	macdDiff := macd - signal
	if macdDiff > 0 {
		buyScore += ep.MACDWeight * math.Tanh(macdDiff/currentPrice*1000)
	} else {
		sellScore += ep.MACDWeight * math.Tanh(-macdDiff/currentPrice*1000)
	}
	totalWeight += ep.MACDWeight

	// EMA trend signals
	if ema20 > ema50 {
		trendStrength := (ema20 - ema50) / ema50
		buyScore += ep.EMAWeight * math.Tanh(trendStrength*100)
	} else {
		trendStrength := (ema50 - ema20) / ema50
		sellScore += ep.EMAWeight * math.Tanh(trendStrength*100)
	}
	totalWeight += ep.EMAWeight

	// Volume confirmation
	volumeRatio := volume / avgVolume
	if volumeRatio > 1.5 {
		// High volume - boost current trend
		if buyScore > sellScore {
			buyScore += ep.VolumeWeight * (volumeRatio - 1.5)
		} else {
			sellScore += ep.VolumeWeight * (volumeRatio - 1.5)
		}
		totalWeight += ep.VolumeWeight
	}

	// Bollinger Bands signals
	bbPosition := (currentPrice - lower) / (upper - lower)
	if bbPosition < 0.2 {
		// Near lower band - oversold
		buyScore += ep.BollingerWeight * (0.2 - bbPosition) * 5
		totalWeight += ep.BollingerWeight
	} else if bbPosition > 0.8 {
		// Near upper band - overbought
		sellScore += ep.BollingerWeight * (bbPosition - 0.8) * 5
		totalWeight += ep.BollingerWeight
	}

	// Momentum signals
	if momentum > 0.5 {
		buyScore += ep.MomentumWeight * math.Tanh(momentum/5)
	} else if momentum < -0.5 {
		sellScore += ep.MomentumWeight * math.Tanh(-momentum/5)
	}
	totalWeight += ep.MomentumWeight

	// Calculate final action and confidence
	action := "HOLD"
	confidence := 0.0

	if buyScore > sellScore && buyScore > 0 {
		action = "BUY"
		confidence = math.Min(0.95, buyScore/totalWeight)
	} else if sellScore > buyScore && sellScore > 0 {
		action = "SELL"
		confidence = math.Min(0.95, sellScore/totalWeight)
	}

	return &Signal{
		Action:     action,
		Confidence: confidence,
		Price:      currentPrice,
		Indicators: map[string]float64{
			"RSI":            rsi,
			"MACD":           macd,
			"Signal":         signal,
			"EMA20":          ema20,
			"EMA50":          ema50,
			"BuyScore":       buyScore,
			"SellScore":      sellScore,
			"Momentum":       momentum,
			"VolumeRatio":    volumeRatio,
			"BBPosition":     bbPosition,
		},
	}
}

// Learn updates weights based on prediction outcome
func (ep *EnsemblePredictor) Learn(candles []OHLCV, prediction string, actualOutcome string, profitPercent float64) {
	ep.TotalPredictions++
	
	// Track accuracy
	if (prediction == "BUY" && actualOutcome == "WIN") || 
	   (prediction == "SELL" && actualOutcome == "WIN") {
		ep.CorrectPredictions++
	}

	// Get current indicator values
	signal := ep.PredictWithEnsemble(candles)
	
	// Learning rate
	lr := 0.01
	
	// Reinforcement: boost weights that contributed to correct predictions
	// Penalty: reduce weights that contributed to incorrect predictions
	multiplier := 1.0
	if actualOutcome == "WIN" {
		multiplier = 1.0 + lr * math.Abs(profitPercent)
	} else {
		multiplier = 1.0 - lr * math.Abs(profitPercent)
	}
	
	// Apply multiplier to weights based on which indicators fired
	rsi := signal.Indicators["RSI"]
	if rsi < 35 || rsi > 65 {
		ep.RSIWeight *= multiplier
	}
	
	macd := signal.Indicators["MACD"]
	macdSignal := signal.Indicators["Signal"]
	if math.Abs(macd-macdSignal) > 0.0001 {
		ep.MACDWeight *= multiplier
	}
	
	// Always consider EMA trend
	ep.EMAWeight *= multiplier
	
	// Normalize weights to prevent explosion
	total := ep.RSIWeight + ep.MACDWeight + ep.EMAWeight + 
	         ep.VolumeWeight + ep.BollingerWeight + ep.MomentumWeight
	if total > 10.0 {
		ep.RSIWeight /= total / 6.0
		ep.MACDWeight /= total / 6.0
		ep.EMAWeight /= total / 6.0
		ep.VolumeWeight /= total / 6.0
		ep.BollingerWeight /= total / 6.0
		ep.MomentumWeight /= total / 6.0
	}
	
	// Prevent weights from going negative
	ep.RSIWeight = math.Max(0.1, ep.RSIWeight)
	ep.MACDWeight = math.Max(0.1, ep.MACDWeight)
	ep.EMAWeight = math.Max(0.1, ep.EMAWeight)
	ep.VolumeWeight = math.Max(0.1, ep.VolumeWeight)
	ep.BollingerWeight = math.Max(0.1, ep.BollingerWeight)
	ep.MomentumWeight = math.Max(0.1, ep.MomentumWeight)
}

// GetAccuracy returns current prediction accuracy
func (ep *EnsemblePredictor) GetAccuracy() float64 {
	if ep.TotalPredictions == 0 {
		return 0.0
	}
	return float64(ep.CorrectPredictions) / float64(ep.TotalPredictions)
}
