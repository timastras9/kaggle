// pkg/crypto/predictor.go
// Bitcoin price prediction using technical indicators and pattern recognition
package crypto

import (
	"fmt"
	"math"
	"time"
)

// OHLCV represents Open, High, Low, Close, Volume candlestick data
type OHLCV struct {
	Timestamp int64
	Open      float64
	High      float64
	Low       float64
	Close     float64
	Volume    float64
}

// Signal represents a trading signal
type Signal struct {
	Action     string  // "BUY", "SELL", "HOLD"
	Confidence float64 // 0.0 to 1.0
	Price      float64
	Timestamp  time.Time
	Indicators map[string]float64
}

// FibLevel represents a Fibonacci retracement level
type FibLevel struct {
	Level float64
	Price float64
}

// Predictor contains the prediction model and indicators
type Predictor struct {
	ShortEMA  int // Short-term EMA period
	LongEMA   int // Long-term EMA period
	RSIPeriod int // RSI period
	BBPeriod  int // Bollinger Bands period
	BBStdDev  float64 // Bollinger Bands standard deviation
}

// NewPredictor creates a new Bitcoin predictor
func NewPredictor() *Predictor {
	return &Predictor{
		ShortEMA:  9,
		LongEMA:   21,
		RSIPeriod: 14,
		BBPeriod:  20,
		BBStdDev:  2.0,
	}
}

// CalculateEMA calculates Exponential Moving Average
func (p *Predictor) CalculateEMA(prices []float64, period int) []float64 {
	if len(prices) == 0 {
		return []float64{}
	}

	ema := make([]float64, len(prices))
	multiplier := 2.0 / float64(period+1)

	// First EMA is SMA
	sum := 0.0
	for i := 0; i < period && i < len(prices); i++ {
		sum += prices[i]
	}
	ema[period-1] = sum / float64(period)

	// Calculate EMA for rest
	for i := period; i < len(prices); i++ {
		ema[i] = (prices[i]-ema[i-1])*multiplier + ema[i-1]
	}

	return ema
}

// CalculateRSI calculates Relative Strength Index
func (p *Predictor) CalculateRSI(prices []float64, period int) []float64 {
	if len(prices) < period+1 {
		return []float64{}
	}

	rsi := make([]float64, len(prices))
	gains := make([]float64, len(prices))
	losses := make([]float64, len(prices))

	// Calculate price changes
	for i := 1; i < len(prices); i++ {
		change := prices[i] - prices[i-1]
		if change > 0 {
			gains[i] = change
		} else {
			losses[i] = -change
		}
	}

	// Calculate average gain and loss
	avgGain := 0.0
	avgLoss := 0.0
	for i := 1; i <= period; i++ {
		avgGain += gains[i]
		avgLoss += losses[i]
	}
	avgGain /= float64(period)
	avgLoss /= float64(period)

	// Calculate RSI
	for i := period; i < len(prices); i++ {
		if avgLoss == 0 {
			rsi[i] = 100
		} else {
			rs := avgGain / avgLoss
			rsi[i] = 100 - (100 / (1 + rs))
		}

		// Smooth for next iteration
		avgGain = (avgGain*float64(period-1) + gains[i]) / float64(period)
		avgLoss = (avgLoss*float64(period-1) + losses[i]) / float64(period)
	}

	return rsi
}

// CalculateMACD calculates Moving Average Convergence Divergence
func (p *Predictor) CalculateMACD(prices []float64) ([]float64, []float64, []float64) {
	ema12 := p.CalculateEMA(prices, 12)
	ema26 := p.CalculateEMA(prices, 26)

	macd := make([]float64, len(prices))
	for i := range prices {
		if i >= 26 {
			macd[i] = ema12[i] - ema26[i]
		}
	}

	signal := p.CalculateEMA(macd, 9)
	histogram := make([]float64, len(prices))
	for i := range prices {
		histogram[i] = macd[i] - signal[i]
	}

	return macd, signal, histogram
}

// CalculateFibonacciLevels calculates Fibonacci retracement levels
func (p *Predictor) CalculateFibonacciLevels(candles []OHLCV, lookback int) []FibLevel {
	if len(candles) < lookback {
		lookback = len(candles)
	}

	recent := candles[len(candles)-lookback:]

	// Find highest high and lowest low in the lookback period
	high := recent[0].High
	low := recent[0].Low

	for _, c := range recent {
		if c.High > high {
			high = c.High
		}
		if c.Low < low {
			low = c.Low
		}
	}

	diff := high - low

	// Calculate Fibonacci levels (retracement from high)
	levels := []FibLevel{
		{0.0, high},
		{0.236, high - (diff * 0.236)},
		{0.382, high - (diff * 0.382)},
		{0.5, high - (diff * 0.5)},
		{0.618, high - (diff * 0.618)},  // Golden ratio
		{0.786, high - (diff * 0.786)},
		{1.0, low},
	}

	return levels
}

// CalculateBollingerBands calculates Bollinger Bands
func (p *Predictor) CalculateBollingerBands(prices []float64) ([]float64, []float64, []float64) {
	period := p.BBPeriod
	middle := make([]float64, len(prices))
	upper := make([]float64, len(prices))
	lower := make([]float64, len(prices))

	// Calculate SMA (middle band)
	for i := period - 1; i < len(prices); i++ {
		sum := 0.0
		for j := 0; j < period; j++ {
			sum += prices[i-j]
		}
		middle[i] = sum / float64(period)

		// Calculate standard deviation
		variance := 0.0
		for j := 0; j < period; j++ {
			diff := prices[i-j] - middle[i]
			variance += diff * diff
		}
		stdDev := math.Sqrt(variance / float64(period))

		// Calculate upper and lower bands
		upper[i] = middle[i] + (p.BBStdDev * stdDev)
		lower[i] = middle[i] - (p.BBStdDev * stdDev)
	}

	return upper, middle, lower
}

// CalculateATR calculates Average True Range
func (p *Predictor) CalculateATR(candles []OHLCV, period int) []float64 {
	if len(candles) < 2 {
		return []float64{}
	}

	atr := make([]float64, len(candles))
	trueRanges := make([]float64, len(candles))

	// Calculate True Range for each candle
	for i := 1; i < len(candles); i++ {
		high := candles[i].High
		low := candles[i].Low
		prevClose := candles[i-1].Close

		tr1 := high - low
		tr2 := math.Abs(high - prevClose)
		tr3 := math.Abs(low - prevClose)

		trueRanges[i] = math.Max(tr1, math.Max(tr2, tr3))
	}

	// Calculate initial ATR using SMA
	sum := 0.0
	for i := 1; i <= period; i++ {
		sum += trueRanges[i]
	}
	atr[period] = sum / float64(period)

	// Calculate subsequent ATR using smoothing
	for i := period + 1; i < len(candles); i++ {
		atr[i] = ((atr[i-1] * float64(period-1)) + trueRanges[i]) / float64(period)
	}

	return atr
}

// CalculateStochastic calculates Stochastic Oscillator
func (p *Predictor) CalculateStochastic(candles []OHLCV, period int) ([]float64, []float64) {
	k := make([]float64, len(candles))
	d := make([]float64, len(candles))

	for i := period - 1; i < len(candles); i++ {
		// Find highest high and lowest low in period
		high := candles[i-period+1].High
		low := candles[i-period+1].Low

		for j := i - period + 1; j <= i; j++ {
			if candles[j].High > high {
				high = candles[j].High
			}
			if candles[j].Low < low {
				low = candles[j].Low
			}
		}

		// Calculate %K
		if high != low {
			k[i] = ((candles[i].Close - low) / (high - low)) * 100
		}
	}

	// Calculate %D (3-period SMA of %K)
	for i := period + 1; i < len(candles); i++ {
		d[i] = (k[i] + k[i-1] + k[i-2]) / 3
	}

	return k, d
}

// FindFibSupport finds nearest Fibonacci support level
func (p *Predictor) FindFibSupport(price float64, levels []FibLevel) *FibLevel {
	var nearest *FibLevel
	minDist := math.MaxFloat64

	for i := range levels {
		if levels[i].Price < price {
			dist := price - levels[i].Price
			if dist < minDist {
				minDist = dist
				nearest = &levels[i]
			}
		}
	}

	return nearest
}

// FindFibResistance finds nearest Fibonacci resistance level
func (p *Predictor) FindFibResistance(price float64, levels []FibLevel) *FibLevel {
	var nearest *FibLevel
	minDist := math.MaxFloat64

	for i := range levels {
		if levels[i].Price > price {
			dist := levels[i].Price - price
			if dist < minDist {
				minDist = dist
				nearest = &levels[i]
			}
		}
	}

	return nearest
}

// Predict generates a trading signal based on technical indicators
func (p *Predictor) Predict(candles []OHLCV) *Signal {
	if len(candles) < 50 {
		return &Signal{Action: "HOLD", Confidence: 0, Timestamp: time.Now()}
	}

	// Extract closing prices
	closes := make([]float64, len(candles))
	for i, c := range candles {
		closes[i] = c.Close
	}

	// Calculate all indicators
	shortEMA := p.CalculateEMA(closes, p.ShortEMA)
	longEMA := p.CalculateEMA(closes, p.LongEMA)
	ema20 := p.CalculateEMA(closes, 20)
	ema50 := p.CalculateEMA(closes, 50)
	rsi := p.CalculateRSI(closes, p.RSIPeriod)
	macd, macdSignal, macdHist := p.CalculateMACD(closes)
	upperBB, middleBB, lowerBB := p.CalculateBollingerBands(closes)
	fibLevels := p.CalculateFibonacciLevels(candles, 50)
	stochK, stochD := p.CalculateStochastic(candles, 14)
	atr := p.CalculateATR(candles, 14)

	// Get latest values
	idx := len(closes) - 1
	currentPrice := closes[idx]
	currentShortEMA := shortEMA[idx]
	currentLongEMA := longEMA[idx]
	currentEMA20 := ema20[idx]
	currentEMA50 := ema50[idx]
	currentRSI := rsi[idx]
	currentMACDHist := macdHist[idx]
	currentStochK := stochK[idx]
	currentStochD := stochD[idx]
	currentATR := atr[idx]

	// Calculate volume metrics
	currentVolume := candles[idx].Volume
	avgVolume := 0.0
	volPeriod := 20
	if len(candles) >= volPeriod {
		for i := len(candles) - volPeriod; i < len(candles); i++ {
			avgVolume += candles[i].Volume
		}
		avgVolume /= float64(volPeriod)
	}

	// Decision logic with weighted signals
	buySignals := 0
	sellSignals := 0

	// EMA Crossover (Strong signal - weight 3)
	if idx > 0 {
		prevShortEMA := shortEMA[idx-1]
		prevLongEMA := longEMA[idx-1]

		// Golden Cross (bullish)
		if prevShortEMA <= prevLongEMA && currentShortEMA > currentLongEMA {
			buySignals += 3
		}
		// Death Cross (bearish)
		if prevShortEMA >= prevLongEMA && currentShortEMA < currentLongEMA {
			sellSignals += 3
		}
	}

	// RSI (Medium signal - weight 2)
	if currentRSI < 30 {
		buySignals += 2 // Oversold
	} else if currentRSI > 70 {
		sellSignals += 2 // Overbought
	} else if currentRSI > 30 && currentRSI < 40 {
		buySignals++ // Moderately oversold
	} else if currentRSI > 60 && currentRSI < 70 {
		sellSignals++ // Moderately overbought
	}

	// MACD Histogram (Strong signal - weight 3)
	if idx > 0 {
		prevHist := macdHist[idx-1]
		if prevHist < 0 && currentMACDHist > 0 {
			buySignals += 3 // MACD crossing above signal
		} else if prevHist > 0 && currentMACDHist < 0 {
			sellSignals += 3 // MACD crossing below signal
		} else if currentMACDHist > 0 {
			buySignals++ // MACD positive
		} else if currentMACDHist < 0 {
			sellSignals++ // MACD negative
		}
	}

	// Bollinger Bands (Medium signal - weight 2)
	if idx > 0 && upperBB[idx] > 0 && lowerBB[idx] > 0 {
		bbWidth := upperBB[idx] - lowerBB[idx]
		upperDist := upperBB[idx] - currentPrice
		lowerDist := currentPrice - lowerBB[idx]

		if lowerDist < bbWidth*0.1 {
			buySignals += 2 // Price near lower band
		} else if upperDist < bbWidth*0.1 {
			sellSignals += 2 // Price near upper band
		}
	}

	// Fibonacci Retracements (Medium signal - weight 2)
	fibSupport := p.FindFibSupport(currentPrice, fibLevels)
	fibResistance := p.FindFibResistance(currentPrice, fibLevels)

	if fibSupport != nil {
		supportDist := currentPrice - fibSupport.Price
		if supportDist < currentATR*0.5 {
			// Price near Fibonacci support (golden ratio levels get bonus)
			if fibSupport.Level == 0.618 || fibSupport.Level == 0.382 {
				buySignals += 3 // Golden ratio support
			} else {
				buySignals += 2
			}
		}
	}

	if fibResistance != nil {
		resistanceDist := fibResistance.Price - currentPrice
		if resistanceDist < currentATR*0.5 {
			// Price near Fibonacci resistance (golden ratio levels get bonus)
			if fibResistance.Level == 0.618 || fibResistance.Level == 0.382 {
				sellSignals += 3 // Golden ratio resistance
			} else {
				sellSignals += 2
			}
		}
	}

	// Stochastic Oscillator (Medium signal - weight 2)
	if currentStochK > 0 && currentStochD > 0 {
		if currentStochK < 20 && currentStochD < 20 {
			buySignals += 2 // Oversold
		} else if currentStochK > 80 && currentStochD > 80 {
			sellSignals += 2 // Overbought
		}

		// Stochastic crossover
		if idx > 1 && stochK[idx-1] > 0 && stochD[idx-1] > 0 {
			if stochK[idx-1] < stochD[idx-1] && currentStochK > currentStochD {
				buySignals++ // Bullish crossover
			} else if stochK[idx-1] > stochD[idx-1] && currentStochK < currentStochD {
				sellSignals++ // Bearish crossover
			}
		}
	}

	// Price vs EMA (Weak signal - weight 1)
	if currentPrice > currentLongEMA {
		buySignals++
	} else {
		sellSignals++
	}

	// Trend strength (using EMA distance)
	emaDist := math.Abs(currentShortEMA - currentLongEMA)
	if emaDist > currentATR*2 {
		// Strong trend confirmation
		if currentShortEMA > currentLongEMA {
			buySignals++
		} else {
			sellSignals++
		}
	}

	// Candlestick Pattern Analysis (RE-ENABLED with trend context)
	// Patterns now weighted by trend: reversal patterns stronger, continuation weaker
	patterns := DetectCandlestickPatterns(candles)
	patternBuy, patternSell := GetPatternSignal(patterns, candles)

	// Convert pattern signals to heavily weighted integers
	if patternBuy > 0 {
		patternBuyWeight := int(math.Min(patternBuy*10, 15)) // Max 15 from patterns
		buySignals += patternBuyWeight
	}
	if patternSell > 0 {
		patternSellWeight := int(math.Min(patternSell*10, 15)) // Max 15 from patterns
		sellSignals += patternSellWeight
	}

	// Determine action and confidence
	// Lower threshold to be more aggressive (changed from 5 to 3)
	totalSignals := buySignals + sellSignals
	action := "HOLD"
	confidence := 0.0

	// Strong candlestick patterns can trigger trades on their own
	if patternBuy > 0.2 && buySignals > sellSignals {
		action = "BUY"
		confidence = float64(buySignals) / float64(totalSignals)
	} else if patternSell > 0.2 && sellSignals > buySignals {
		action = "SELL"
		confidence = float64(sellSignals) / float64(totalSignals)
	} else if buySignals > sellSignals && buySignals >= 1 {
		action = "BUY"
		confidence = float64(buySignals) / float64(totalSignals)
	} else if sellSignals > buySignals && sellSignals >= 1 {
		action = "SELL"
		confidence = float64(sellSignals) / float64(totalSignals)
	} else if totalSignals > 0 {
		// Tie-breaker: use short-term EMA direction
		if currentPrice > currentShortEMA {
			action = "BUY"
		} else {
			action = "SELL"
		}
		confidence = 0.5 // 50% confidence for tie-breaker
	}

	return &Signal{
		Action:     action,
		Confidence: confidence,
		Price:      currentPrice,
		Timestamp:  time.Now(),
		Indicators: map[string]float64{
			"RSI":           currentRSI,
			"ShortEMA":      currentShortEMA,
			"LongEMA":       currentLongEMA,
			"EMA20":         currentEMA20,
			"EMA50":         currentEMA50,
			"MACD":          macd[idx],
			"MACDSignal":    macdSignal[idx],
			"MACD_Signal":   macdSignal[idx], // Alias for learned_model.go
			"MACDHist":      currentMACDHist,
			"BB_Upper":      upperBB[idx],
			"BB_Middle":     middleBB[idx],
			"BB_Lower":      lowerBB[idx],
			"Stoch_K":       currentStochK,
			"Stoch_D":       currentStochD,
			"ATR":           currentATR,
			"Volume":        currentVolume,
			"AvgVolume":     avgVolume,
			"BuySignals":    float64(buySignals),
			"SellSignals":   float64(sellSignals),
			"PatternBuy":    patternBuy,
			"PatternSell":   patternSell,
			"PatternCount":  float64(len(patterns)),
		},
	}
}

// CalculateStopLoss calculates stop loss price
func (p *Predictor) CalculateStopLoss(entryPrice float64, position string, atrMultiplier float64) float64 {
	// Simple percentage-based stop loss
	stopLossPercent := 0.02 // 2% stop loss

	if position == "LONG" {
		return entryPrice * (1 - stopLossPercent)
	}
	return entryPrice * (1 + stopLossPercent)
}

// CalculateTakeProfit calculates take profit price
func (p *Predictor) CalculateTakeProfit(entryPrice float64, position string, riskRewardRatio float64) float64 {
	stopLossPercent := 0.02
	takeProfitPercent := stopLossPercent * riskRewardRatio

	if position == "LONG" {
		return entryPrice * (1 + takeProfitPercent)
	}
	return entryPrice * (1 - takeProfitPercent)
}

// CalculateVolatility calculates price volatility using standard deviation
func (p *Predictor) CalculateVolatility(prices []float64, period int) float64 {
	if len(prices) < period {
		return 0
	}

	recent := prices[len(prices)-period:]
	mean := 0.0
	for _, p := range recent {
		mean += p
	}
	mean /= float64(period)

	variance := 0.0
	for _, p := range recent {
		variance += math.Pow(p-mean, 2)
	}
	variance /= float64(period)

	return math.Sqrt(variance)
}

// BacktestStrategy backtests the strategy on historical data
func (p *Predictor) BacktestStrategy(candles []OHLCV, initialBalance float64) map[string]interface{} {
	balance := initialBalance
	position := 0.0
	entryPrice := 0.0
	trades := 0
	wins := 0
	losses := 0
	totalProfit := 0.0

	for i := 50; i < len(candles); i++ {
		signal := p.Predict(candles[:i])

		if signal.Action == "BUY" && position == 0 && signal.Confidence > 0.6 {
			// Enter long position
			entryPrice = candles[i].Close
			position = balance / entryPrice
			trades++
		} else if signal.Action == "SELL" && position > 0 {
			// Exit long position
			exitPrice := candles[i].Close
			profit := (exitPrice - entryPrice) * position
			balance += profit
			totalProfit += profit

			if profit > 0 {
				wins++
			} else {
				losses++
			}

			position = 0
		}
	}

	// Close any open position
	if position > 0 {
		exitPrice := candles[len(candles)-1].Close
		profit := (exitPrice - entryPrice) * position
		balance += profit
		totalProfit += profit
		if profit > 0 {
			wins++
		} else {
			losses++
		}
	}

	winRate := 0.0
	if trades > 0 {
		winRate = float64(wins) / float64(trades)
	}

	return map[string]interface{}{
		"initial_balance": initialBalance,
		"final_balance":   balance,
		"total_profit":    totalProfit,
		"profit_percent":  ((balance - initialBalance) / initialBalance) * 100,
		"total_trades":    trades,
		"wins":            wins,
		"losses":          losses,
		"win_rate":        winRate,
	}
}

// String formats a signal for display
func (s *Signal) String() string {
	return fmt.Sprintf("Signal: %s (%.2f%% confidence) @ $%.2f\nRSI: %.2f | EMA: %.2f/%.2f | MACD: %.4f",
		s.Action, s.Confidence*100, s.Price,
		s.Indicators["RSI"], s.Indicators["ShortEMA"], s.Indicators["LongEMA"], s.Indicators["MACDHist"])
}
