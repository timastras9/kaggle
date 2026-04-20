// pkg/crypto/candlestick_patterns.go
// Candlestick pattern recognition for trading signals
package crypto

import "math"

// CandlestickPattern represents a detected candlestick pattern
type CandlestickPattern struct {
	Name       string  // Pattern name
	Type       string  // "BULLISH", "BEARISH", "NEUTRAL"
	Strength   float64 // Signal strength 0.0 to 1.0
	Confidence float64 // Pattern confidence
}

// DetectCandlestickPatterns analyzes candles and returns detected patterns
func DetectCandlestickPatterns(candles []OHLCV) []CandlestickPattern {
	if len(candles) < 3 {
		return nil
	}

	patterns := make([]CandlestickPattern, 0)

	// Get the last few candles for analysis
	last := candles[len(candles)-1]
	prev := candles[len(candles)-2]

	var prevPrev OHLCV
	if len(candles) >= 3 {
		prevPrev = candles[len(candles)-3]
	}

	// Calculate candle properties
	lastBody := math.Abs(last.Close - last.Open)
	lastRange := last.High - last.Low
	lastUpperWick := last.High - math.Max(last.Open, last.Close)
	lastLowerWick := math.Min(last.Open, last.Close) - last.Low

	prevBody := math.Abs(prev.Close - prev.Open)
	prevRange := prev.High - prev.Low

	// Prevent division by zero
	if lastRange == 0 {
		lastRange = 0.0001
	}
	if prevRange == 0 {
		prevRange = 0.0001
	}

	// ===== BULLISH PATTERNS =====

	// 1. Hammer (bullish reversal at bottom)
	// Small body at top, long lower wick, little/no upper wick
	if lastBody < lastRange*0.3 && // Small body
		lastLowerWick > lastBody*2 && // Long lower wick
		lastUpperWick < lastBody*0.5 && // Small upper wick
		last.Close > last.Open { // Green candle
		patterns = append(patterns, CandlestickPattern{
			Name:       "Hammer",
			Type:       "BULLISH",
			Strength:   0.7,
			Confidence: lastLowerWick / lastRange,
		})
	}

	// 2. Bullish Engulfing
	// Current green candle completely engulfs previous red candle
	if prev.Close < prev.Open && // Previous was red
		last.Close > last.Open && // Current is green
		last.Open < prev.Close && // Opens below prev close
		last.Close > prev.Open { // Closes above prev open
		strength := lastBody / prevBody
		if strength > 1 {
			strength = math.Min(strength/2, 1.0)
		}
		patterns = append(patterns, CandlestickPattern{
			Name:       "Bullish Engulfing",
			Type:       "BULLISH",
			Strength:   0.8,
			Confidence: strength,
		})
	}

	// 3. Morning Star (3-candle bullish reversal)
	if len(candles) >= 3 {
		if prevPrev.Close < prevPrev.Open && // First: big red
			math.Abs(prev.Close-prev.Open) < prevBody*0.3 && // Second: small body (star)
			last.Close > last.Open && // Third: big green
			last.Close > (prevPrev.Open+prevPrev.Close)/2 { // Closes above midpoint of first
			patterns = append(patterns, CandlestickPattern{
				Name:       "Morning Star",
				Type:       "BULLISH",
				Strength:   0.85,
				Confidence: 0.8,
			})
		}
	}

	// 4. Inverted Hammer (bullish after downtrend)
	if lastBody < lastRange*0.3 && // Small body
		lastUpperWick > lastBody*2 && // Long upper wick
		lastLowerWick < lastBody*0.5 && // Small lower wick
		prev.Close < prev.Open { // After a red candle
		patterns = append(patterns, CandlestickPattern{
			Name:       "Inverted Hammer",
			Type:       "BULLISH",
			Strength:   0.6,
			Confidence: lastUpperWick / lastRange,
		})
	}

	// 5. Three White Soldiers
	if len(candles) >= 3 {
		if prevPrev.Close > prevPrev.Open && // All three green
			prev.Close > prev.Open &&
			last.Close > last.Open &&
			prev.Open > prevPrev.Open && prev.Close > prevPrev.Close && // Each higher
			last.Open > prev.Open && last.Close > prev.Close {
			patterns = append(patterns, CandlestickPattern{
				Name:       "Three White Soldiers",
				Type:       "BULLISH",
				Strength:   0.9,
				Confidence: 0.85,
			})
		}
	}

	// 6. Piercing Line
	if prev.Close < prev.Open && // Previous red
		last.Close > last.Open && // Current green
		last.Open < prev.Low && // Opens below prev low
		last.Close > (prev.Open+prev.Close)/2 { // Closes above prev midpoint
		patterns = append(patterns, CandlestickPattern{
			Name:       "Piercing Line",
			Type:       "BULLISH",
			Strength:   0.7,
			Confidence: 0.75,
		})
	}

	// ===== BEARISH PATTERNS =====

	// 7. Shooting Star (bearish reversal at top)
	if lastBody < lastRange*0.3 && // Small body
		lastUpperWick > lastBody*2 && // Long upper wick
		lastLowerWick < lastBody*0.5 && // Small lower wick
		last.Close < last.Open { // Red candle
		patterns = append(patterns, CandlestickPattern{
			Name:       "Shooting Star",
			Type:       "BEARISH",
			Strength:   0.7,
			Confidence: lastUpperWick / lastRange,
		})
	}

	// 8. Bearish Engulfing
	if prev.Close > prev.Open && // Previous was green
		last.Close < last.Open && // Current is red
		last.Open > prev.Close && // Opens above prev close
		last.Close < prev.Open { // Closes below prev open
		strength := lastBody / prevBody
		if strength > 1 {
			strength = math.Min(strength/2, 1.0)
		}
		patterns = append(patterns, CandlestickPattern{
			Name:       "Bearish Engulfing",
			Type:       "BEARISH",
			Strength:   0.8,
			Confidence: strength,
		})
	}

	// 9. Evening Star (3-candle bearish reversal)
	if len(candles) >= 3 {
		if prevPrev.Close > prevPrev.Open && // First: big green
			math.Abs(prev.Close-prev.Open) < prevBody*0.3 && // Second: small body (star)
			last.Close < last.Open && // Third: big red
			last.Close < (prevPrev.Open+prevPrev.Close)/2 { // Closes below midpoint of first
			patterns = append(patterns, CandlestickPattern{
				Name:       "Evening Star",
				Type:       "BEARISH",
				Strength:   0.85,
				Confidence: 0.8,
			})
		}
	}

	// 10. Hanging Man (bearish after uptrend)
	if lastBody < lastRange*0.3 && // Small body
		lastLowerWick > lastBody*2 && // Long lower wick
		lastUpperWick < lastBody*0.5 && // Small upper wick
		prev.Close > prev.Open { // After a green candle
		patterns = append(patterns, CandlestickPattern{
			Name:       "Hanging Man",
			Type:       "BEARISH",
			Strength:   0.6,
			Confidence: lastLowerWick / lastRange,
		})
	}

	// 11. Three Black Crows
	if len(candles) >= 3 {
		if prevPrev.Close < prevPrev.Open && // All three red
			prev.Close < prev.Open &&
			last.Close < last.Open &&
			prev.Open < prevPrev.Open && prev.Close < prevPrev.Close && // Each lower
			last.Open < prev.Open && last.Close < prev.Close {
			patterns = append(patterns, CandlestickPattern{
				Name:       "Three Black Crows",
				Type:       "BEARISH",
				Strength:   0.9,
				Confidence: 0.85,
			})
		}
	}

	// 12. Dark Cloud Cover
	if prev.Close > prev.Open && // Previous green
		last.Close < last.Open && // Current red
		last.Open > prev.High && // Opens above prev high
		last.Close < (prev.Open+prev.Close)/2 { // Closes below prev midpoint
		patterns = append(patterns, CandlestickPattern{
			Name:       "Dark Cloud Cover",
			Type:       "BEARISH",
			Strength:   0.7,
			Confidence: 0.75,
		})
	}

	// ===== NEUTRAL/INDECISION PATTERNS =====

	// 13. Doji (indecision)
	if lastBody < lastRange*0.1 { // Very small body
		dojiType := "Doji"
		strength := 0.5

		// Long-legged Doji
		if lastUpperWick > lastRange*0.3 && lastLowerWick > lastRange*0.3 {
			dojiType = "Long-Legged Doji"
			strength = 0.6
		}
		// Dragonfly Doji (bullish)
		if lastLowerWick > lastRange*0.6 && lastUpperWick < lastRange*0.1 {
			dojiType = "Dragonfly Doji"
			patterns = append(patterns, CandlestickPattern{
				Name:       dojiType,
				Type:       "BULLISH",
				Strength:   0.65,
				Confidence: 0.7,
			})
			return patterns
		}
		// Gravestone Doji (bearish)
		if lastUpperWick > lastRange*0.6 && lastLowerWick < lastRange*0.1 {
			dojiType = "Gravestone Doji"
			patterns = append(patterns, CandlestickPattern{
				Name:       dojiType,
				Type:       "BEARISH",
				Strength:   0.65,
				Confidence: 0.7,
			})
			return patterns
		}

		patterns = append(patterns, CandlestickPattern{
			Name:       dojiType,
			Type:       "NEUTRAL",
			Strength:   strength,
			Confidence: 1 - (lastBody / lastRange),
		})
	}

	// 14. Spinning Top
	if lastBody < lastRange*0.3 && // Small body
		lastUpperWick > lastBody && // Significant wicks
		lastLowerWick > lastBody {
		patterns = append(patterns, CandlestickPattern{
			Name:       "Spinning Top",
			Type:       "NEUTRAL",
			Strength:   0.4,
			Confidence: 0.6,
		})
	}

	return patterns
}

// GetPatternSignal returns buy/sell signals from candlestick patterns
// WITH TREND CONTEXT - patterns only count if they align with or reverse prevailing trend
func GetPatternSignal(patterns []CandlestickPattern, candles []OHLCV) (buySignal, sellSignal float64) {
	if len(candles) < 50 {
		return 0, 0
	}

	// Determine trend: compare recent price to EMA50
	recentPrices := make([]float64, 50)
	for i := 0; i < 50; i++ {
		recentPrices[i] = candles[len(candles)-50+i].Close
	}

	// Simple EMA50 calculation
	ema := recentPrices[0]
	multiplier := 2.0 / 51.0
	for _, price := range recentPrices[1:] {
		ema = (price-ema)*multiplier + ema
	}

	currentPrice := candles[len(candles)-1].Close
	inUptrend := currentPrice > ema
	inDowntrend := currentPrice < ema

	for _, p := range patterns {
		signal := p.Strength * p.Confidence

		switch p.Type {
		case "BULLISH":
			// Bullish patterns count more in downtrends (reversal) or uptrends (continuation)
			if inDowntrend {
				buySignal += signal * 1.5 // Reversal patterns stronger
			} else if inUptrend {
				buySignal += signal * 0.8 // Continuation patterns weaker
			}
		case "BEARISH":
			// Bearish patterns count more in uptrends (reversal) or downtrends (continuation)
			if inUptrend {
				sellSignal += signal * 1.5 // Reversal patterns stronger
			} else if inDowntrend {
				sellSignal += signal * 0.8 // Continuation patterns weaker
			}
		}
	}
	return
}

// FormatPatterns returns a string description of detected patterns
func FormatPatterns(patterns []CandlestickPattern) string {
	if len(patterns) == 0 {
		return "No patterns detected"
	}

	result := ""
	for i, p := range patterns {
		if i > 0 {
			result += ", "
		}
		result += p.Name
	}
	return result
}
