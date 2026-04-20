// pkg/crypto/learned_model.go
// AI Trading Model - Learns and adapts from market data
package crypto

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sync"
	"time"
)

// LearnedModel stores the AI's learned trading knowledge
type LearnedModel struct {
	mu sync.RWMutex

	// Pattern success tracking
	PatternStats map[string]*PatternStat `json:"pattern_stats"`

	// Indicator thresholds learned from successful trades
	RSIOversold     float64 `json:"rsi_oversold"`
	RSIOverbought   float64 `json:"rsi_overbought"`
	MinConfidence   float64 `json:"min_confidence"`
	OptimalHoldTime int     `json:"optimal_hold_time_seconds"`

	// Overall performance
	TotalTrades    int     `json:"total_trades"`
	WinningTrades  int     `json:"winning_trades"`
	LosingTrades   int     `json:"losing_trades"`
	TotalProfit    float64 `json:"total_profit"`
	WinRate        float64 `json:"win_rate"`
	AvgWin         float64 `json:"avg_win"`
	AvgLoss        float64 `json:"avg_loss"`
	ProfitFactor   float64 `json:"profit_factor"`
	MaxDrawdown    float64 `json:"max_drawdown"`

	// Time-based patterns
	BestHours   []int `json:"best_trading_hours"`
	WorstHours  []int `json:"worst_trading_hours"`

	// Adaptive weights for indicators
	IndicatorWeights map[string]float64 `json:"indicator_weights"`

	// Training metadata
	LastTrainingTime time.Time `json:"last_training_time"`
	TrainingSessions int       `json:"training_sessions"`
	DataPoints       int       `json:"data_points"`

	// Exploration mode settings
	ExplorationTrades  int     `json:"exploration_trades"`  // Trades in exploration phase
	LearningTrades     int     `json:"learning_trades"`     // Trades in learning phase
	SessionTrades      int     `json:"session_trades"`      // Trades this session (resets)
	LossPenaltyMultiplier float64 `json:"loss_penalty_multiplier"` // Current penalty multiplier

	// Version for model updates
	Version string `json:"version"`
}

// LearningPhase represents the current learning phase
type LearningPhase int

const (
	PhaseExploration LearningPhase = iota // Take risky trades, learn from mistakes
	PhaseLearning                          // Moderate risk, building knowledge
	PhaseExploitation                      // Use learned knowledge, minimize risk
)

// PatternStat tracks success rate of a candlestick pattern
type PatternStat struct {
	Name          string  `json:"name"`
	Occurrences   int     `json:"occurrences"`
	Successes     int     `json:"successes"`
	Failures      int     `json:"failures"`
	SuccessRate   float64 `json:"success_rate"`
	AvgProfit     float64 `json:"avg_profit"`
	AvgLoss       float64 `json:"avg_loss"`
	TotalProfit   float64 `json:"total_profit"`
	LastSeen      time.Time `json:"last_seen"`
	Reliability   float64 `json:"reliability"` // Confidence in this pattern
}

// TradeResult represents the outcome of a trade for learning
type TradeResult struct {
	Timestamp      time.Time          `json:"timestamp"`
	EntryPrice     float64            `json:"entry_price"`
	ExitPrice      float64            `json:"exit_price"`
	Profit         float64            `json:"profit"`
	ProfitPercent  float64            `json:"profit_percent"`
	HoldTime       int                `json:"hold_time_seconds"`
	Action         string             `json:"action"`
	Patterns       []string           `json:"patterns"`
	Indicators     map[string]float64 `json:"indicators"`
	Success        bool               `json:"success"`
}

// NewLearnedModel creates a new model with default values
func NewLearnedModel() *LearnedModel {
	return &LearnedModel{
		PatternStats:     make(map[string]*PatternStat),
		RSIOversold:      30.0,
		RSIOverbought:    70.0,
		MinConfidence:    0.65,
		OptimalHoldTime:  300, // 5 minutes default
		IndicatorWeights: map[string]float64{
			"RSI":           2.0,
			"EMA":           3.0,
			"MACD":          3.0,
			"BollingerBands": 2.0,
			"Fibonacci":     2.0,
			"Stochastic":    2.0,
			"Candlestick":   3.0,
		},
		BestHours:           []int{9, 10, 14, 15}, // Default best hours
		WorstHours:          []int{0, 1, 2, 3},    // Default worst hours
		ExplorationTrades:   100,                  // First 100 trades: exploration
		LearningTrades:      500,                  // Next 400 trades: learning
		LossPenaltyMultiplier: 1.0,
		Version:             "1.0.0",
	}
}

// GetLearningPhase returns the current learning phase based on session trades
func (m *LearnedModel) GetLearningPhase() LearningPhase {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.SessionTrades < m.ExplorationTrades {
		return PhaseExploration
	} else if m.SessionTrades < m.LearningTrades {
		return PhaseLearning
	}
	return PhaseExploitation
}

// GetPhaseConfig returns confidence threshold and loss penalty for current phase
func (m *LearnedModel) GetPhaseConfig() (minConf float64, lossPenalty float64, phaseName string) {
	phase := m.GetLearningPhase()

	switch phase {
	case PhaseExploration:
		// Aggressive: low threshold, very heavy penalties for mistakes
		return 0.35, 5.0, "EXPLORATION"
	case PhaseLearning:
		// Moderate: medium threshold, heavy penalties
		return 0.50, 3.0, "LEARNING"
	default:
		// Conservative: high threshold, increased penalties
		return 0.60, 1.5, "EXPLOITATION"
	}
}

// ResetSession resets session trades for a new exploration cycle
func (m *LearnedModel) ResetSession() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.SessionTrades = 0
}

// LoadModel loads a learned model from file
func LoadModel(path string) (*LearnedModel, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return NewLearnedModel(), nil
		}
		return nil, err
	}

	var model LearnedModel
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, err
	}

	if model.PatternStats == nil {
		model.PatternStats = make(map[string]*PatternStat)
	}
	if model.IndicatorWeights == nil {
		model.IndicatorWeights = make(map[string]float64)
	}

	return &model, nil
}

// Save saves the model to file
func (m *LearnedModel) Save(path string) error {
	m.mu.RLock()
	defer m.mu.RUnlock()

	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(path, data, 0644)
}

// RecordTrade records a trade result and updates the model
func (m *LearnedModel) RecordTrade(result TradeResult) {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.TotalTrades++
	m.DataPoints++
	m.SessionTrades++ // Track session progress for exploration phases

	if result.Success {
		m.WinningTrades++
		m.TotalProfit += result.ProfitPercent
		m.AvgWin = (m.AvgWin*float64(m.WinningTrades-1) + result.ProfitPercent) / float64(m.WinningTrades)
	} else {
		m.LosingTrades++
		m.TotalProfit += result.ProfitPercent // Will be negative
		m.AvgLoss = (m.AvgLoss*float64(m.LosingTrades-1) + math.Abs(result.ProfitPercent)) / float64(m.LosingTrades)
	}

	// Update win rate
	if m.TotalTrades > 0 {
		m.WinRate = float64(m.WinningTrades) / float64(m.TotalTrades)
	}

	// Update profit factor
	if m.AvgLoss > 0 {
		totalWins := m.AvgWin * float64(m.WinningTrades)
		totalLosses := m.AvgLoss * float64(m.LosingTrades)
		if totalLosses > 0 {
			m.ProfitFactor = totalWins / totalLosses
		}
	}

	// Update pattern statistics
	for _, patternName := range result.Patterns {
		stat, exists := m.PatternStats[patternName]
		if !exists {
			stat = &PatternStat{Name: patternName}
			m.PatternStats[patternName] = stat
		}

		stat.Occurrences++
		stat.LastSeen = result.Timestamp

		if result.Success {
			stat.Successes++
			stat.TotalProfit += result.ProfitPercent
			stat.AvgProfit = (stat.AvgProfit*float64(stat.Successes-1) + result.ProfitPercent) / float64(stat.Successes)
		} else {
			stat.Failures++
			stat.AvgLoss = (stat.AvgLoss*float64(stat.Failures-1) + math.Abs(result.ProfitPercent)) / float64(stat.Failures)
		}

		// Update success rate
		stat.SuccessRate = float64(stat.Successes) / float64(stat.Occurrences)

		// Calculate reliability (considers sample size)
		// More occurrences = more reliable
		sampleConfidence := math.Min(float64(stat.Occurrences)/100.0, 1.0)
		stat.Reliability = stat.SuccessRate * sampleConfidence
	}

	// Learn optimal hold time from successful trades
	if result.Success && result.HoldTime > 0 {
		m.OptimalHoldTime = (m.OptimalHoldTime + result.HoldTime) / 2
	}

	// Track trading hour performance
	hour := result.Timestamp.Hour()
	m.updateHourStats(hour, result.Success)
}

// updateHourStats updates best/worst trading hours
func (m *LearnedModel) updateHourStats(hour int, success bool) {
	// Simple tracking - could be made more sophisticated
	if success {
		// Check if hour is not already in best hours
		found := false
		for _, h := range m.BestHours {
			if h == hour {
				found = true
				break
			}
		}
		if !found && len(m.BestHours) < 8 {
			m.BestHours = append(m.BestHours, hour)
		}
	}
}

// GetPatternWeight returns the learned weight for a pattern
func (m *LearnedModel) GetPatternWeight(patternName string) float64 {
	m.mu.RLock()
	defer m.mu.RUnlock()

	stat, exists := m.PatternStats[patternName]
	if !exists {
		return 1.0 // Default weight
	}

	// Weight based on reliability and success rate
	// High success rate + many samples = high weight
	if stat.Reliability > 0.7 {
		return 2.0
	} else if stat.Reliability > 0.5 {
		return 1.5
	} else if stat.Reliability < 0.3 {
		return 0.5
	}

	return 1.0
}

// ShouldTrade decides if we should trade based on learned patterns and learning phase
func (m *LearnedModel) ShouldTrade(signal *Signal, patterns []CandlestickPattern) (bool, string) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// CONFIRMATION COUNTER - require multiple signals to agree
	confirmations := 0
	reasons := []string{}

	// Get indicators safely
	if signal.Indicators == nil {
		return false, "no indicator data"
	}

	bbUpper := signal.Indicators["BB_Upper"]
	bbLower := signal.Indicators["BB_Lower"]
	bbMiddle := signal.Indicators["BB_Middle"]
	price := signal.Price
	rsi := signal.Indicators["RSI"]
	ema20 := signal.Indicators["EMA20"]
	ema50 := signal.Indicators["EMA50"]
	macd := signal.Indicators["MACD"]
	macdSignal := signal.Indicators["MACD_Signal"]
	volume := signal.Indicators["Volume"]
	avgVolume := signal.Indicators["AvgVolume"]
	stochK := signal.Indicators["Stoch_K"]
	stochD := signal.Indicators["Stoch_D"]

	// Calculate phase early for filters
	var phaseName string
	if m.SessionTrades < m.ExplorationTrades {
		phaseName = "EXPLORATION"
	} else if m.SessionTrades < m.LearningTrades {
		phaseName = "LEARNING"
	} else {
		phaseName = "EXPLOITATION"
	}

	// ============ FILTER 0: VOLATILITY CHECK ============
	// Block trades in low volatility (avoid time-outs)
	if bbUpper > 0 && bbLower > 0 && price > 0 {
		bbWidth := (bbUpper - bbLower) / price // Width as % of price
		if phaseName == "EXPLOITATION" && bbWidth < 0.01 { // Less than 1% BB width
			return false, fmt.Sprintf("low volatility (BB width %.2f%%)", bbWidth*100)
		}
	}

	// ============ FILTER 1: VOLUME CONFIRMATION ============
	// Add confirmation for high volume (but don't block on low volume)
	if avgVolume > 0 && volume > 0 {
		volumeRatio := volume / avgVolume
		if volumeRatio > 1.5 {
			confirmations++
			reasons = append(reasons, "high volume")
		}
	}

	// ============ FILTER 2: TREND ALIGNMENT (STRICT) ============
	// Never fight the trend in EXPLOITATION phase
	trendBullish := ema20 > ema50
	trendBearish := ema20 < ema50

	// HARD BLOCK counter-trend trades in exploitation
	if phaseName == "EXPLOITATION" {
		if signal.Action == "BUY" && !trendBullish {
			return false, "counter-trend BUY blocked (EMA20 < EMA50)"
		}
		if signal.Action == "SELL" && !trendBearish {
			return false, "counter-trend SELL blocked (EMA20 > EMA50)"
		}

		// EXTRA STRICT: Block SHORTs if price is rising strongly
		if signal.Action == "SELL" && ema20 > 0 && ema50 > 0 {
			emaRatio := (ema20 - ema50) / ema50
			if emaRatio > 0.001 { // EMA20 more than 0.1% above EMA50
				return false, fmt.Sprintf("strong uptrend detected (EMA20 %.1f%% above EMA50)", emaRatio*100)
			}
		}
	}

	// Give confirmation for trend alignment
	if signal.Action == "BUY" && trendBullish {
		confirmations++
		reasons = append(reasons, "with trend")
	}
	if signal.Action == "SELL" && trendBearish {
		confirmations++
		reasons = append(reasons, "with trend")
	}

	// ============ FILTER 3: MEAN REVERSION SIGNALS ============
	if bbUpper > 0 && bbLower > 0 && bbMiddle > 0 && price > 0 {
		bbWidth := bbUpper - bbLower
		if bbWidth > 0 {
			deviation := (price - bbMiddle) / (bbWidth / 2)

			if signal.Action == "BUY" {
				// Mean reversion BUY setup
				if deviation < -0.5 && rsi < 40 {
					confirmations++
					reasons = append(reasons, "BB oversold")
				}
			}

			if signal.Action == "SELL" {
				// Mean reversion SELL setup
				if deviation > 0.5 && rsi > 60 {
					confirmations++
					reasons = append(reasons, "BB overbought")
				}
			}
		}
	}

	// ============ FILTER 4: MOMENTUM CONFIRMATION ============
	// MACD histogram should confirm direction
	if macd != 0 && macdSignal != 0 {
		macdHist := macd - macdSignal
		if signal.Action == "BUY" && macdHist > 0 {
			confirmations++
			reasons = append(reasons, "MACD bullish")
		}
		if signal.Action == "SELL" && macdHist < 0 {
			confirmations++
			reasons = append(reasons, "MACD bearish")
		}
	}

	// ============ FILTER 5: STOCHASTIC CONFIRMATION ============
	if stochK > 0 && stochD > 0 {
		if signal.Action == "BUY" && stochK < 40 {
			confirmations++
			reasons = append(reasons, fmt.Sprintf("Stoch %.0f", stochK))
		}
		if signal.Action == "SELL" && stochK > 60 {
			confirmations++
			reasons = append(reasons, fmt.Sprintf("Stoch %.0f", stochK))
		}
	}

	// ============ FILTER 6: RSI CONFIRMATION ============
	if rsi > 0 {
		if signal.Action == "BUY" && rsi < 50 {
			confirmations++
			reasons = append(reasons, fmt.Sprintf("RSI %.0f", rsi))
		}
		if signal.Action == "SELL" && rsi > 50 {
			confirmations++
			reasons = append(reasons, fmt.Sprintf("RSI %.0f", rsi))
		}
	}

	// Calculate phase-based configuration (inline to avoid deadlock)
	var minConf float64
	var minConfirmations int
	// phaseName already declared above for early filters
	if m.SessionTrades < m.ExplorationTrades {
		// Exploration: very permissive to gather data
		minConf, minConfirmations = 0.30, 1
	} else if m.SessionTrades < m.LearningTrades {
		// Learning: moderate requirements
		minConf, minConfirmations = 0.45, 2
	} else {
		// Exploitation: only trade very high confidence setups
		minConf, minConfirmations = 0.75, 1
	}

	// Check minimum confidence based on phase
	// SHORT trades require higher confidence (they're riskier)
	requiredConf := minConf
	if signal.Action == "SELL" {
		requiredConf = minConf + 0.10 // SHORTs need 10% more confidence
	}

	if signal.Confidence < requiredConf {
		fmt.Printf("❌ BLOCKED: Confidence %.1f%% < %.0f%% required for %s %s\n",
			signal.Confidence*100, requiredConf*100, signal.Action, phaseName)
		return false, fmt.Sprintf("confidence too low for %s (need %.0f%%)", signal.Action, requiredConf*100)
	}

	// DEBUG: Show what confirmations we have
	fmt.Printf("📊 Signal check: %s %.1f%% conf | Phase: %s | Confirmations so far: %d (need %d)\n",
		signal.Action, signal.Confidence*100, phaseName, confirmations, minConfirmations)

	// ============ FILTER 7: RELIABLE PATTERN CONFIRMATION ============
	requiredSuccessRate := 0.55
	minOccurrences := 5
	if phaseName == "EXPLOITATION" {
		requiredSuccessRate = 0.60
		minOccurrences = 8
	}

	for _, p := range patterns {
		if stat, exists := m.PatternStats[p.Name]; exists {
			if stat.Occurrences >= minOccurrences && stat.SuccessRate > requiredSuccessRate {
				confirmations++
				reasons = append(reasons, fmt.Sprintf("pattern %s (%.0f%%)", p.Name, stat.SuccessRate*100))
				break
			}
		}
	}

	// Block if we have unreliable patterns with enough data
	for _, p := range patterns {
		if stat, exists := m.PatternStats[p.Name]; exists {
			if stat.Occurrences >= 10 && stat.SuccessRate < 0.45 {
				return false, fmt.Sprintf("pattern %s has bad track record (%.0f%% success)", p.Name, stat.SuccessRate*100)
			}
		}
	}

	// ============ FINAL DECISION: REQUIRE MINIMUM CONFIRMATIONS ============
	if confirmations < minConfirmations {
		// DEBUG: Print what we're missing
		fmt.Printf("❌ BLOCKED: %d/%d confirmations (need %d for %s) | Confidence: %.1f%% | Action: %s\n",
			confirmations, minConfirmations, minConfirmations, phaseName, signal.Confidence*100, signal.Action)
		return false, fmt.Sprintf("only %d/%d confirmations for %s phase", confirmations, minConfirmations, phaseName)
	}

	// Check trading hours
	hour := time.Now().Hour()
	for _, h := range m.WorstHours {
		if hour == h {
			return false, "bad trading hour"
		}
	}

	// Build reason string
	reasonStr := fmt.Sprintf("%d confirmations", confirmations)
	if len(reasons) > 0 {
		reasonStr += ": "
		for i, r := range reasons {
			if i > 0 {
				reasonStr += ", "
			}
			reasonStr += r
		}
	}

	return true, fmt.Sprintf("trade approved (%s) - %s", phaseName, reasonStr)
}

// GetAdaptiveSignal adjusts signal based on learned patterns
func (m *LearnedModel) GetAdaptiveSignal(signal *Signal, patterns []CandlestickPattern) *Signal {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Create a copy of the signal
	adaptedSignal := &Signal{
		Action:     signal.Action,
		Confidence: signal.Confidence,
		Price:      signal.Price,
		Timestamp:  signal.Timestamp,
		Indicators: make(map[string]float64),
	}

	// Copy indicators
	for k, v := range signal.Indicators {
		adaptedSignal.Indicators[k] = v
	}

	// ═══════════════════════════════════════════════════════════
	// CONFIDENCE SCORING SYSTEM
	// Instead of blocking trades, adjust confidence based on quality signals
	// ═══════════════════════════════════════════════════════════

	// STEP 0: Block trades with known bad patterns
	// If any pattern has poor success rate (<43%), block the trade entirely
	for _, p := range patterns {
		stat, exists := m.PatternStats[p.Name]
		if exists && stat.Occurrences > 20 && stat.SuccessRate < 0.43 {
			adaptedSignal.Action = "HOLD"
			adaptedSignal.Confidence = 0
			adaptedSignal.Indicators["BadPattern"] = 1
			adaptedSignal.Indicators["BlockedPattern"] = float64(len(p.Name)) // Store pattern name length as indicator
			return adaptedSignal
		}
	}

	confidenceMultiplier := 1.0

	// ═══════════════════════════════════════════════════════════
	// FACTOR 1: TREND ALIGNMENT
	// ═══════════════════════════════════════════════════════════
	ema20 := signal.Indicators["EMA20"]
	ema50 := signal.Indicators["EMA50"]

	// Boost confidence when trading WITH the trend
	if signal.Action == "BUY" && ema20 > ema50 {
		confidenceMultiplier *= 1.20 // 20% boost for uptrend buys
		adaptedSignal.Indicators["TrendAligned"] = 1
	} else if signal.Action == "SELL" && ema20 < ema50 {
		confidenceMultiplier *= 1.20 // 20% boost for downtrend sells
		adaptedSignal.Indicators["TrendAligned"] = 1
	} else if signal.Action == "SELL" && ema20 > ema50 {
		// BLOCK shorts in uptrends - they're losing badly in current market
		adaptedSignal.Action = "HOLD"
		adaptedSignal.Confidence = 0
		adaptedSignal.Indicators["CounterTrendBlocked"] = 1
		return adaptedSignal
	} else if signal.Action == "BUY" && ema20 < ema50 {
		// Reduce confidence for longs in downtrends (but don't block entirely)
		confidenceMultiplier *= 0.70
		adaptedSignal.Indicators["TrendAligned"] = 0
	}

	// ═══════════════════════════════════════════════════════════
	// FACTOR 2: VOLUME CONFIRMATION
	// ═══════════════════════════════════════════════════════════
	volume := signal.Indicators["Volume"]
	avgVolume := signal.Indicators["AvgVolume"]

	if volume > 0 && avgVolume > 0 {
		volumeRatio := volume / avgVolume

		if volumeRatio >= 1.5 {
			// Strong volume: boost confidence
			confidenceMultiplier *= 1.15 // 15% boost
			adaptedSignal.Indicators["VolumeStrength"] = 2
		} else if volumeRatio >= 1.0 {
			// Normal volume: neutral
			adaptedSignal.Indicators["VolumeStrength"] = 1
		} else if volumeRatio < 0.7 {
			// Weak volume: reduce confidence
			confidenceMultiplier *= 0.85 // 15% reduction
			adaptedSignal.Indicators["VolumeStrength"] = 0
		}
	}

	// ═══════════════════════════════════════════════════════════
	// FACTOR 3: PATTERN QUALITY AND CONFIRMATION
	// ═══════════════════════════════════════════════════════════
	totalReliability := 0.0
	patternCount := 0
	reliablePatternCount := 0
	hasStrongPattern := false

	for _, p := range patterns {
		stat, exists := m.PatternStats[p.Name]
		if exists && stat.Occurrences > 5 {
			totalReliability += stat.Reliability
			patternCount++

			// Count highly reliable patterns (>45% success)
			if stat.SuccessRate > 0.45 {
				reliablePatternCount++
			}

			// Track if we have at least one strong pattern (>48% success)
			if stat.SuccessRate > 0.48 && stat.Occurrences > 50 {
				hasStrongPattern = true
			}
		}
	}

	// Require at least one strong pattern for non-HOLD trades
	if signal.Action != "HOLD" && !hasStrongPattern {
		adaptedSignal.Action = "HOLD"
		adaptedSignal.Confidence = 0
		adaptedSignal.Indicators["NoStrongPattern"] = 1
		return adaptedSignal
	}

	if patternCount > 0 {
		avgReliability := totalReliability / float64(patternCount)
		// Blend original confidence with learned reliability
		adaptedSignal.Confidence = (signal.Confidence*0.6 + avgReliability*0.4)

		// BOOST confidence based on number of reliable patterns
		if reliablePatternCount >= 3 {
			confidenceMultiplier *= 1.25 // 25% boost for 3+ strong patterns
		} else if reliablePatternCount >= 2 {
			confidenceMultiplier *= 1.15 // 15% boost for 2 strong patterns
		} else if reliablePatternCount >= 1 {
			confidenceMultiplier *= 1.05 // 5% boost for 1 strong pattern
		}
	}

	// Apply confidence multiplier
	adaptedSignal.Confidence *= confidenceMultiplier

	// Cap confidence at 0.95
	if adaptedSignal.Confidence > 0.95 {
		adaptedSignal.Confidence = 0.95
	}

	// Add learned metrics to indicators
	adaptedSignal.Indicators["LearnedConfidence"] = adaptedSignal.Confidence
	adaptedSignal.Indicators["ModelWinRate"] = m.WinRate
	adaptedSignal.Indicators["ModelProfitFactor"] = m.ProfitFactor
	adaptedSignal.Indicators["ReliablePatterns"] = float64(reliablePatternCount)

	return adaptedSignal
}

// GetStats returns a summary of the model's performance
func (m *LearnedModel) GetStats() map[string]interface{} {
	m.mu.RLock()
	defer m.mu.RUnlock()

	return map[string]interface{}{
		"total_trades":     m.TotalTrades,
		"winning_trades":   m.WinningTrades,
		"losing_trades":    m.LosingTrades,
		"win_rate":         m.WinRate,
		"profit_factor":    m.ProfitFactor,
		"total_profit":     m.TotalProfit,
		"avg_win":          m.AvgWin,
		"avg_loss":         m.AvgLoss,
		"patterns_tracked": len(m.PatternStats),
		"data_points":      m.DataPoints,
		"version":          m.Version,
		"session_trades":   m.SessionTrades,
	}
}

// GetTopPatterns returns the most reliable patterns
func (m *LearnedModel) GetTopPatterns(n int) []*PatternStat {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Convert to slice and sort by reliability
	patterns := make([]*PatternStat, 0, len(m.PatternStats))
	for _, stat := range m.PatternStats {
		if stat.Occurrences >= 5 { // Minimum sample size
			patterns = append(patterns, stat)
		}
	}

	// Simple bubble sort for reliability
	for i := 0; i < len(patterns)-1; i++ {
		for j := 0; j < len(patterns)-i-1; j++ {
			if patterns[j].Reliability < patterns[j+1].Reliability {
				patterns[j], patterns[j+1] = patterns[j+1], patterns[j]
			}
		}
	}

	if len(patterns) > n {
		return patterns[:n]
	}
	return patterns
}

// PenalizeBadPatterns reduces reliability and increases min confidence for patterns that led to losses
// This is the core of loss learning - the AI will avoid these patterns in the future
func (m *LearnedModel) PenalizeBadPatterns(patternNames []string, lossPercent float64) {
	m.mu.Lock()
	defer m.mu.Unlock()

	// Calculate phase-based penalty multiplier (inline to avoid deadlock)
	var lossPenalty float64
	if m.SessionTrades < m.ExplorationTrades {
		lossPenalty = 6.0 // Exploration: VERY heavy penalties
	} else if m.SessionTrades < m.LearningTrades {
		lossPenalty = 4.0 // Learning: heavy penalties
	} else {
		lossPenalty = 2.0 // Exploitation: moderate penalties
	}

	// Calculate penalty based on loss severity and learning phase
	// Bigger losses = bigger penalties to avoid repeating mistakes
	basePenalty := math.Min(lossPercent*0.25, 0.5) // Max 50% penalty per loss (was 30%)
	penalty := basePenalty * lossPenalty

	for _, name := range patternNames {
		stat, exists := m.PatternStats[name]
		if !exists {
			stat = &PatternStat{Name: name}
			m.PatternStats[name] = stat
		}

		// Reduce reliability score - this makes the pattern less likely to be trusted
		stat.Reliability = math.Max(0, stat.Reliability-penalty)

		// Reduce success rate (weighted by occurrences to prevent single loss from destroying)
		if stat.Occurrences > 0 {
			// Apply decay to success rate based on this failure
			decayFactor := 1.0 / float64(stat.Occurrences+1)
			stat.SuccessRate = stat.SuccessRate * (1 - decayFactor*penalty)
		}

		// Track the loss in pattern stats
		stat.TotalProfit -= lossPercent
		stat.AvgLoss = (stat.AvgLoss*float64(stat.Failures) + lossPercent) / float64(stat.Failures+1)
	}

	// Increase minimum confidence threshold when we lose money
	// This makes the AI more cautious after losses
	m.MinConfidence = math.Min(m.MinConfidence+penalty*0.1, 0.85) // Max 85% required confidence
}

// GetWorstPatterns returns patterns with lowest success rates (patterns to avoid)
func (m *LearnedModel) GetWorstPatterns(n int) []*PatternStat {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Convert to slice
	patterns := make([]*PatternStat, 0, len(m.PatternStats))
	for _, stat := range m.PatternStats {
		if stat.Occurrences >= 3 { // Minimum sample size
			patterns = append(patterns, stat)
		}
	}

	// Sort by success rate ascending (worst first)
	for i := 0; i < len(patterns)-1; i++ {
		for j := 0; j < len(patterns)-i-1; j++ {
			if patterns[j].SuccessRate > patterns[j+1].SuccessRate {
				patterns[j], patterns[j+1] = patterns[j+1], patterns[j]
			}
		}
	}

	if len(patterns) > n {
		return patterns[:n]
	}
	return patterns
}

// RewardGoodPatterns increases reliability for patterns that led to profits
func (m *LearnedModel) RewardGoodPatterns(patternNames []string, profitPercent float64) {
	m.mu.Lock()
	defer m.mu.Unlock()

	// Calculate phase-based reward multiplier - STRONGER rewards to reinforce good behavior
	var rewardMultiplier float64
	if m.SessionTrades < m.ExplorationTrades {
		rewardMultiplier = 4.0 // Exploration: very strong rewards to lock in good patterns
	} else if m.SessionTrades < m.LearningTrades {
		rewardMultiplier = 2.5 // Learning: strong rewards
	} else {
		rewardMultiplier = 1.5 // Exploitation: moderate rewards
	}

	// Calculate reward based on profit size - MUCH stronger than before
	baseReward := math.Min(profitPercent*0.25, 0.35) // Max 35% reward per win (was 20%)
	reward := baseReward * rewardMultiplier

	for _, name := range patternNames {
		stat, exists := m.PatternStats[name]
		if !exists {
			stat = &PatternStat{Name: name}
			m.PatternStats[name] = stat
		}

		// Increase reliability score significantly
		stat.Reliability = math.Min(1.0, stat.Reliability+reward)

		// Boost success rate for winning patterns
		if stat.Occurrences > 0 {
			// Move success rate toward 1.0 based on reward
			stat.SuccessRate = stat.SuccessRate + (1.0-stat.SuccessRate)*reward*0.3
		}

		// Track the profit in pattern stats
		stat.TotalProfit += profitPercent
	}
}
