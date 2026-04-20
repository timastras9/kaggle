// cmd/autonomous-trader/main.go
// Autonomous AI Trading Bot - Uses learned patterns to trade automatically
package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"quantum-generative-gnn/pkg/crypto"
)

// TradingState tracks the current position and stats
type TradingState struct {
	InPosition      bool
	PositionType    string // "LONG" or "SHORT"
	EntryPrice      float64
	EntryTime       time.Time
	EntryPatterns   []string
	EntryCandles    []crypto.OHLCV // Candles at entry for online learning
	EntryConfidence float64        // Confidence at entry for leverage calculation
	Balance         float64
	InitialBalance  float64
	BaseTradeAmount float64
	MaxLeverage     float64
	TotalTrades     int
	WinningTrades   int
	LongTrades      int
	ShortTrades     int
	LongWins        int
	ShortWins       int
	TotalProfit     float64
	TotalProfitDollars float64
}

func main() {
	symbol := flag.String("symbol", "BTCUSDT", "Trading pair symbol")
	interval := flag.String("interval", "1m", "Candle interval")
	exchange := flag.String("exchange", "gemini", "Exchange to use")
	modelPath := flag.String("model", "data/models/learned_model.json", "Path to learned model")
	quantumPath := flag.String("quantum", "models/quantum_predictor.json", "Path to quantum predictor model")
	checkSeconds := flag.Int("check", 5, "Check interval in seconds")
	initialBalance := flag.Float64("balance", 10000.0, "Initial paper trading balance")
	baseTradeAmount := flag.Float64("trade-amount", 100.0, "Base trade amount (trades with this + profits)")
	maxLeverage := flag.Float64("max-leverage", 20.0, "Maximum leverage (Gemini perpetuals: 20x default, 100x max)")
	minWinRate := flag.Float64("min-win-rate", 0.5, "Minimum win rate to enable trading")
	minTrades := flag.Int("min-trades", 20, "Minimum training trades before live trading")
	dryRun := flag.Bool("dry-run", true, "Dry run mode (no actual trades)")
	flag.Parse()

	fmt.Println("╔═══════════════════════════════════════════════════════════════╗")
	fmt.Println("║         AUTONOMOUS AI TRADING BOT                              ║")
	fmt.Println("╚═══════════════════════════════════════════════════════════════╝")
	fmt.Printf("\nSymbol: %s\n", *symbol)
	fmt.Printf("Interval: %s\n", *interval)
	fmt.Printf("Exchange: %s\n", *exchange)
	fmt.Printf("Model: %s\n", *modelPath)
	fmt.Printf("Check Interval: %d seconds\n", *checkSeconds)
	fmt.Printf("Initial Balance: $%.2f\n", *initialBalance)
	fmt.Printf("Base Trade Amount: $%.2f\n", *baseTradeAmount)
	fmt.Printf("Max Leverage: %.0fx\n", *maxLeverage)
	fmt.Printf("Min Win Rate: %.1f%%\n", *minWinRate*100)
	fmt.Printf("Min Trades: %d\n", *minTrades)
	fmt.Printf("Mode: %s\n", map[bool]string{true: "DRY RUN (Paper)", false: "LIVE"}[*dryRun])

	// Load learned model
	model, err := crypto.LoadModel(*modelPath)
	if err != nil {
		log.Printf("Warning: Could not load model: %v", err)
		log.Println("Starting with fresh model - will learn as we trade")
		model = crypto.NewLearnedModel()
	}

	// Check if model is ready for trading
	stats := model.GetStats()
	totalTrades := stats["total_trades"].(int)
	winRate := stats["win_rate"].(float64)

	fmt.Println("\n📊 Model Statistics:")
	fmt.Printf("   Total Training Trades: %d\n", totalTrades)
	fmt.Printf("   Win Rate: %.1f%%\n", winRate*100)
	fmt.Printf("   Profit Factor: %.2f\n", stats["profit_factor"].(float64))
	fmt.Printf("   Patterns Tracked: %d\n", stats["patterns_tracked"].(int))

	// Check trading readiness
	tradingEnabled := true
	if totalTrades < *minTrades {
		fmt.Printf("\n⚠️  WARNING: Only %d training trades (need %d)\n", totalTrades, *minTrades)
		tradingEnabled = false
	}
	if winRate < *minWinRate && totalTrades > 10 {
		fmt.Printf("⚠️  WARNING: Win rate %.1f%% below minimum %.1f%%\n", winRate*100, *minWinRate*100)
		tradingEnabled = false
	}

	if !tradingEnabled {
		fmt.Println("\n🔴 TRADING DISABLED - Model needs more training")
		fmt.Println("   Running in LEARNING mode - will record patterns but not trade")
	} else {
		fmt.Println("\n🟢 TRADING ENABLED - Model ready for autonomous trading")
	}

	// Show top patterns
	topPatterns := model.GetTopPatterns(5)
	if len(topPatterns) > 0 {
		fmt.Println("\n📈 Top Performing Patterns:")
		for i, p := range topPatterns {
			fmt.Printf("   %d. %s - Success: %.1f%% (n=%d)\n",
				i+1, p.Name, p.SuccessRate*100, p.Occurrences)
		}
	}

	// Load quantum predictor if available
	var quantumPredictor *crypto.QuantumTradingPredictor
	qp, err := crypto.NewQuantumTradingPredictor()
	if err == nil {
		if err := qp.Load(*quantumPath); err == nil {
			quantumPredictor = qp
			fmt.Printf("\n🔮 Quantum Predictor loaded from: %s\n", *quantumPath)
			fmt.Printf("   Epochs trained: %d\n", quantumPredictor.Epochs)
		} else {
			fmt.Printf("\n⚠️  Quantum predictor not found at %s - using indicator-only mode\n", *quantumPath)
		}
	}

	fmt.Println("\n" + strings.Repeat("═", 60))
	fmt.Println("🤖 AUTONOMOUS MODE ACTIVE - Press Ctrl+C to stop")
	fmt.Println(strings.Repeat("═", 60))

	// Create exchange client
	var ex interface{}
	if *exchange == "gemini" {
		ex = crypto.NewGeminiExchange("", "", true)
	} else {
		ex = crypto.NewBinanceExchange("", "", true)
	}

	predictor := crypto.NewPredictor()
	state := &TradingState{
		Balance:         *initialBalance,
		InitialBalance:  *initialBalance,
		BaseTradeAmount: *baseTradeAmount,
		MaxLeverage:     *maxLeverage,
	}

	// Setup graceful shutdown
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	// Trading loop
	checkInterval := time.Duration(*checkSeconds) * time.Second
	ticker := time.NewTicker(checkInterval)
	defer ticker.Stop()

	running := true
	for running {
		select {
		case <-sigChan:
			running = false
			fmt.Println("\n\n🛑 Shutting down autonomous trader...")
			continue
		case <-ticker.C:
			// Execute trading cycle
			executeTradingCycle(ex, predictor, model, quantumPredictor, state, *symbol, *interval, tradingEnabled, *dryRun)
		}
	}

	// Final summary
	printFinalSummary(state, model, quantumPredictor, *modelPath, *quantumPath)
}

func executeTradingCycle(ex interface{}, predictor *crypto.Predictor, model *crypto.LearnedModel, quantumPredictor *crypto.QuantumTradingPredictor, state *TradingState, symbol, interval string, tradingEnabled, dryRun bool) {
	// Get market data
	var price float64
	var candles []crypto.OHLCV
	var err error

	switch client := ex.(type) {
	case *crypto.Exchange:
		price, err = client.GetPrice(symbol)
		if err != nil {
			log.Printf("Error fetching price: %v", err)
			return
		}
		candles, err = client.GetKlines(symbol, interval, 100)
		if err != nil {
			log.Printf("Error fetching candles: %v", err)
			return
		}
	case *crypto.GeminiExchange:
		price, err = client.GetPrice(symbol)
		if err != nil {
			log.Printf("Error fetching price: %v", err)
			return
		}
		candles, err = client.GetKlines(symbol, interval, 100)
		if err != nil {
			log.Printf("Error fetching candles: %v", err)
			return
		}
	}

	// Generate signal and detect patterns
	signal := predictor.Predict(candles)
	patterns := crypto.DetectCandlestickPatterns(candles)

	// Get adaptive signal from learned model
	adaptedSignal := model.GetAdaptiveSignal(signal, patterns)

	// Apply quantum adjustment if available
	var quantumAdjusted *crypto.Signal
	if quantumPredictor != nil && quantumPredictor.Trained {
		quantumAdjusted = quantumPredictor.GetConfidenceAdjustedSignal(candles, adaptedSignal)
		adaptedSignal = quantumAdjusted
	}

	// Print current state with balance/equity
	fmt.Printf("\n┌─[%s]─────────────────────────────────────────────────────────",
		time.Now().Format("15:04:05"))

	// Show equity when in position (balance + unrealized P&L)
	displayBalance := state.Balance
	if state.InPosition {
		var unrealizedPnL float64
		if state.PositionType == "LONG" {
			unrealizedPnL = ((price - state.EntryPrice) / state.EntryPrice) * state.Balance
		} else { // SHORT
			unrealizedPnL = ((state.EntryPrice - price) / state.EntryPrice) * state.Balance
		}
		displayBalance = state.Balance + unrealizedPnL
		fmt.Printf("\n│ 💰 Equity: $%.2f (Base: $%.2f) | Price: $%.2f", displayBalance, state.Balance, price)
	} else {
		fmt.Printf("\n│ 💰 Balance: $%.2f | Price: $%.2f", state.Balance, price)
	}
	fmt.Printf("\n│ 📡 Signal: %s (Base: %.1f%% → Adjusted: %.1f%%)",
		signal.Action,
		signal.Confidence*100,
		adaptedSignal.Confidence*100)

	if len(patterns) > 0 {
		patternNames := make([]string, len(patterns))
		for i, p := range patterns {
			patternNames[i] = p.Name
		}
		fmt.Printf("\n│ 🔍 Patterns: %s", strings.Join(patternNames, ", "))
	}

	if state.TotalTrades > 0 {
		winRate := float64(state.WinningTrades) / float64(state.TotalTrades) * 100
		fmt.Printf("\n│ 📊 Session: %d trades | Win: %.1f%% | P&L: %.2f%%",
			state.TotalTrades, winRate, state.TotalProfit)
	}

	// Check for position exit
	if state.InPosition {
		holdTime := int(time.Since(state.EntryTime).Seconds())
		var profitPercent float64

		// Calculate profit based on position type
		if state.PositionType == "LONG" {
			profitPercent = ((price - state.EntryPrice) / state.EntryPrice) * 100
		} else { // SHORT
			profitPercent = ((state.EntryPrice - price) / state.EntryPrice) * 100
		}

		fmt.Printf("\n│ 📍 IN POSITION: %s @ $%.2f → $%.2f | P&L: %.2f%% | Hold: %ds",
			state.PositionType, state.EntryPrice, price, profitPercent, holdTime)

		// Exit conditions
		shouldExit := false
		exitReason := ""

		// Check if AI says HOLD - extend position if profitable
		aiSaysHold := adaptedSignal.Action == "HOLD"

		// Take profit - lower threshold for faster cycles
		if profitPercent > 0.1 {
			if aiSaysHold && profitPercent < 0.3 {
				// AI says hold and we're only slightly profitable - keep holding
				fmt.Printf("\n│ 🤖 AI says HOLD - extending position")
			} else {
				shouldExit = true
				exitReason = "Take profit"
			}
		}
		// Stop loss
		if profitPercent < -0.15 {
			shouldExit = true
			exitReason = "Stop loss"
		}
		// Time-based exit - but extend if AI says HOLD and profitable
		maxHold := 120
		if aiSaysHold && profitPercent > 0 {
			maxHold = 180 // Give extra time if AI says hold
		}
		if holdTime > maxHold {
			shouldExit = true
			if profitPercent >= 0 {
				exitReason = "Time limit (profit)"
			} else {
				exitReason = "Time limit (loss)"
			}
		}
		// Opposite signal - exit on strong opposite signal
		if state.PositionType == "LONG" && adaptedSignal.Action == "SELL" && adaptedSignal.Confidence > 0.6 {
			shouldExit = true
			exitReason = "Sell signal"
		}
		if state.PositionType == "SHORT" && adaptedSignal.Action == "BUY" && adaptedSignal.Confidence > 0.6 {
			shouldExit = true
			exitReason = "Buy signal"
		}
		// Max hold time exceeded
		optimalHold := 300 // Default 5 minutes
		if oh, ok := model.GetStats()["optimal_hold_time_seconds"]; ok && oh != nil {
			if ohInt, ok := oh.(int); ok {
				optimalHold = ohInt
			}
		}
		if holdTime > optimalHold*2 {
			shouldExit = true
			exitReason = "Max hold time"
		}

		if shouldExit {
			executeExit(state, model, quantumPredictor, price, profitPercent, exitReason, dryRun)
		}
		return
	}

	// Check for entry opportunity
	if !tradingEnabled {
		// Still learning - don't trade but show what would happen
		if adaptedSignal.Action == "BUY" && adaptedSignal.Confidence > 0.6 {
			fmt.Printf("\n   ⏸️  Would LONG (learning mode)")
		}
		if adaptedSignal.Action == "SELL" && adaptedSignal.Confidence > 0.6 {
			fmt.Printf("\n   ⏸️  Would SHORT (learning mode)")
		}
		return
	}

	// Check if model approves this trade
	shouldTrade, reason := model.ShouldTrade(adaptedSignal, patterns)

	if adaptedSignal.Action == "BUY" && shouldTrade {
		executeEntry(state, "LONG", price, adaptedSignal.Confidence, patterns, candles, dryRun)
	} else if adaptedSignal.Action == "BUY" && !shouldTrade {
		fmt.Printf("\n│ 🚫 LONG blocked: %s", reason)
		fmt.Printf("\n└──────────────────────────────────────────────────────────────")
	} else if adaptedSignal.Action == "HOLD" {
		fmt.Printf("\n│ ⏸️  HOLD - waiting for opportunity")
		fmt.Printf("\n└──────────────────────────────────────────────────────────────")
	}

	if adaptedSignal.Action == "SELL" && shouldTrade {
		executeEntry(state, "SHORT", price, adaptedSignal.Confidence, patterns, candles, dryRun)
	} else if adaptedSignal.Action == "SELL" && !shouldTrade {
		fmt.Printf("\n│ 🚫 SHORT blocked: %s", reason)
		fmt.Printf("\n└──────────────────────────────────────────────────────────────")
	}
}

func executeEntry(state *TradingState, posType string, price, confidence float64, patterns []crypto.CandlestickPattern, candles []crypto.OHLCV, dryRun bool) {
	state.InPosition = true
	state.PositionType = posType
	state.EntryPrice = price
	state.EntryTime = time.Now()
	state.EntryConfidence = confidence
	state.EntryPatterns = make([]string, len(patterns))
	for i, p := range patterns {
		state.EntryPatterns[i] = p.Name
	}
	// Store candles for online learning
	if len(candles) > 0 {
		state.EntryCandles = make([]crypto.OHLCV, len(candles))
		copy(state.EntryCandles, candles)
	}

	// Calculate leverage based on confidence
	// High confidence (80%+) = max leverage, Low confidence (40%) = 1x
	leverage := 1.0 + (confidence - 0.4) / 0.6 * (state.MaxLeverage - 1.0)
	if leverage < 1.0 {
		leverage = 1.0
	}
	if leverage > state.MaxLeverage {
		leverage = state.MaxLeverage
	}

	// Calculate leveraged trade amount
	tradeAmount := state.BaseTradeAmount + state.TotalProfitDollars
	if tradeAmount < state.BaseTradeAmount {
		tradeAmount = state.BaseTradeAmount
	}
	leveragedAmount := tradeAmount * leverage

	mode := "PAPER"
	if !dryRun {
		mode = "LIVE"
	}

	emoji := "📈"
	if posType == "SHORT" {
		emoji = "📉"
	}

	fmt.Printf("\n│ %s ENTRY: %s %s @ $%.2f | Conf: %.0f%% | Leverage: %.1fx | Size: $%.2f",
		emoji, mode, posType, price, confidence*100, leverage, leveragedAmount)
	fmt.Printf("\n└──────────────────────────────────────────────────────────────")
}

func executeExit(state *TradingState, model *crypto.LearnedModel, quantumPredictor *crypto.QuantumTradingPredictor, price, profitPercent float64, reason string, dryRun bool) {
	mode := "PAPER"
	if !dryRun {
		mode = "LIVE"
	}

	// Record trade result
	result := crypto.TradeResult{
		Timestamp:     time.Now(),
		EntryPrice:    state.EntryPrice,
		ExitPrice:     price,
		Profit:        price - state.EntryPrice,
		ProfitPercent: profitPercent,
		HoldTime:      int(time.Since(state.EntryTime).Seconds()),
		Action:        state.PositionType,
		Patterns:      state.EntryPatterns,
		Indicators:    make(map[string]float64),
		Success:       profitPercent > 0,
	}

	model.RecordTrade(result)

	// Apply learning feedback
	if profitPercent > 0 {
		model.RewardGoodPatterns(state.EntryPatterns, profitPercent)
	} else {
		model.PenalizeBadPatterns(state.EntryPatterns, math.Abs(profitPercent))
	}

	// Online learning for quantum predictor
	if quantumPredictor != nil && quantumPredictor.Trained && len(state.EntryCandles) > 0 {
		quantumPredictor.OnlineUpdate(state.EntryCandles, state.PositionType, profitPercent)
	}

	// Update state
	state.TotalTrades++
	if profitPercent > 0 {
		state.WinningTrades++
	}

	// Track long/short stats
	if state.PositionType == "LONG" {
		state.LongTrades++
		if profitPercent > 0 {
			state.LongWins++
		}
	} else {
		state.ShortTrades++
		if profitPercent > 0 {
			state.ShortWins++
		}
	}

	// Calculate leverage based on entry confidence
	leverage := 1.0 + (state.EntryConfidence - 0.4) / 0.6 * (state.MaxLeverage - 1.0)
	if leverage < 1.0 {
		leverage = 1.0
	}
	if leverage > state.MaxLeverage {
		leverage = state.MaxLeverage
	}

	// Calculate actual dollar P&L based on trade amount (base + accumulated profits) * leverage
	tradeAmount := state.BaseTradeAmount + state.TotalProfitDollars
	if tradeAmount < state.BaseTradeAmount {
		tradeAmount = state.BaseTradeAmount // Don't go below base
	}
	leveragedAmount := tradeAmount * leverage
	dollarPnL := leveragedAmount * (profitPercent / 100)

	state.TotalProfit += profitPercent
	state.TotalProfitDollars += dollarPnL
	state.Balance += dollarPnL

	// Clear position
	posType := state.PositionType
	state.InPosition = false
	state.PositionType = ""
	state.EntryPrice = 0
	state.EntryPatterns = nil

	emoji := "🟢"
	if profitPercent < 0 {
		emoji = "🔴"
	}

	fmt.Printf("\n│")
	fmt.Printf("\n│ %s EXIT: %s CLOSE %s @ $%.2f", emoji, mode, posType, price)
	fmt.Printf("\n│ 💵 P&L: %.2f%% ($%.2f) | Leverage: %.1fx | Size: $%.2f | %s", profitPercent, dollarPnL, leverage, leveragedAmount, reason)
	fmt.Printf("\n│ 📊 Session: %d trades | Win: %.1f%% | Total P&L: $%.2f",
		state.TotalTrades,
		float64(state.WinningTrades)/float64(state.TotalTrades)*100,
		state.TotalProfitDollars)
	fmt.Printf("\n│ 💰 New Balance: $%.2f | Next Trade: $%.2f", state.Balance, state.BaseTradeAmount+state.TotalProfitDollars)
	fmt.Printf("\n└──────────────────────────────────────────────────────────────")
}

func printFinalSummary(state *TradingState, model *crypto.LearnedModel, quantumPredictor *crypto.QuantumTradingPredictor, modelPath, quantumPath string) {
	fmt.Println("\n\n" + strings.Repeat("═", 60))
	fmt.Println("🤖 AUTONOMOUS TRADING SESSION COMPLETE")
	fmt.Println(strings.Repeat("═", 60))

	if state.TotalTrades > 0 {
		fmt.Printf("Total Trades: %d\n", state.TotalTrades)
		fmt.Printf("Winning Trades: %d\n", state.WinningTrades)
		fmt.Printf("Win Rate: %.1f%%\n", float64(state.WinningTrades)/float64(state.TotalTrades)*100)
		fmt.Printf("Total P&L: %.2f%%\n", state.TotalProfit)
		fmt.Printf("Final Balance: $%.2f\n", state.Balance)

		// Show long/short breakdown
		if state.LongTrades > 0 {
			fmt.Printf("\nLong Trades: %d (Wins: %d, Rate: %.1f%%)\n",
				state.LongTrades, state.LongWins,
				float64(state.LongWins)/float64(state.LongTrades)*100)
		}
		if state.ShortTrades > 0 {
			fmt.Printf("Short Trades: %d (Wins: %d, Rate: %.1f%%)\n",
				state.ShortTrades, state.ShortWins,
				float64(state.ShortWins)/float64(state.ShortTrades)*100)
		}
	} else {
		fmt.Println("No trades executed during this session")
	}

	// Save updated model
	if err := model.Save(modelPath); err != nil {
		log.Printf("Error saving model: %v", err)
	} else {
		fmt.Printf("\n💾 Model saved to: %s\n", modelPath)
	}

	// Save quantum predictor if it was used
	if quantumPredictor != nil && quantumPredictor.Trained {
		if err := quantumPredictor.Save(quantumPath); err != nil {
			log.Printf("Error saving quantum predictor: %v", err)
		} else {
			fmt.Printf("💾 Quantum predictor saved to: %s\n", quantumPath)
		}
	}

	// Show updated model stats
	stats := model.GetStats()
	fmt.Printf("\n📊 Updated Model Statistics:\n")
	fmt.Printf("   Total Lifetime Trades: %d\n", stats["total_trades"].(int))
	fmt.Printf("   Lifetime Win Rate: %.1f%%\n", stats["win_rate"].(float64)*100)
	fmt.Printf("   Profit Factor: %.2f\n", stats["profit_factor"].(float64))

	fmt.Println(strings.Repeat("═", 60))
}
