// cmd/crypto-trader/main.go
// Bitcoin Trading Bot - Automated trading using technical analysis
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	"quantum-generative-gnn/pkg/crypto"
)

type Config struct {
	APIKey       string  `json:"api_key"`
	APISecret    string  `json:"api_secret"`
	Symbol       string  `json:"symbol"`
	Interval     string  `json:"interval"`
	TradeAmount  float64 `json:"trade_amount"`
	MinConfidence float64 `json:"min_confidence"`
	TestMode     bool    `json:"test_mode"`
	RiskReward   float64 `json:"risk_reward"`
}

type TradeSession struct {
	Config    *Config
	Exchange  *crypto.Exchange
	Predictor *crypto.Predictor
	InTrade   bool
	EntryPrice float64
	Position   float64
	StopLoss   float64
	TakeProfit float64
	StartBalance float64
	CurrentBalance float64
	TotalTrades int
	Wins int
	Losses int
}

func loadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var config Config
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, err
	}

	// Set defaults
	if config.Symbol == "" {
		config.Symbol = "BTCUSDT"
	}
	if config.Interval == "" {
		config.Interval = "5m"
	}
	if config.MinConfidence == 0 {
		config.MinConfidence = 0.65
	}
	if config.RiskReward == 0 {
		config.RiskReward = 2.0
	}

	return &config, nil
}

func (s *TradeSession) fetchData() ([]crypto.OHLCV, error) {
	candles, err := s.Exchange.GetKlines(s.Config.Symbol, s.Config.Interval, 100)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch data: %v", err)
	}
	return candles, nil
}

func (s *TradeSession) getCurrentPrice() (float64, error) {
	price, err := s.Exchange.GetPrice(s.Config.Symbol)
	if err != nil {
		return 0, fmt.Errorf("failed to get price: %v", err)
	}
	return price, nil
}

func (s *TradeSession) checkBalance() error {
	balances, err := s.Exchange.GetBalance()
	if err != nil {
		return fmt.Errorf("failed to get balance: %v", err)
	}

	usdt, ok := balances["USDT"]
	if !ok {
		return fmt.Errorf("no USDT balance found")
	}

	s.CurrentBalance = usdt
	fmt.Printf("💰 Current Balance: %.2f USDT\n", usdt)
	return nil
}

func (s *TradeSession) executeBuy(signal *crypto.Signal) error {
	fmt.Printf("\n🟢 BUY SIGNAL DETECTED\n")
	fmt.Println(signal.String())

	quantity := s.Config.TradeAmount / signal.Price

	fmt.Printf("\n📊 Trade Details:\n")
	fmt.Printf("  Amount: %.2f USDT\n", s.Config.TradeAmount)
	fmt.Printf("  Quantity: %.8f BTC\n", quantity)
	fmt.Printf("  Price: $%.2f\n", signal.Price)

	if !s.Config.TestMode {
		result, err := s.Exchange.PlaceMarketOrder(s.Config.Symbol, "BUY", quantity)
		if err != nil {
			return fmt.Errorf("buy order failed: %v", err)
		}
		fmt.Printf("\n✅ Order executed: %v\n", result)
	} else {
		fmt.Printf("\n⚠️  TEST MODE - Order not executed\n")
	}

	// Set position tracking
	s.InTrade = true
	s.EntryPrice = signal.Price
	s.Position = quantity
	s.StopLoss = s.Predictor.CalculateStopLoss(signal.Price, "LONG", 1.0)
	s.TakeProfit = s.Predictor.CalculateTakeProfit(signal.Price, "LONG", s.Config.RiskReward)
	s.TotalTrades++

	fmt.Printf("\n📈 Position opened:\n")
	fmt.Printf("  Entry: $%.2f\n", s.EntryPrice)
	fmt.Printf("  Stop Loss: $%.2f (%.2f%%)\n", s.StopLoss, ((s.StopLoss-s.EntryPrice)/s.EntryPrice)*100)
	fmt.Printf("  Take Profit: $%.2f (%.2f%%)\n", s.TakeProfit, ((s.TakeProfit-s.EntryPrice)/s.EntryPrice)*100)

	return nil
}

func (s *TradeSession) executeSell(signal *crypto.Signal) error {
	fmt.Printf("\n🔴 SELL SIGNAL DETECTED\n")
	fmt.Println(signal.String())

	if !s.InTrade {
		fmt.Println("⚠️  No position to close")
		return nil
	}

	fmt.Printf("\n📊 Closing Position:\n")
	fmt.Printf("  Entry Price: $%.2f\n", s.EntryPrice)
	fmt.Printf("  Exit Price: $%.2f\n", signal.Price)

	profit := (signal.Price - s.EntryPrice) * s.Position
	profitPercent := ((signal.Price - s.EntryPrice) / s.EntryPrice) * 100

	fmt.Printf("  Profit/Loss: $%.2f (%.2f%%)\n", profit, profitPercent)

	if !s.Config.TestMode {
		result, err := s.Exchange.PlaceMarketOrder(s.Config.Symbol, "SELL", s.Position)
		if err != nil {
			return fmt.Errorf("sell order failed: %v", err)
		}
		fmt.Printf("\n✅ Order executed: %v\n", result)
	} else {
		fmt.Printf("\n⚠️  TEST MODE - Order not executed\n")
	}

	// Update stats
	if profit > 0 {
		s.Wins++
		fmt.Println("✅ Winning trade!")
	} else {
		s.Losses++
		fmt.Println("❌ Losing trade")
	}

	// Reset position
	s.InTrade = false
	s.EntryPrice = 0
	s.Position = 0

	return nil
}

func (s *TradeSession) checkStopLoss(currentPrice float64) bool {
	if !s.InTrade {
		return false
	}

	if currentPrice <= s.StopLoss {
		fmt.Printf("\n🛑 STOP LOSS TRIGGERED at $%.2f\n", currentPrice)
		loss := (currentPrice - s.EntryPrice) * s.Position
		lossPercent := ((currentPrice - s.EntryPrice) / s.EntryPrice) * 100
		fmt.Printf("  Loss: $%.2f (%.2f%%)\n", loss, lossPercent)

		if !s.Config.TestMode {
			s.Exchange.PlaceMarketOrder(s.Config.Symbol, "SELL", s.Position)
		}

		s.InTrade = false
		s.Losses++
		s.TotalTrades++
		return true
	}

	if currentPrice >= s.TakeProfit {
		fmt.Printf("\n🎯 TAKE PROFIT TRIGGERED at $%.2f\n", currentPrice)
		profit := (currentPrice - s.EntryPrice) * s.Position
		profitPercent := ((currentPrice - s.EntryPrice) / s.EntryPrice) * 100
		fmt.Printf("  Profit: $%.2f (%.2f%%)\n", profit, profitPercent)

		if !s.Config.TestMode {
			s.Exchange.PlaceMarketOrder(s.Config.Symbol, "SELL", s.Position)
		}

		s.InTrade = true
		s.Wins++
		s.TotalTrades++
		return true
	}

	return false
}

func (s *TradeSession) printStats() {
	fmt.Println("\n" + strings.Repeat("═", 60))
	fmt.Println("📊 SESSION STATISTICS")
	fmt.Println(strings.Repeat("═", 60))
	fmt.Printf("Total Trades: %d\n", s.TotalTrades)
	fmt.Printf("Wins: %d | Losses: %d\n", s.Wins, s.Losses)

	if s.TotalTrades > 0 {
		winRate := float64(s.Wins) / float64(s.TotalTrades) * 100
		fmt.Printf("Win Rate: %.2f%%\n", winRate)
	}

	if s.StartBalance > 0 && s.CurrentBalance > 0 {
		pnl := s.CurrentBalance - s.StartBalance
		pnlPercent := (pnl / s.StartBalance) * 100
		fmt.Printf("P&L: $%.2f (%.2f%%)\n", pnl, pnlPercent)
	}

	fmt.Println(strings.Repeat("═", 60))
}

func (s *TradeSession) run(interval time.Duration) {
	fmt.Println("\n╔═══════════════════════════════════════════════════════════════╗")
	fmt.Println("║            BITCOIN TRADING BOT                                 ║")
	fmt.Println("╚═══════════════════════════════════════════════════════════════╝")
	fmt.Printf("\nSymbol: %s\n", s.Config.Symbol)
	fmt.Printf("Interval: %s\n", s.Config.Interval)
	fmt.Printf("Min Confidence: %.2f\n", s.Config.MinConfidence)
	fmt.Printf("Trade Amount: $%.2f\n", s.Config.TradeAmount)

	if s.Config.TestMode {
		fmt.Println("\n⚠️  RUNNING IN TEST MODE - No real trades will be executed")
	} else {
		fmt.Println("\n🔴 LIVE TRADING MODE - Real money at risk!")
	}

	// Initial balance check
	if !s.Config.TestMode {
		if err := s.checkBalance(); err != nil {
			log.Printf("Balance check failed: %v", err)
		}
		s.StartBalance = s.CurrentBalance
	}

	fmt.Println("\n🔄 Bot started. Press Ctrl+C to stop.\n")

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ticker.C:
			// Fetch latest data
			candles, err := s.fetchData()
			if err != nil {
				log.Printf("Error fetching data: %v", err)
				continue
			}

			// Get current price
			currentPrice, err := s.getCurrentPrice()
			if err != nil {
				log.Printf("Error getting price: %v", err)
				continue
			}

			timestamp := time.Now().Format("2006-01-02 15:04:05")
			fmt.Printf("\n[%s] Current Price: $%.2f\n", timestamp, currentPrice)

			// Check stop loss / take profit
			if s.checkStopLoss(currentPrice) {
				s.printStats()
				continue
			}

			// Generate signal
			signal := s.Predictor.Predict(candles)

			fmt.Printf("Signal: %s (%.1f%% confidence)\n", signal.Action, signal.Confidence*100)

			// Execute trades based on signal
			if signal.Action == "BUY" && !s.InTrade && signal.Confidence >= s.Config.MinConfidence {
				if err := s.executeBuy(signal); err != nil {
					log.Printf("Buy execution failed: %v", err)
				}
			} else if signal.Action == "SELL" && s.InTrade && signal.Confidence >= s.Config.MinConfidence {
				if err := s.executeSell(signal); err != nil {
					log.Printf("Sell execution failed: %v", err)
				}
				s.printStats()
			}

			// Print position status
			if s.InTrade {
				pnl := (currentPrice - s.EntryPrice) * s.Position
				pnlPercent := ((currentPrice - s.EntryPrice) / s.EntryPrice) * 100
				fmt.Printf("📈 Position P&L: $%.2f (%.2f%%)\n", pnl, pnlPercent)
			}
		}
	}
}

func main() {
	configPath := flag.String("config", "config/trading.json", "Path to config file")
	backtest := flag.Bool("backtest", false, "Run backtest mode")
	backtestDays := flag.Int("days", 30, "Days to backtest")
	flag.Parse()

	// Load configuration
	config, err := loadConfig(*configPath)
	if err != nil {
		log.Fatalf("Failed to load config: %v\n", err)
	}

	// Initialize exchange
	exchange := crypto.NewBinanceExchange(config.APIKey, config.APISecret, config.TestMode)
	predictor := crypto.NewPredictor()

	session := &TradeSession{
		Config:    config,
		Exchange:  exchange,
		Predictor: predictor,
	}

	if *backtest {
		fmt.Println("╔═══════════════════════════════════════════════════════════════╗")
		fmt.Println("║            BACKTEST MODE                                       ║")
		fmt.Println("╚═══════════════════════════════════════════════════════════════╝")
		fmt.Printf("\nFetching %d days of historical data...\n", *backtestDays)

		// Fetch historical data for backtesting
		limit := *backtestDays * 24 * 12 // 5-minute candles
		if limit > 1000 {
			limit = 1000 // Binance API limit
		}

		candles, err := exchange.GetKlines(config.Symbol, config.Interval, limit)
		if err != nil {
			log.Fatalf("Failed to fetch historical data: %v", err)
		}

		fmt.Printf("Running backtest on %d candles...\n\n", len(candles))

		results := predictor.BacktestStrategy(candles, 10000.0)

		fmt.Println(strings.Repeat("═", 60))
		fmt.Println("BACKTEST RESULTS")
		fmt.Println(strings.Repeat("═", 60))
		fmt.Printf("Initial Balance: $%.2f\n", results["initial_balance"])
		fmt.Printf("Final Balance: $%.2f\n", results["final_balance"])
		fmt.Printf("Total Profit: $%.2f (%.2f%%)\n",
			results["total_profit"], results["profit_percent"])
		fmt.Printf("Total Trades: %d\n", results["total_trades"])
		fmt.Printf("Wins: %d | Losses: %d\n", results["wins"], results["losses"])
		fmt.Printf("Win Rate: %.2f%%\n", results["win_rate"].(float64)*100)
		fmt.Println(strings.Repeat("═", 60))

		return
	}

	// Run live trading
	session.run(30 * time.Second) // Check every 30 seconds
}
