// pkg/crypto/gemini.go
// Gemini Exchange API integration
package crypto

import (
	"crypto/hmac"
	"crypto/sha512"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"
)

// GeminiExchange represents a Gemini exchange connection
type GeminiExchange struct {
	APIKey    string
	APISecret string
	BaseURL   string
	Sandbox   bool
}

// NewGeminiExchange creates a Gemini exchange connection
func NewGeminiExchange(apiKey, apiSecret string, sandbox bool) *GeminiExchange {
	baseURL := "https://api.gemini.com"
	if sandbox {
		baseURL = "https://api.sandbox.gemini.com"
	}

	return &GeminiExchange{
		APIKey:    apiKey,
		APISecret: apiSecret,
		BaseURL:   baseURL,
		Sandbox:   sandbox,
	}
}

// GetKlines fetches historical candlestick data using v2 candles API
func (g *GeminiExchange) GetKlines(symbol string, interval string, limit int) ([]OHLCV, error) {
	// Gemini uses different symbol format (e.g., "btcusd" instead of "BTCUSDT")
	symbol = formatGeminiSymbol(symbol)

	// Convert interval to Gemini format
	timeFrame := "1m" // default
	switch interval {
	case "1m":
		timeFrame = "1m"
	case "5m":
		timeFrame = "5m"
	case "15m":
		timeFrame = "15m"
	case "30m":
		timeFrame = "30m"
	case "1h":
		timeFrame = "1hr"
	case "6h":
		timeFrame = "6hr"
	case "1d":
		timeFrame = "1day"
	}

	// Use v2 candles endpoint with production URL
	endpoint := fmt.Sprintf("https://api.gemini.com/v2/candles/%s/%s", symbol, timeFrame)

	resp, err := http.Get(endpoint)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	// Gemini v2 candles returns [[timestamp, open, high, low, close, volume], ...]
	var raw [][]interface{}
	if err := json.Unmarshal(body, &raw); err != nil {
		// Check if error response
		var errResp map[string]interface{}
		if json.Unmarshal(body, &errResp) == nil {
			if msg, ok := errResp["message"].(string); ok {
				return nil, fmt.Errorf("gemini error: %s", msg)
			}
		}
		return nil, fmt.Errorf("failed to parse candles: %s", string(body))
	}

	if len(raw) == 0 {
		return nil, fmt.Errorf("no candle data returned")
	}

	// Convert to OHLCV - Gemini returns newest first, so we need to reverse
	candles := make([]OHLCV, len(raw))
	for i, k := range raw {
		// Reverse order: put newest at end
		idx := len(raw) - 1 - i
		candles[idx] = OHLCV{
			Timestamp: int64(k[0].(float64)),
			Open:      k[1].(float64),
			High:      k[2].(float64),
			Low:       k[3].(float64),
			Close:     k[4].(float64),
			Volume:    k[5].(float64),
		}
	}

	// Return last N candles
	if len(candles) > limit {
		candles = candles[len(candles)-limit:]
	}

	return candles, nil
}

// GetPrice fetches current price for a symbol
func (g *GeminiExchange) GetPrice(symbol string) (float64, error) {
	symbol = formatGeminiSymbol(symbol)
	endpoint := fmt.Sprintf("%s/v1/pubticker/%s", g.BaseURL, symbol)

	resp, err := http.Get(endpoint)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, err
	}

	var result map[string]interface{}
	if err := json.Unmarshal(body, &result); err != nil {
		return 0, err
	}

	lastStr, ok := result["last"].(string)
	if !ok {
		return 0, fmt.Errorf("invalid price format")
	}

	price, err := strconv.ParseFloat(lastStr, 64)
	if err != nil {
		return 0, err
	}

	return price, nil
}

// GetBalance fetches account balance
func (g *GeminiExchange) GetBalance() (map[string]float64, error) {
	if g.APIKey == "" || g.APISecret == ""  {
		return nil, fmt.Errorf("API credentials required")
	}

	endpoint := "/v1/balances"
	url := g.BaseURL + endpoint

	payload := map[string]interface{}{
		"request": endpoint,
		"nonce":   time.Now().UnixNano(),
	}

	req, err := g.signedRequest("POST", url, payload)
	if err != nil {
		return nil, err
	}

	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var balanceList []map[string]interface{}
	if err := json.Unmarshal(body, &balanceList); err != nil {
		return nil, err
	}

	balances := make(map[string]float64)
	for _, b := range balanceList {
		currency := b["currency"].(string)
		amountStr := b["available"].(string)
		amount, _ := strconv.ParseFloat(amountStr, 64)
		if amount > 0 {
			balances[currency] = amount
		}
	}

	return balances, nil
}

// PlaceMarketOrder places a market order
func (g *GeminiExchange) PlaceMarketOrder(symbol, side string, quantity float64) (map[string]interface{}, error) {
	if g.APIKey == "" || g.APISecret == "" {
		return nil, fmt.Errorf("API credentials required")
	}

	symbol = formatGeminiSymbol(symbol)
	endpoint := "/v1/order/new"
	url := g.BaseURL + endpoint

	payload := map[string]interface{}{
		"request": endpoint,
		"nonce":   time.Now().UnixNano(),
		"symbol":  symbol,
		"amount":  fmt.Sprintf("%.8f", quantity),
		"side":    side, // "buy" or "sell"
		"type":    "exchange market",
	}

	req, err := g.signedRequest("POST", url, payload)
	if err != nil {
		return nil, err
	}

	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var result map[string]interface{}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}

	return result, nil
}

// signedRequest creates a signed HTTP request for Gemini API
func (g *GeminiExchange) signedRequest(method, url string, payload map[string]interface{}) (*http.Request, error) {
	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}

	payloadB64 := base64.StdEncoding.EncodeToString(payloadBytes)

	h := hmac.New(sha512.New384, []byte(g.APISecret))
	h.Write([]byte(payloadB64))
	signature := hex.EncodeToString(h.Sum(nil))

	req, err := http.NewRequest(method, url, nil)
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", "text/plain")
	req.Header.Set("X-GEMINI-APIKEY", g.APIKey)
	req.Header.Set("X-GEMINI-PAYLOAD", payloadB64)
	req.Header.Set("X-GEMINI-SIGNATURE", signature)

	return req, nil
}

// formatGeminiSymbol converts standard symbol to Gemini format
func formatGeminiSymbol(symbol string) string {
	// Convert BTCUSDT -> btcusd, ETHUSDT -> ethusd, etc.
	switch symbol {
	case "BTCUSDT":
		return "btcusd"
	case "ETHUSDT":
		return "ethusd"
	case "LTCUSDT":
		return "ltcusd"
	default:
		// Generic conversion: remove "T" and lowercase
		if len(symbol) > 4 && symbol[len(symbol)-4:] == "USDT" {
			return symbol[:len(symbol)-1] + "d"
		}
		return symbol
	}
}

// aggregateTradesToCandles aggregates trades into OHLCV candles
func aggregateTradesToCandles(trades []map[string]interface{}, interval string, limit int) []OHLCV {
	if len(trades) == 0 {
		return []OHLCV{}
	}

	// Parse interval (e.g., "1m", "5m", "1h")
	var intervalSeconds int64
	switch interval {
	case "1m":
		intervalSeconds = 60
	case "5m":
		intervalSeconds = 300
	case "15m":
		intervalSeconds = 900
	case "1h":
		intervalSeconds = 3600
	case "4h":
		intervalSeconds = 14400
	case "1d":
		intervalSeconds = 86400
	default:
		intervalSeconds = 300 // Default to 5 minutes
	}

	candles := make([]OHLCV, 0)
	var currentCandle *OHLCV

	for _, trade := range trades {
		timestampFloat := trade["timestampms"].(float64)
		timestamp := int64(timestampFloat / 1000) // Convert to seconds

		priceStr := trade["price"].(string)
		amountStr := trade["amount"].(string)

		price, _ := strconv.ParseFloat(priceStr, 64)
		amount, _ := strconv.ParseFloat(amountStr, 64)

		candleTime := (timestamp / intervalSeconds) * intervalSeconds

		if currentCandle == nil || currentCandle.Timestamp != candleTime*1000 {
			// Start new candle
			if currentCandle != nil {
				candles = append(candles, *currentCandle)
			}
			currentCandle = &OHLCV{
				Timestamp: candleTime * 1000,
				Open:      price,
				High:      price,
				Low:       price,
				Close:     price,
				Volume:    amount,
			}
		} else {
			// Update current candle
			if price > currentCandle.High {
				currentCandle.High = price
			}
			if price < currentCandle.Low {
				currentCandle.Low = price
			}
			currentCandle.Close = price
			currentCandle.Volume += amount
		}
	}

	// Add last candle
	if currentCandle != nil {
		candles = append(candles, *currentCandle)
	}

	// Return last N candles
	if len(candles) > limit {
		candles = candles[len(candles)-limit:]
	}

	return candles
}
