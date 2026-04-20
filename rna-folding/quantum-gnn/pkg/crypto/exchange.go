// pkg/crypto/exchange.go
// Exchange API integration for Binance
package crypto

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"time"
)

// Exchange represents a cryptocurrency exchange connection
type Exchange struct {
	APIKey    string
	APISecret string
	BaseURL   string
	TestMode  bool
}

// NewBinanceExchange creates a Binance exchange connection
func NewBinanceExchange(apiKey, apiSecret string, testMode bool) *Exchange {
	baseURL := "https://api.binance.com"
	if testMode {
		baseURL = "https://testnet.binance.vision"
	}

	return &Exchange{
		APIKey:    apiKey,
		APISecret: apiSecret,
		BaseURL:   baseURL,
		TestMode:  testMode,
	}
}

// GetKlines fetches historical candlestick data
func (e *Exchange) GetKlines(symbol string, interval string, limit int) ([]OHLCV, error) {
	// Always use production API for public kline data
	endpoint := "https://api.binance.com/api/v3/klines"

	params := url.Values{}
	params.Set("symbol", symbol)
	params.Set("interval", interval)
	params.Set("limit", strconv.Itoa(limit))

	resp, err := http.Get(fmt.Sprintf("%s?%s", endpoint, params.Encode()))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	var raw [][]interface{}
	if err := json.Unmarshal(body, &raw); err != nil {
		// Check if it's an error response
		var errResp map[string]interface{}
		if json.Unmarshal(body, &errResp) == nil {
			if msg, ok := errResp["msg"].(string); ok {
				return nil, fmt.Errorf("binance error: %s", msg)
			}
		}
		return nil, fmt.Errorf("failed to parse klines: %s", string(body))
	}

	candles := make([]OHLCV, len(raw))
	for i, k := range raw {
		candles[i] = OHLCV{
			Timestamp: int64(k[0].(float64)),
			Open:      parseFloat(k[1]),
			High:      parseFloat(k[2]),
			Low:       parseFloat(k[3]),
			Close:     parseFloat(k[4]),
			Volume:    parseFloat(k[5]),
		}
	}

	return candles, nil
}

// GetPrice fetches current price for a symbol (Kraken for US markets)
func (e *Exchange) GetPrice(symbol string) (float64, error) {
	// Try Kraken first (US-friendly, real-time)
	price, err := e.getPriceKraken(symbol)
	if err == nil {
		return price, nil
	}
	// Fallback to CoinGecko
	return e.getPriceCoinGecko(symbol)
}

// getPriceKraken fetches price from Kraken API (US-friendly)
func (e *Exchange) getPriceKraken(symbol string) (float64, error) {
	// Map symbols to Kraken pairs
	pair := "XXBTZUSD" // BTC/USD
	if symbol == "ETHUSDT" || symbol == "ETH" {
		pair = "XETHZUSD"
	} else if symbol == "SOLUSDT" || symbol == "SOL" {
		pair = "SOLUSD"
	}

	endpoint := fmt.Sprintf("https://api.kraken.com/0/public/Ticker?pair=%s", pair)

	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(endpoint)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, err
	}

	var result struct {
		Error  []string                   `json:"error"`
		Result map[string]json.RawMessage `json:"result"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return 0, err
	}

	if len(result.Error) > 0 {
		return 0, fmt.Errorf("kraken error: %v", result.Error)
	}

	// Parse ticker data
	for _, tickerData := range result.Result {
		var ticker struct {
			C []string `json:"c"` // Last trade closed [price, lot volume]
		}
		if err := json.Unmarshal(tickerData, &ticker); err == nil && len(ticker.C) > 0 {
			return strconv.ParseFloat(ticker.C[0], 64)
		}
	}

	return 0, fmt.Errorf("no price data from kraken")
}

// getPriceBinance fetches price from Binance API
func (e *Exchange) getPriceBinance(symbol string) (float64, error) {
	endpoint := "https://api.binance.com/api/v3/ticker/price"

	params := url.Values{}
	params.Set("symbol", symbol)

	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(fmt.Sprintf("%s?%s", endpoint, params.Encode()))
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
		return 0, fmt.Errorf("failed to parse response: %s", string(body))
	}

	if errMsg, ok := result["msg"].(string); ok {
		return 0, fmt.Errorf("binance error: %s", errMsg)
	}

	priceStr, ok := result["price"].(string)
	if !ok {
		return 0, fmt.Errorf("invalid price format")
	}

	return strconv.ParseFloat(priceStr, 64)
}

// getPriceCoinGecko fetches price from CoinGecko API (free, no auth)
func (e *Exchange) getPriceCoinGecko(symbol string) (float64, error) {
	// Map common symbols to CoinGecko IDs
	coinID := "bitcoin"
	if symbol == "ETHUSDT" || symbol == "ETH" {
		coinID = "ethereum"
	} else if symbol == "SOLUSDT" || symbol == "SOL" {
		coinID = "solana"
	}

	endpoint := fmt.Sprintf("https://api.coingecko.com/api/v3/simple/price?ids=%s&vs_currencies=usd", coinID)

	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(endpoint)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, err
	}

	var result map[string]map[string]float64
	if err := json.Unmarshal(body, &result); err != nil {
		return 0, fmt.Errorf("coingecko parse error: %s", string(body))
	}

	if coinData, ok := result[coinID]; ok {
		if price, ok := coinData["usd"]; ok {
			return price, nil
		}
	}

	return 0, fmt.Errorf("price not found in coingecko response")
}

// GetBalance fetches account balance
func (e *Exchange) GetBalance() (map[string]float64, error) {
	if e.APIKey == "" || e.APISecret == "" {
		return nil, fmt.Errorf("API credentials required")
	}

	endpoint := fmt.Sprintf("%s/api/v3/account", e.BaseURL)

	params := url.Values{}
	params.Set("timestamp", strconv.FormatInt(time.Now().UnixMilli(), 10))

	// Sign request
	signature := e.sign(params.Encode())
	params.Set("signature", signature)

	req, err := http.NewRequest("GET", fmt.Sprintf("%s?%s", endpoint, params.Encode()), nil)
	if err != nil {
		return nil, err
	}

	req.Header.Set("X-MBX-APIKEY", e.APIKey)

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

	var account map[string]interface{}
	if err := json.Unmarshal(body, &account); err != nil {
		return nil, err
	}

	balances := make(map[string]float64)
	if balanceList, ok := account["balances"].([]interface{}); ok {
		for _, b := range balanceList {
			if bal, ok := b.(map[string]interface{}); ok {
				asset := bal["asset"].(string)
				free := parseFloat(bal["free"])
				if free > 0 {
					balances[asset] = free
				}
			}
		}
	}

	return balances, nil
}

// PlaceMarketOrder places a market order
func (e *Exchange) PlaceMarketOrder(symbol, side string, quantity float64) (map[string]interface{}, error) {
	if e.APIKey == "" || e.APISecret == "" {
		return nil, fmt.Errorf("API credentials required")
	}

	endpoint := fmt.Sprintf("%s/api/v3/order", e.BaseURL)

	params := url.Values{}
	params.Set("symbol", symbol)
	params.Set("side", side) // BUY or SELL
	params.Set("type", "MARKET")
	params.Set("quantity", fmt.Sprintf("%.8f", quantity))
	params.Set("timestamp", strconv.FormatInt(time.Now().UnixMilli(), 10))

	// Sign request
	signature := e.sign(params.Encode())
	params.Set("signature", signature)

	req, err := http.NewRequest("POST", endpoint, nil)
	if err != nil {
		return nil, err
	}

	req.URL.RawQuery = params.Encode()
	req.Header.Set("X-MBX-APIKEY", e.APIKey)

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

// sign creates HMAC SHA256 signature
func (e *Exchange) sign(message string) string {
	h := hmac.New(sha256.New, []byte(e.APISecret))
	h.Write([]byte(message))
	return hex.EncodeToString(h.Sum(nil))
}

// parseFloat safely parses interface{} to float64
func parseFloat(v interface{}) float64 {
	switch val := v.(type) {
	case string:
		f, _ := strconv.ParseFloat(val, 64)
		return f
	case float64:
		return val
	default:
		return 0
	}
}
