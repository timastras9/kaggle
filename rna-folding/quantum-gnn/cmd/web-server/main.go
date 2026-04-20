// cmd/web-server/main.go
// Cyber Command Center - Web Server with N-gram Model Backend
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"html/template"
	"log"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"

	"quantum-generative-gnn/pkg/ngram"
)

// Dialog represents a training dialog
type Dialog struct {
	User      string `json:"user"`
	Assistant string `json:"assistant"`
}

// QueryRequest is the request from the frontend
type QueryRequest struct {
	Query   string `json:"query"`
	Confirm string `json:"confirm,omitempty"` // Command to confirm execution
}

// QueryResponse is the response to the frontend
type QueryResponse struct {
	Response        string `json:"response"`
	Stats           Stats  `json:"stats"`
	Executed        bool   `json:"executed"`
	Command         string `json:"command,omitempty"`
	Output          string `json:"output,omitempty"`
	ExecError       string `json:"exec_error,omitempty"`
	NeedsConfirm    bool   `json:"needs_confirm"`
	PendingCommand  string `json:"pending_command,omitempty"`
}

// Stats contains model statistics
type Stats struct {
	VocabSize   int `json:"vocab_size"`
	NumContexts int `json:"num_contexts"`
	TotalNgrams int `json:"total_ngrams"`
}

var model *ngram.NGramModel
var modelStats Stats
var executeMode bool
var commandLog []string

func main() {
	port := flag.Int("port", 8080, "Server port")
	dataPath := flag.String("data", "data/linux_cmd_dialogs.json", "Path to dialog data")
	n := flag.Int("n", 3, "N-gram size")
	execute := flag.Bool("execute", false, "Enable command execution mode (AUTHORIZED PENTEST ONLY)")
	flag.Parse()

	executeMode = *execute
	commandLog = make([]string, 0)

	// Load and train model
	fmt.Println("╔═══════════════════════════════════════════╗")
	fmt.Println("║  Cyber Command Center - Web Server        ║")
	fmt.Println("╚═══════════════════════════════════════════╝")
	fmt.Println()

	if executeMode {
		fmt.Println("⚠️  EXECUTION MODE ENABLED - AUTHORIZED PENTEST ONLY ⚠️")
		fmt.Println()
	}

	fmt.Printf("Loading training data from %s...\n", *dataPath)
	data, err := os.ReadFile(*dataPath)
	if err != nil {
		log.Fatalf("Failed to load data: %v", err)
	}

	var dialogs []Dialog
	if err := json.Unmarshal(data, &dialogs); err != nil {
		log.Fatalf("Failed to parse JSON: %v", err)
	}
	fmt.Printf("Loaded %d dialog pairs\n", len(dialogs))

	// Convert to training format
	pairs := make([][]string, len(dialogs))
	for i, d := range dialogs {
		pairs[i] = []string{d.User, d.Assistant}
	}

	// Train model
	fmt.Printf("Training %d-gram model...\n", *n)
	model = ngram.NewNGramModel(*n)
	model.Train(pairs)

	vocabSize, numContexts, totalNgrams := model.GetStats()
	modelStats = Stats{
		VocabSize:   vocabSize,
		NumContexts: numContexts,
		TotalNgrams: totalNgrams,
	}

	fmt.Printf("Model ready: %d vocab, %d contexts, %d patterns\n", vocabSize, numContexts, totalNgrams)
	fmt.Println()

	// Set up HTTP routes
	http.HandleFunc("/", handleIndex)
	http.HandleFunc("/api/query", handleQuery)
	http.HandleFunc("/api/stats", handleStats)
	http.Handle("/static/", http.StripPrefix("/static/", http.FileServer(http.Dir("web/static"))))

	fmt.Printf("Starting server on http://localhost:%d\n", *port)
	fmt.Println("Press Ctrl+C to stop")
	log.Fatal(http.ListenAndServe(fmt.Sprintf(":%d", *port), nil))
}

func handleIndex(w http.ResponseWriter, r *http.Request) {
	tmpl, err := template.ParseFiles("web/templates/index.html")
	if err != nil {
		http.Error(w, "Template error", http.StatusInternalServerError)
		return
	}
	tmpl.Execute(w, nil)
}

func handleQuery(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req QueryRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "Invalid request", http.StatusBadRequest)
		return
	}

	resp := QueryResponse{
		Stats:    modelStats,
		Executed: false,
	}

	// Check if this is a confirmation request
	if req.Confirm != "" && executeMode {
		// User confirmed execution of dangerous command
		timestamp := time.Now().Format("2006-01-02 15:04:05")
		logEntry := fmt.Sprintf("[%s] CONFIRMED EXEC: %s", timestamp, req.Confirm)
		commandLog = append(commandLog, logEntry)
		log.Println(logEntry)

		output, execErr := executeCommand(req.Confirm)
		resp.Executed = true
		resp.Command = req.Confirm
		resp.Output = output
		if execErr != nil {
			resp.ExecError = execErr.Error()
		}
		resp.Response = fmt.Sprintf("Executed (confirmed): %s", req.Confirm)
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
		return
	}

	// Check if input looks like a direct command (starts with known pentest tools)
	pentestTools := []string{"nmap", "sqlmap", "nikto", "gobuster", "hydra", "john", "hashcat",
		"dirb", "ffuf", "wpscan", "msfconsole", "searchsploit", "responder", "ettercap",
		"aircrack-ng", "wireshark", "tcpdump", "netcat", "nc", "masscan", "nuclei"}

	queryLower := strings.ToLower(strings.TrimSpace(req.Query))
	for _, tool := range pentestTools {
		if strings.HasPrefix(queryLower, tool+" ") || queryLower == tool {
			// This looks like a direct pentest command - require confirmation
			resp.NeedsConfirm = true
			resp.PendingCommand = req.Query
			resp.Response = fmt.Sprintf("⚠️ PENTEST COMMAND DETECTED\nCommand: %s\n\nThis is a potentially dangerous operation. Click CONFIRM to execute.", req.Query)
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(resp)
			return
		}
	}

	// Check for natural language patterns with targets (e.g., "scan 192.168.1.1")
	words := strings.Fields(queryLower)
	if len(words) >= 2 {
		action := words[0]
		target := strings.Join(words[1:], " ")

		// Map natural language to pentest commands
		var cmd string
		switch action {
		case "scan":
			cmd = fmt.Sprintf("./bin/ipintel -target %s -quick", target)
		case "intel":
			cmd = fmt.Sprintf("./bin/ipintel -target %s -quick", target)
		case "portscan":
			cmd = fmt.Sprintf("./bin/portscan -target %s -full -workers 1000", target)
		case "quickscan":
			cmd = fmt.Sprintf("./bin/portscan -target %s -quick", target)
		case "fullscan":
			cmd = fmt.Sprintf("./bin/portscan -target %s -full -workers 1000", target)
		case "netscan":
			cmd = fmt.Sprintf("./bin/netscan -target %s", target)
		case "vulnscan":
			cmd = fmt.Sprintf("nmap --script vuln %s", target)
		case "webscan":
			cmd = fmt.Sprintf("nikto -h %s", target)
		case "sqlinject":
			cmd = fmt.Sprintf("sqlmap -u %s --batch", target)
		case "bruteforce":
			cmd = fmt.Sprintf("hydra -l admin -P /usr/share/wordlists/rockyou.txt %s ssh", target)
		case "dirscan":
			cmd = fmt.Sprintf("gobuster dir -u %s -w /usr/share/wordlists/dirb/common.txt", target)
		}

		if cmd != "" {
			resp.NeedsConfirm = true
			resp.PendingCommand = cmd
			resp.Response = fmt.Sprintf("⚠️ PENTEST COMMAND DETECTED\nCommand: %s\n\nThis is a potentially dangerous operation. Click CONFIRM to execute.", cmd)
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(resp)
			return
		}
	}

	// Generate response using N-gram model
	response := model.Generate(req.Query, 20)

	// Format response
	if response == "" {
		response = "No matching pattern found. Try rephrasing your query."
	}

	// Check if response requires confirmation (dangerous pentest commands)
	if strings.HasPrefix(strings.ToUpper(response), "CONFIRM:") {
		cmdStr := strings.TrimSpace(strings.TrimPrefix(response, "CONFIRM:"))
		cmdStr = strings.TrimSpace(strings.TrimPrefix(cmdStr, "confirm:"))

		resp.NeedsConfirm = true
		resp.PendingCommand = cmdStr
		resp.Response = fmt.Sprintf("⚠️ PENTEST COMMAND DETECTED\nCommand: %s\n\nThis is a potentially dangerous operation. Click CONFIRM to execute.", cmdStr)
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
		return
	}

	// Check if response contains executable command (safe commands)
	if strings.HasPrefix(strings.ToUpper(response), "EXECUTE:") {
		cmdStr := strings.TrimSpace(strings.TrimPrefix(response, "EXECUTE:"))
		cmdStr = strings.TrimSpace(strings.TrimPrefix(cmdStr, "execute:"))

		if executeMode && cmdStr != "" {
			// Log the command
			timestamp := time.Now().Format("2006-01-02 15:04:05")
			logEntry := fmt.Sprintf("[%s] EXEC: %s", timestamp, cmdStr)
			commandLog = append(commandLog, logEntry)
			log.Println(logEntry)

			// Execute the command
			output, execErr := executeCommand(cmdStr)
			resp.Executed = true
			resp.Command = cmdStr
			resp.Output = output
			if execErr != nil {
				resp.ExecError = execErr.Error()
			}
			resp.Response = fmt.Sprintf("Executed: %s", cmdStr)
		} else if !executeMode {
			resp.Response = fmt.Sprintf("Command identified: %s\n(Execution disabled - start server with --execute flag)", cmdStr)
			resp.Command = cmdStr
		}
	} else {
		// Make response more presentable for non-execute responses
		if len(response) > 0 {
			response = strings.ToUpper(response[:1]) + response[1:]
			if !strings.HasSuffix(response, ".") && !strings.HasSuffix(response, "!") && !strings.HasSuffix(response, "?") {
				response += "."
			}
		}
		resp.Response = response
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

// executeCommand runs a shell command and returns output
func executeCommand(cmdStr string) (string, error) {
	// Use bash to execute the command
	cmd := exec.Command("bash", "-c", cmdStr)

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	// Set timeout
	done := make(chan error)
	go func() {
		done <- cmd.Run()
	}()

	select {
	case err := <-done:
		output := stdout.String()
		if stderr.Len() > 0 {
			output += "\n[STDERR]\n" + stderr.String()
		}
		return output, err
	case <-time.After(30 * time.Second):
		cmd.Process.Kill()
		return "", fmt.Errorf("command timed out after 30 seconds")
	}
}

func handleStats(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(modelStats)
}
