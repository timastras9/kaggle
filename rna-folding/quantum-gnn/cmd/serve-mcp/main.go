// cmd/serve-mcp/main.go
// Production MCP Server for Quantum Generative GNN
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	"quantum-generative-gnn/pkg/mcp"
)

func main() {
	// Command-line flags
	port := flag.Int("port", 8080, "Port to run MCP server on")
	flag.Parse()

	// ASCII art banner
	printBanner()

	// Create and start MCP server
	server := mcp.NewMCPServer(*port)

	// Handle graceful shutdown
	go handleShutdown()

	// Start server
	fmt.Printf("\n")
	if err := server.Start(); err != nil {
		log.Fatalf("❌ Server failed: %v\n", err)
	}
}

func printBanner() {
	banner := `
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║    ██████╗ ██╗   ██╗ █████╗ ███╗   ██╗████████╗██╗   ██╗ ║
║   ██╔═══██╗██║   ██║██╔══██╗████╗  ██║╚══██╔══╝██║   ██║ ║
║   ██║   ██║██║   ██║███████║██╔██╗ ██║   ██║   ██║   ██║ ║
║   ██║▄▄ ██║██║   ██║██╔══██║██║╚██╗██║   ██║   ██║   ██║ ║
║   ╚██████╔╝╚██████╔╝██║  ██║██║ ╚████║   ██║   ╚██████╔╝ ║
║    ╚══▀▀═╝  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═╝    ╚═════╝  ║
║                                                           ║
║          Generative Graph Neural Network                 ║
║         🔬 Quantum Computing + 🧠 Deep Learning          ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
`
	fmt.Println(banner)
	fmt.Println("   Version: 1.0.0")
	fmt.Println("   Status:  Production Ready")
	fmt.Println("   Mode:    MCP Server")
	fmt.Println("")
}

func handleShutdown() {
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)

	<-sigChan

	fmt.Println()
	fmt.Println("🛑 Shutting down gracefully...")
	fmt.Println("👋 Goodbye!")
	os.Exit(0)
}
