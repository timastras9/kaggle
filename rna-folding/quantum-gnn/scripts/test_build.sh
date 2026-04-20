#!/bin/bash
# Test script for quantum-generative-gnn
# Tests compilation and basic functionality

set -e

echo "╔════════════════════════════════════════╗"
echo "║  Quantum Generative GNN - Test Suite  ║"
echo "╚════════════════════════════════════════╝"
echo ""

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Test 1: Dependencies
echo -e "${YELLOW}[1/5]${NC} Checking Go dependencies..."
if go mod download; then
    echo -e "${GREEN}✓${NC} Dependencies downloaded"
else
    echo -e "${RED}✗${NC} Failed to download dependencies"
    exit 1
fi
echo ""

# Test 2: Compilation
echo -e "${YELLOW}[2/5]${NC} Testing compilation..."
if go build -v ./...; then
    echo -e "${GREEN}✓${NC} All packages compiled successfully"
else
    echo -e "${RED}✗${NC} Compilation failed"
    exit 1
fi
echo ""

# Test 3: Build training program
echo -e "${YELLOW}[3/5]${NC} Building training program..."
if go build -o bin/train cmd/train/main.go; then
    echo -e "${GREEN}✓${NC} Training program built: bin/train"
else
    echo -e "${RED}✗${NC} Failed to build training program"
    exit 1
fi
echo ""

# Test 4: Build MCP server
echo -e "${YELLOW}[4/5]${NC} Building MCP server..."
if go build -o bin/serve-mcp cmd/serve-mcp/main.go; then
    echo -e "${GREEN}✓${NC} MCP server built: bin/serve-mcp"
else
    echo -e "${RED}✗${NC} Failed to build MCP server"
    exit 1
fi
echo ""

# Test 5: Run go vet
echo -e "${YELLOW}[5/5]${NC} Running code analysis (go vet)..."
if go vet ./...; then
    echo -e "${GREEN}✓${NC} Code analysis passed"
else
    echo -e "${RED}✗${NC} Code analysis found issues"
    exit 1
fi
echo ""

echo "╔════════════════════════════════════════╗"
echo "║         All Tests Passed! ✓            ║"
echo "╚════════════════════════════════════════╝"
echo ""
echo "Build artifacts:"
echo "  - bin/train       : Training program"
echo "  - bin/serve-mcp   : MCP server"
echo ""
echo "Try running:"
echo "  ./bin/train --help"
echo "  ./bin/serve-mcp --help"
