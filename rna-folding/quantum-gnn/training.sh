  while true; do
    clear
    echo "╔═══════════════════════════════════════════╗"
    echo "║  Quantum GNN Training Monitor             ║"
    echo "╚═══════════════════════════════════════════╝"
    echo ""
    ps aux | grep "train-cyber --epochs 150" | grep -v grep | awk '{print 
  "PID:     "$2"\nCPU:     "$3"%\nMemory:  "$4"%\nRuntime: "$10}'
    echo ""
    echo "Epochs: 150 | LR: 0.001 (warmup+cosine) | Dataset: 250 
  conversations"
    echo ""
    echo "Training logs print every 10 epochs..."
    echo "(Press Ctrl+C to exit monitor)"
    sleep 5
  done
