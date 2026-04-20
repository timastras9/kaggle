#!/bin/bash
echo "=== Quantum GNN Training Monitor ==="
echo ""
ps aux | grep train-cyber | grep -v grep | head -1 | awk '{print "PID: "$2" | CPU: "$3"% | Runtime: "$10}'
echo ""
echo "Waiting for epoch output..."
echo "(Training is processing quantum circuits - first epoch takes several minutes)"
echo ""
echo "Check logs with: journalctl -f | grep -E 'Epoch|Loss'"
