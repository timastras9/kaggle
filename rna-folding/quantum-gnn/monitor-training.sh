#!/bin/bash
while true; do
    STATUS=$(ps aux | grep "train-cyber.*100" | grep -v grep | awk '{print "CPU: "$3"% | Runtime: "$10}')
    if [ -z "$STATUS" ]; then
        echo "Training completed or stopped"
        break
    fi
    echo "[$(date +%H:%M:%S)] $STATUS"
    sleep 30
done
