#!/bin/bash
# Double-clickable launcher for Sudoku Vision & Solver
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Activate virtual environment
if [ -f "/Users/akotari/sudoku-solver-env/bin/activate" ]; then
    source "/Users/akotari/sudoku-solver-env/bin/activate"
fi

echo "========================================================"
echo " Starting Sudoku Vision Solver..."
echo " Opening http://127.0.0.1:5050 in your default browser..."
echo " Press Ctrl+C in this terminal window to stop the server."
echo "========================================================"

# Open browser once server starts
(sleep 1.2 && open "http://127.0.0.1:5050") &

# Start server
python3 app.py
