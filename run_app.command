#!/bin/bash
# Standalone Native Desktop App Launcher
# Double-click this script from Finder to run the native desktop window.
# Requires 0 browser tabs and 0 localhost ports.

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

if [ -f "/Users/akotari/sudoku-solver-env/bin/activate" ]; then
    source "/Users/akotari/sudoku-solver-env/bin/activate"
fi

python3 gui.py
