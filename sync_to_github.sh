#!/bin/bash
# Continuous Sync Script to GitHub
# Stages all changes, commits, and pushes to origin main.

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "========================================================"
echo " Syncing Sudoku Vision Solver to GitHub..."
echo "========================================================"

# Check if there are any changes
if [ -z "$(git status --porcelain)" ]; then
    echo "No local changes to commit. Pushing any unpushed commits..."
    git push origin main
    echo "GitHub is fully up to date!"
    exit 0
fi

# Stage all files
git add .

# Commit message
MSG="${1:-Update and sustain push: $(date '+%Y-%m-%d %H:%M:%S')}"
git commit -m "$MSG"

# Push to GitHub
git push origin main

echo "========================================================"
echo " Successfully pushed to https://github.com/Abhi-Kotari/sudoku-vision-solver"
echo "========================================================"
