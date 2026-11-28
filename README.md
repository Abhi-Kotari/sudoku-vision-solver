# Sudoku Vision & Autonomous Solver

An autonomous computer vision and constraint satisfaction system that ingests an image of a Sudoku puzzle (photo, screenshot, or scan), locates the grid, recognizes the digits using a convolutional neural network (CNN), constructs the 9x9 board array, and computes the solution in under 2 milliseconds.

---

## ⚡ Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Command-Line Usage
Scan and solve any puzzle image from the terminal:
```bash
python cli.py samples/sample_app_screenshot.png
```
*Optional: pass `--json` to output structured JSON data, or `--no-vis` to skip image artifact generation.*

### 3. Interactive Web & Desktop App
Start the interactive application:
```bash
python app.py
```
Or launch directly in a standalone desktop window on macOS:
```bash
./run_app.command
```

---

## 🧩 Python API

```python
import cv2
from pipeline import SudokuPipeline

pipeline = SudokuPipeline()
image = cv2.imread("samples/sample_digital_print.png")

result = pipeline.process_image(image)

print("Scanned Clues:", result["scanned_array"])
print("Solved Grid:", result["solved_array"])
print(f"Solved in {result['solve_time_ms']} ms")
```

---

## 🔬 Pipeline Overview

1. **Grid Localization**: Detects puzzle boundaries using adaptive thresholding and contour convex hull polygon approximation.
2. **Perspective Rectification**: Unwarps angled photos and skewed perspective into a normalized 900x900 pixel plane.
3. **Cell Segmentation & Noise Filtering**: Splits the board into 81 cells, filtering out grid lines, paper wrinkles, colored cell backgrounds, and tiny pencil notes.
4. **Neural Digit Classifier**: PyTorch CNN trained across multiple typography families to recognize digits (1–9).
5. **MRV Constraint Solver**: Backtracking solver using the Minimum Remaining Values (MRV) heuristic and forward checking to solve valid configurations in under 2ms.
6. **Visual Overlay**: Inverts the homography matrix to project the solved digits directly back onto the original photo.

---

## 📁 Repository Structure

```
├── pipeline.py            # End-to-end vision & solver pipeline orchestrator
├── sudoku_detector.py     # Grid localization, unwarping & cell extraction
├── digit_recognizer.py    # PyTorch CNN model architecture & inference
├── sudoku_solver.py       # MRV backtracking solver & board validation
├── cli.py                 # Command-line interface
├── app.py                 # Flask web backend & API
├── launcher.c             # Standalone macOS app launcher
├── run_app.command        # Desktop shell launcher
├── models/
│   └── digit_cnn.pt       # Trained PyTorch CNN weights
├── samples/               # Sample puzzle images (screenshot, print, paper)
├── templates/
│   └── index.html         # Apple HIG web interface
└── tests/
    └── test_pipeline.py   # Verification test suite
```

---

## 🧪 Testing

Run the test suite to verify end-to-end scanning and solving accuracy:
```bash
python -m unittest discover -s tests
```
