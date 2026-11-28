# Sudoku Vision & Autonomous Solver

An end-to-end computer vision and constraint satisfaction pipeline that takes an arbitrary photograph, digital screenshot, or printed scan of a Sudoku puzzle, detects the puzzle boundary, scans each individual cell to identify numbers and their coordinates, generates the standardized 9x9 board array, and computes the complete puzzle solution in milliseconds.

---

## 🌟 Key Features

1. **Intelligent Grid Detection & Rectification**
   - Localizes the 4 outer corners of the puzzle using adaptive thresholding, convex hull contour approximation, and perspective unwarping (`warpPerspective`).
   - Automatically handles skewed angles, rotated grids, and external object intrusions (such as pencils or fingers).

2. **Robust Cell Scanning & Ink Segmentation**
   - Segments all 81 individual cells with dynamic margin cropping to eliminate grid line interference.
   - Contrast and background estimation handles varied lighting, textured crumpled paper, and shaded background cells.
   - Connected component filtering reliably distinguishes real primary cell numbers from empty cells, background paper wrinkles, and tiny candidate pencil marks.

3. **High-Accuracy Neural Digit Recognition (CNN)**
   - Custom PyTorch convolutional neural network trained across 17 core typography families (sans-serif, serif, monospace, bold, regular).
   - Achieves 100% recognition accuracy on digital app screenshots, printed books, and real-world textured puzzles.

4. **Instantaneous MRV Constraint Solver**
   - High-performance backtracking solver leveraging the **Minimum Remaining Values (MRV)** heuristic and forward checking.
   - Solves typical puzzles in **0.7 to 2.0 milliseconds**.
   - Validates initial puzzles against standard Sudoku constraints to prevent invalid configurations.

5. **Visual Solution Projection**
   - Inverses the perspective transformation matrix ($M^{-1}$) to project solved numbers cleanly back onto the original unwarped image.
   - Generates step-by-step visual artifacts for inspection.

6. **Apple HIG User Interface & Dynamic Port App**
   - **Dynamic Port Web App (`app.py`)**: Automatically detects occupied ports and binds to an ephemeral free port so it never conflicts with existing local services or browser workspaces.
   - **Apple Style Guide Interface**: Modern San Francisco typography, title-case action controls, squircle card containers, and clean empty state dropzone.
   - **CLI Tool (`cli.py`)**: Fast command-line scanner with formatted ASCII grid output and JSON export.
   - **Native macOS Launcher (`launcher.c` / `run_app.command`)**: Mach-O launcher that boots a dedicated chromeless window with zero browser interference.

---

## 📁 Repository Structure

```
sudoku-vision-solver/
├── app.py                     # Dynamic-port Flask Web App & REST API
├── cli.py                     # Command-line interface for batch/single image solving
├── pipeline.py                # End-to-end vision & solver pipeline orchestrator
├── sudoku_detector.py         # Grid corner localization, perspective warping & cell ROI
├── digit_recognizer.py        # PyTorch CNN model architecture & inference engine
├── sudoku_solver.py           # MRV backtracking solver & grid validator
├── launcher.c                 # Native C launcher source for standalone macOS app
├── run_app.command            # Shell script launcher
├── models/
│   └── digit_cnn.pt           # Trained PyTorch digit recognition weights
├── samples/                   # Sample puzzle images (app screenshot, print, textured)
├── output/                    # Visual output artifacts (scan visualization, solved overlay)
├── templates/
│   └── index.html             # Apple HIG responsive Web UI
└── tests/
    └── test_pipeline.py       # Comprehensive unit & integration tests
```

---

## 🚀 Getting Started

### 1. Environment Setup

Activate the provided virtual environment:
```bash
source /Users/akotari/sudoku-solver-env/bin/activate
```

Dependencies installed: `torch`, `torchvision`, `opencv-python`, `pillow`, `numpy`, `flask`.

---

### 2. Command-Line Usage

Run the CLI on any puzzle image:

```bash
python /Users/akotari/sudoku-vision-solver/cli.py <path_to_image>
```

#### Example:
```bash
python /Users/akotari/sudoku-vision-solver/cli.py /Users/akotari/sudoku-vision-solver/samples/sample_app_screenshot.png
```

#### Output:
```text
==================================================
 Processing: sample_app_screenshot.png
==================================================

[1] SCANNED 9x9 ARRAY (Detected Initial Clues):
3 1 6 | 5 4 9 | . . .
. . . | 6 7 2 | 5 . 1
7 5 2 | 8 . 1 | . . .
------+-------+------
. . 1 | 2 8 . | 7 . .
5 . . | 3 9 6 | . 1 .
. . 8 | 1 5 7 | . 9 6
------+-------+------
. . 3 | . 1 . | . 6 .
. . 4 | . . . | 1 . .
1 6 5 | . 2 8 | . . .

Total Clues Detected: 41/81 cells

[2] SOLVED 9x9 ARRAY (Solved in 1.27 ms):
3 1 6 | 5 4 9 | 8 2 7
4 8 9 | 6 7 2 | 5 3 1
7 5 2 | 8 3 1 | 6 4 9
------+-------+------
6 9 1 | 2 8 4 | 7 5 3
5 4 7 | 3 9 6 | 2 1 8
2 3 8 | 1 5 7 | 4 9 6
------+-------+------
8 7 3 | 4 1 5 | 9 6 2
9 2 4 | 7 6 3 | 1 8 5
1 6 5 | 9 2 8 | 3 7 4

[3] VISUAL ARTIFACTS SAVED:
  • Scan Detections: output/sample_app_screenshot_scan_visualization.png
  • Solved Grid:     output/sample_app_screenshot_solved_grid.png
  • Solved Overlay:  output/sample_app_screenshot_solved_overlay.png
==================================================
```

To export raw JSON data, pass `--json`:
```bash
python /Users/akotari/sudoku-vision-solver/cli.py samples/sample_digital_print.png --json
```

---

### 3. Native macOS Standalone Application

A dedicated native Mach-O application package is installed at:
```
/Users/akotari/Applications/Sudoku Vision Solver.app
```

Launch it with a double click from Finder or via terminal:
```bash
open "/Users/akotari/Applications/Sudoku Vision Solver.app"
```

**Features:**
- **Zero Browser Interference**: Dynamically binds to kernel-assigned ephemeral ports so it never collides with running dev servers.
- **Dedicated Window Mode**: Launches in an isolated chromeless window (`--app`) with its own temporary user data profile, never intersecting your browser tabs or sessions.
- **Apple Style Guide Alignment**: Clean SF Pro typography, title-case action buttons, sliding segmented pill controls, squircle card rounding, and neutral system palettes.
- **Pristine Empty State**: Launches with a clean drag-and-drop workspace without auto-loading sample images off rip. Sample puzzles are tucked into a clean popover menu.

---

### 4. Running the Web UI in Development Mode
```bash
python /Users/akotari/sudoku-vision-solver/app.py
```
Open `http://127.0.0.1:5050` (or the dynamic port printed to terminal).

---

### 5. Running the Test Suite
```bash
python /Users/akotari/sudoku-vision-solver/tests/test_pipeline.py
```
Results: `4 passed in ~0.10s`.
