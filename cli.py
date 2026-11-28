#!/usr/bin/env python3
"""
Command-Line Interface for Sudoku Vision & Solver.
Usage:
    python cli.py <path_to_sudoku_image> [--output-dir <dir>]
"""

import os
import sys
import argparse
import cv2
import json

from pipeline import SudokuPipeline
from sudoku_solver import format_grid

def main():
    parser = argparse.ArgumentParser(
        description="Scan an image of a Sudoku puzzle, identify the initial digits, create the array, and solve it."
    )
    parser.add_argument("image_path", help="Path to the Sudoku image file")
    parser.add_argument(
        "--output-dir", "-o", default=None,
        help="Directory to save visual output artifacts (defaults to './output')"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output raw JSON array results"
    )

    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Error: File '{args.image_path}' not found.", file=sys.stderr)
        sys.exit(1)

    print(f"\n" + "="*50)
    print(f" Processing: {os.path.basename(args.image_path)}")
    print("="*50)

    pipeline = SudokuPipeline()
    result = pipeline.process_image(args.image_path)

    print("\n[1] SCANNED 9x9 ARRAY (Detected Initial Clues):")
    print(format_grid(result["scanned_array"]))

    clue_count = sum(1 for row in result["scanned_array"] for val in row if val != 0)
    print(f"\nTotal Clues Detected: {clue_count}/81 cells")

    if result["is_solvable"]:
        print(f"\n[2] SOLVED 9x9 ARRAY (Solved in {result['solve_time_ms']:.2f} ms):")
        print(format_grid(result["solved_array"]))
    else:
        print(f"\n[!] Solver Error: {result['error']}")

    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.image_path))[0]

    scan_vis_path = os.path.join(out_dir, f"{base_name}_scan_visualization.png")
    solved_warped_path = os.path.join(out_dir, f"{base_name}_solved_grid.png")
    solved_original_path = os.path.join(out_dir, f"{base_name}_solved_overlay.png")

    cv2.imwrite(scan_vis_path, result["scan_visualization"])
    cv2.imwrite(solved_warped_path, result["solved_warped_overlay"])
    cv2.imwrite(solved_original_path, result["solved_original_overlay"])

    print(f"\n[3] VISUAL ARTIFACTS SAVED:")
    print(f"  • Scan Detections: {scan_vis_path}")
    print(f"  • Solved Grid:     {solved_warped_path}")
    print(f"  • Solved Overlay:  {solved_original_path}")
    print("="*50 + "\n")

    if args.json:
        data = {
            "image": args.image_path,
            "clues_detected": clue_count,
            "scanned_array": result["scanned_array"],
            "is_solvable": result["is_solvable"],
            "solved_array": result["solved_array"],
            "solve_time_ms": result["solve_time_ms"],
            "error": result["error"]
        }
        print(json.dumps(data, indent=2))

if __name__ == "__main__":
    main()
