"""
End-to-End Sudoku Vision & Solving Pipeline.
Handles image ingestion, grid localization, cell scanning,
puzzle solving, and visual overlay synthesis.
"""

import os
import cv2
import numpy as np
from sudoku_detector import find_sudoku_grid, warp_grid, extract_cell_roi
from digit_recognizer import DigitRecognizer
from sudoku_solver import solve_sudoku, format_grid

class SudokuPipeline:
    def __init__(self, model_path=None):
        self.recognizer = DigitRecognizer(model_path) if model_path else DigitRecognizer()

    def process_image(self, image_path_or_array, target_size=900):
        """
        Executes the full scan-and-solve pipeline.
        
        Args:
            image_path_or_array: File path string or BGR numpy array.
            target_size: Size of normalized warped grid (default 900x900).
            
        Returns:
            dict containing:
                - original_image: Original input BGR image
                - warped_grid: 900x900 perspective-corrected grid
                - corners: 4 corners of detected grid in original image
                - scan_visualization: Image showing detected cells and digit bounding boxes
                - scanned_array: 9x9 list of ints representing initial clues
                - confidence_array: 9x9 list of floats (0.0 to 1.0)
                - is_solvable: bool
                - solved_array: 9x9 list of ints representing solution
                - solve_time_ms: time taken to solve
                - solved_warped_overlay: Warped grid with solved numbers rendered in empty cells
                - solved_original_overlay: Solved numbers projected back onto original image
                - error: Error message if solving or detection failed
        """
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array)
            if image is None:
                raise ValueError(f"Could not load image from '{image_path_or_array}'")
        else:
            image = image_path_or_array.copy()

        h, w = image.shape[:2]

        # Step 1: Detect grid corners and warp
        corners = find_sudoku_grid(image)
        warped, M, M_inv = warp_grid(image, corners, target_size=target_size)
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        cell_size = target_size // 9
        margin = int(cell_size * 0.15)

        scanned_array = [[0] * 9 for _ in range(9)]
        confidence_array = [[0.0] * 9 for _ in range(9)]
        cell_detections = []

        scan_vis = warped.copy()

        # Step 2: Cell-by-cell scan
        for r in range(9):
            for c in range(9):
                y1 = r * cell_size + margin
                y2 = (r + 1) * cell_size - margin
                x1 = c * cell_size + margin
                x2 = (c + 1) * cell_size - margin
                cell_gray = warped_gray[y1:y2, x1:x2]

                roi = extract_cell_roi(cell_gray)
                if roi is not None:
                    digit, conf = self.recognizer.predict(roi)
                    scanned_array[r][c] = digit
                    confidence_array[r][c] = round(conf, 3)
                    cell_detections.append({
                        "row": r,
                        "col": c,
                        "digit": digit,
                        "confidence": conf,
                        "bbox": (x1, y1, x2 - x1, y2 - y1)
                    })

                    # Draw visual indicator on scan_vis
                    cv2.rectangle(scan_vis, (x1, y1), (x2, y2), (0, 200, 50), 2)
                    label = f"{digit} ({int(conf*100)}%)"
                    cv2.putText(
                        scan_vis, label, (x1 + 4, y1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1, cv2.LINE_AA
                    )
                else:
                    # Draw subtle box for empty cell
                    cv2.rectangle(scan_vis, (x1, y1), (x2, y2), (200, 200, 200), 1)

        # Draw 3x3 major grid lines on scan visualization
        for i in range(1, 9):
            thickness = 3 if i % 3 == 0 else 1
            color = (50, 50, 50) if i % 3 == 0 else (180, 180, 180)
            cv2.line(scan_vis, (0, i * cell_size), (target_size, i * cell_size), color, thickness)
            cv2.line(scan_vis, (i * cell_size, 0), (i * cell_size, target_size), color, thickness)

        # Step 3: Solve the puzzle
        is_solvable, solved_array, solve_time_ms, err = solve_sudoku(scanned_array)

        # Step 4: Generate visual overlays
        solved_warped_overlay = warped.copy()
        text_mask = np.zeros((target_size, target_size, 3), dtype=np.uint8)

        if is_solvable and solved_array is not None:
            for r in range(9):
                for c in range(9):
                    # Only render solved digits for initially empty cells
                    if scanned_array[r][c] == 0:
                        sol_digit = solved_array[r][c]
                        # Center point of the cell
                        cx = c * cell_size + cell_size // 2
                        cy = r * cell_size + cell_size // 2

                        # Font settings
                        font = cv2.FONT_HERSHEY_DUPLEX
                        font_scale = 1.3
                        thickness = 2
                        text = str(sol_digit)
                        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                        tx = cx - tw // 2
                        ty = cy + th // 2

                        # Draw solution digit in vibrant green-blue
                        color = (40, 160, 40)
                        cv2.putText(
                            solved_warped_overlay, text, (tx, ty),
                            font, font_scale, color, thickness, cv2.LINE_AA
                        )
                        # Draw to transparent text mask for inverse warping
                        cv2.putText(
                            text_mask, text, (tx, ty),
                            font, font_scale, color, thickness + 1, cv2.LINE_AA
                        )

            # Project solution numbers back onto original image using M_inv
            warped_back = cv2.warpPerspective(text_mask, M_inv, (w, h))
            mask_gray = cv2.cvtColor(warped_back, cv2.COLOR_BGR2GRAY)
            _, binary_mask = cv2.threshold(mask_gray, 10, 255, cv2.THRESH_BINARY)
            
            solved_original_overlay = image.copy()
            inv_mask = cv2.bitwise_not(binary_mask)
            orig_bg = cv2.bitwise_and(solved_original_overlay, solved_original_overlay, mask=inv_mask)
            text_fg = cv2.bitwise_and(warped_back, warped_back, mask=binary_mask)
            solved_original_overlay = cv2.add(orig_bg, text_fg)
        else:
            solved_original_overlay = image.copy()

        return {
            "original_image": image,
            "warped_grid": warped,
            "corners": corners,
            "scan_visualization": scan_vis,
            "scanned_array": scanned_array,
            "confidence_array": confidence_array,
            "cell_detections": cell_detections,
            "is_solvable": is_solvable,
            "solved_array": solved_array,
            "solve_time_ms": solve_time_ms,
            "solved_warped_overlay": solved_warped_overlay,
            "solved_original_overlay": solved_original_overlay,
            "error": err
        }
