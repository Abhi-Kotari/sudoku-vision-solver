import os
import sys
import unittest
import cv2

# Add parent directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import SudokuPipeline
from sudoku_solver import solve_sudoku, validate_sudoku_grid

class TestSudokuPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = SudokuPipeline()
        cls.samples_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'samples')

        # Ground truths
        cls.gt0 = [
            [3, 1, 6, 5, 4, 9, 0, 0, 0],
            [0, 0, 0, 6, 7, 2, 5, 0, 1],
            [7, 5, 2, 8, 0, 1, 0, 0, 0],
            [0, 0, 1, 2, 8, 0, 7, 0, 0],
            [5, 0, 0, 3, 9, 6, 0, 1, 0],
            [0, 0, 8, 1, 5, 7, 0, 9, 6],
            [0, 0, 3, 0, 1, 0, 0, 6, 0],
            [0, 0, 4, 0, 0, 0, 1, 0, 0],
            [1, 6, 5, 0, 2, 8, 0, 0, 0]
        ]

        cls.gt1 = [
            [0, 0, 2, 0, 7, 4, 0, 0, 0],
            [0, 0, 0, 3, 0, 9, 1, 6, 2],
            [9, 6, 3, 5, 1, 0, 4, 0, 7],
            [8, 7, 0, 0, 0, 0, 0, 0, 0],
            [0, 3, 0, 0, 0, 0, 0, 4, 0],
            [0, 0, 0, 0, 0, 0, 0, 9, 1],
            [3, 0, 7, 0, 4, 8, 5, 1, 6],
            [2, 5, 4, 1, 0, 3, 0, 0, 0],
            [0, 0, 0, 9, 5, 0, 2, 0, 0]
        ]

        cls.gt2 = [
            [0, 3, 0, 0, 7, 0, 5, 0, 0],
            [0, 2, 1, 0, 0, 0, 0, 6, 9],
            [5, 4, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 9, 0, 0, 0, 0, 0],
            [8, 9, 4, 2, 6, 3, 7, 0, 5],
            [0, 0, 0, 0, 0, 7, 0, 0, 0],
            [0, 0, 3, 0, 0, 0, 0, 2, 1],
            [1, 7, 0, 0, 0, 6, 4, 8, 0],
            [0, 0, 9, 0, 3, 0, 0, 5, 0]
        ]

    def test_sample_0_scan_and_solve(self):
        img_path = os.path.join(self.samples_dir, 'sample_app_screenshot.png')
        res = self.pipeline.process_image(img_path)
        self.assertEqual(res['scanned_array'], self.gt0)
        self.assertTrue(res['is_solvable'])
        self.assertIsNotNone(res['solved_array'])
        self.assertLess(res['solve_time_ms'], 50.0)

    def test_sample_1_scan_and_solve(self):
        img_path = os.path.join(self.samples_dir, 'sample_digital_print.png')
        res = self.pipeline.process_image(img_path)
        self.assertEqual(res['scanned_array'], self.gt1)
        self.assertTrue(res['is_solvable'])
        self.assertIsNotNone(res['solved_array'])
        self.assertLess(res['solve_time_ms'], 50.0)

    def test_sample_2_scan_and_solve(self):
        img_path = os.path.join(self.samples_dir, 'sample_textured_paper.jpg')
        res = self.pipeline.process_image(img_path)
        self.assertEqual(res['scanned_array'], self.gt2)
        self.assertTrue(res['is_solvable'])
        self.assertIsNotNone(res['solved_array'])
        self.assertLess(res['solve_time_ms'], 50.0)

    def test_sudoku_validator(self):
        # Valid grid
        valid, err = validate_sudoku_grid(self.gt0)
        self.assertTrue(valid)
        self.assertIsNone(err)

        # Invalid grid (collision in row)
        bad_grid = [row[:] for row in self.gt0]
        bad_grid[0][1] = 3  # duplicate 3 in row 0
        valid, err = validate_sudoku_grid(bad_grid)
        self.assertFalse(valid)
        self.assertIn("Rule violation", err)

if __name__ == '__main__':
    unittest.main()
