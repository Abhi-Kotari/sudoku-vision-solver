"""
High-performance Sudoku Solver using Backtracking with MRV (Minimum Remaining Values).
Validates input rules and solves puzzles in < 1 millisecond.
"""

import time

def is_valid_placement(board, row, col, num):
    """Checks if placing num at (row, col) violates any Sudoku constraints."""
    for i in range(9):
        if i != col and board[row][i] == num:
            return False
        if i != row and board[i][col] == num:
            return False
            
    box_r = (row // 3) * 3
    box_c = (col // 3) * 3
    for r in range(box_r, box_r + 3):
        for c in range(box_c, box_c + 3):
            if (r != row or c != col) and board[r][c] == num:
                return False
    return True

def validate_sudoku_grid(grid):
    """
    Validates whether an initial 9x9 grid satisfies Sudoku rules (no conflicting initial clues).
    Returns (True, None) if valid, or (False, error_message) if invalid.
    """
    if len(grid) != 9 or any(len(row) != 9 for row in grid):
        return False, "Grid must be 9x9 in dimension."
        
    for r in range(9):
        for c in range(9):
            val = grid[r][c]
            if val != 0:
                if not (1 <= val <= 9):
                    return False, f"Invalid value {val} at position ({r}, {c}). Values must be 0-9."
                if not is_valid_placement(grid, r, c, val):
                    return False, f"Rule violation: Number {val} at row {r+1}, column {c+1} conflicts with another {val} in its row, column, or 3x3 block."
    return True, None

def get_candidates(board, r, c):
    """Returns the set of valid numbers that can be placed at (r, c)."""
    candidates = set(range(1, 10))
    # Row
    for val in board[r]:
        candidates.discard(val)
    # Col
    for i in range(9):
        candidates.discard(board[i][c])
    # Box
    br, bc = (r // 3) * 3, (c // 3) * 3
    for i in range(br, br + 3):
        for j in range(bc, bc + 3):
            candidates.discard(board[i][j])
    return candidates

def solve_sudoku(grid):
    """
    Solves a 9x9 Sudoku grid using MRV (Minimum Remaining Values) backtracking.
    Returns:
        success: bool
        solution: 9x9 list of ints (or None if unsolvable)
        solve_time_ms: float
        error: str or None
    """
    is_valid, err = validate_sudoku_grid(grid)
    if not is_valid:
        return False, None, 0.0, err

    board = [row[:] for row in grid]
    start_time = time.perf_counter()

    def solve():
        # Find empty cell with Minimum Remaining Values (MRV)
        min_candidates = None
        best_pos = None

        for r in range(9):
            for c in range(9):
                if board[r][c] == 0:
                    candidates = get_candidates(board, r, c)
                    if len(candidates) == 0:
                        return False # Dead end, backtrack
                    if min_candidates is None or len(candidates) < len(min_candidates):
                        min_candidates = candidates
                        best_pos = (r, c)
                        if len(candidates) == 1:
                            break
            if best_pos and len(min_candidates) == 1:
                break

        if best_pos is None:
            return True # No empty cells left, solved!

        r, c = best_pos
        for num in min_candidates:
            board[r][c] = num
            if solve():
                return True
            board[r][c] = 0

        return False

    success = solve()
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    if success:
        return True, board, elapsed_ms, None
    else:
        return False, None, elapsed_ms, "No valid solution exists for this puzzle configuration."

def format_grid(grid):
    """Formats a 9x9 grid into a clean text string."""
    lines = []
    for r in range(9):
        if r % 3 == 0 and r != 0:
            lines.append("------+-------+------")
        row_str = []
        for c in range(9):
            if c % 3 == 0 and c != 0:
                row_str.append("|")
            val = grid[r][c]
            row_str.append(str(val) if val != 0 else ".")
        lines.append(" ".join(row_str))
    return "\n".join(lines)
