#!/usr/bin/env python3
"""
Native Desktop GUI for Sudoku Vision & Autonomous Solver.
Runs as a 100% self-contained native desktop window with zero browser or port dependencies.
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

from pipeline import SudokuPipeline
from sudoku_solver import solve_sudoku, validate_sudoku_grid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')

class SudokuGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Sudoku Vision Solver — Standalone Desktop App")
        self.root.geometry("1180x760")
        self.root.minsize(980, 640)

        # Apply native-friendly styling
        self.style = ttk.Style()
        try:
            self.style.theme_use('aqua')
        except Exception:
            pass

        self.pipeline = SudokuPipeline()
        self.current_result = None
        self.active_view = "scan_vis"
        self.initial_clues = [[0]*9 for _ in range(9)]
        self.cells = [[None]*9 for _ in range(9)]
        self.current_display_img = None

        self._build_ui()

        # Automatically load Sample 1 on launch
        sample1_path = os.path.join(SAMPLES_DIR, "sample_app_screenshot.png")
        if os.path.exists(sample1_path):
            self.root.after(100, lambda: self.process_image_async(sample1_path))

    def _build_ui(self):
        # 1. Top Control Bar
        top_frame = ttk.Frame(self.root, padding="10 8 10 8")
        top_frame.pack(side=tk.TOP, fill=tk.X)

        title_label = ttk.Label(
            top_frame, text="Sudoku Vision Solver", font=("Helvetica", 16, "bold")
        )
        title_label.pack(side=tk.LEFT, padx=(0, 20))

        ttk.Label(top_frame, text="Quick Presets:").pack(side=tk.LEFT, padx=(0, 5))

        btn1 = ttk.Button(top_frame, text="📱 Sample 1 (App)", command=lambda: self.load_preset("sample_app_screenshot.png"))
        btn1.pack(side=tk.LEFT, padx=3)

        btn2 = ttk.Button(top_frame, text="📰 Sample 2 (Print)", command=lambda: self.load_preset("sample_digital_print.png"))
        btn2.pack(side=tk.LEFT, padx=3)

        btn3 = ttk.Button(top_frame, text="📜 Sample 3 (Paper)", command=lambda: self.load_preset("sample_textured_paper.jpg"))
        btn3.pack(side=tk.LEFT, padx=3)

        open_btn = ttk.Button(top_frame, text="📂 Open Image...", command=self.open_file_dialog)
        open_btn.pack(side=tk.RIGHT, padx=5)

        ttk.Separator(self.root, orient=tk.HORIZONTAL).pack(fill=tk.X)

        # 2. Main Content Split Pane
        content_frame = ttk.Frame(self.root, padding="10")
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Left Column: Image Viewer (expand=True)
        left_panel = ttk.Frame(content_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # View Mode Selector Buttons
        view_tabs_frame = ttk.Frame(left_panel)
        view_tabs_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))

        self.btn_scan = ttk.Button(view_tabs_frame, text="1. Scan & Detections", command=lambda: self.set_view("scan_vis"))
        self.btn_scan.pack(side=tk.LEFT, padx=2)

        self.btn_overlay = ttk.Button(view_tabs_frame, text="2. Solution Overlay", command=lambda: self.set_view("solved_overlay"))
        self.btn_overlay.pack(side=tk.LEFT, padx=2)

        self.btn_grid = ttk.Button(view_tabs_frame, text="3. Solved Grid", command=lambda: self.set_view("solved_grid"))
        self.btn_grid.pack(side=tk.LEFT, padx=2)

        self.btn_orig = ttk.Button(view_tabs_frame, text="Original Image", command=lambda: self.set_view("original"))
        self.btn_orig.pack(side=tk.LEFT, padx=2)

        # Image Canvas Container
        self.canvas_frame = tk.Frame(left_panel, bg="#0f172a", relief=tk.SUNKEN, bd=1)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas_frame.bind("<Configure>", self._on_canvas_resize)

        self.image_label = tk.Label(self.canvas_frame, bg="#0f172a", text="Select a sample above or open an image...", fg="#94a3b8")
        self.image_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        # Right Column: 9x9 Board & Controls
        right_panel = ttk.Frame(content_frame, width=420)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))

        board_header = ttk.Frame(right_panel)
        board_header.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(board_header, text="Extracted 9×9 Board", font=("Helvetica", 14, "bold")).pack(side=tk.LEFT)
        self.badge_label = ttk.Label(board_header, text="Ready", font=("Helvetica", 11, "bold"), foreground="#059669")
        self.badge_label.pack(side=tk.RIGHT)

        # 9x9 Board Frame
        board_outer = tk.Frame(right_panel, bg="#1e293b", bd=3)
        board_outer.pack(fill=tk.NONE, pady=5)

        for br in range(3):
            for bc in range(3):
                box_frame = tk.Frame(board_outer, bg="#334155", bd=2, relief=tk.RIDGE)
                box_frame.grid(row=br, column=bc, padx=2, pady=2)
                for ir in range(3):
                    for ic in range(3):
                        r = br * 3 + ir
                        c = bc * 3 + ic
                        entry = tk.Entry(
                            box_frame,
                            width=3,
                            font=("Helvetica", 16, "bold"),
                            justify="center",
                            bd=1,
                            relief=tk.SOLID,
                            bg="#ffffff",
                            fg="#1e293b"
                        )
                        entry.grid(row=ir, column=ic, padx=1, pady=1, ipady=4)
                        entry.bind("<KeyRelease>", lambda e, row=r, col=c: self._on_cell_change(row, col))
                        self.cells[r][c] = entry

        # Action Buttons
        btn_frame = ttk.Frame(right_panel)
        btn_frame.pack(fill=tk.X, pady=(15, 0))

        solve_btn = tk.Button(
            btn_frame,
            text="⚡ Solve Array",
            bg="#10b981",
            fg="black",
            font=("Helvetica", 12, "bold"),
            relief=tk.RAISED,
            bd=2,
            padx=12,
            pady=8,
            command=self.solve_current_grid
        )
        solve_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        reset_btn = tk.Button(
            btn_frame,
            text="Clear",
            bg="#e2e8f0",
            fg="#334155",
            font=("Helvetica", 11),
            relief=tk.RAISED,
            bd=1,
            padx=10,
            pady=8,
            command=self.clear_board
        )
        reset_btn.pack(side=tk.RIGHT, padx=(5, 0))

        # Information card
        info_frame = tk.Frame(right_panel, bg="#f8fafc", bd=1, relief=tk.SOLID)
        info_frame.pack(fill=tk.X, pady=(15, 0))
        self.info_text = tk.Label(
            info_frame,
            text="• Blue digits: Initial scanned clues\n• Green digits: Solution numbers\n• You can edit or enter numbers manually anytime",
            font=("Helvetica", 10),
            bg="#f8fafc",
            fg="#475569",
            justify=tk.LEFT,
            padx=10,
            pady=8
        )
        self.info_text.pack(fill=tk.X)

        # 3. Bottom Status Bar
        self.status_var = tk.StringVar(value="Ready. Standalone Native Desktop Window — 0 browser tabs or ports.")
        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding="4 2 4 2",
            font=("Helvetica", 10)
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def load_preset(self, filename):
        path = os.path.join(SAMPLES_DIR, filename)
        if os.path.exists(path):
            self.process_image_async(path)

    def open_file_dialog(self):
        path = filedialog.askopenfilename(
            title="Select Sudoku Puzzle Image",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"), ("All Files", "*.*")]
        )
        if path:
            self.process_image_async(path)

    def process_image_async(self, image_path):
        self.status_var.set(f"Scanning and solving: {os.path.basename(image_path)}...")
        self.badge_label.config(text="Scanning...", foreground="#d97706")
        self.image_label.config(text="Processing vision pipeline...")

        def worker():
            try:
                res = self.pipeline.process_image(image_path)
                self.root.after(0, lambda: self._on_pipeline_success(res, image_path))
            except Exception as e:
                self.root.after(0, lambda: self._on_pipeline_error(str(e)))

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def _on_pipeline_success(self, res, image_path):
        self.current_result = res
        self.initial_clues = [row[:] for row in res["scanned_array"]]
        clues_found = sum(1 for row in self.initial_clues for val in row if val != 0)

        # Display on board
        if res["is_solvable"] and res["solved_array"]:
            self._render_board(res["solved_array"], is_solved=True)
            self.badge_label.config(
                text=f"Solved ({res['solve_time_ms']:.1f} ms)", foreground="#059669"
            )
            self.status_var.set(
                f"Successfully scanned {clues_found} clues & solved in {res['solve_time_ms']:.2f} ms: {os.path.basename(image_path)}"
            )
        else:
            self._render_board(res["scanned_array"], is_solved=False)
            self.badge_label.config(text="Scanned", foreground="#2563eb")
            self.status_var.set(
                f"Scanned {clues_found} clues: {res.get('error') or 'Puzzle requires verification'}"
            )

        self.set_view("scan_vis")

    def _on_pipeline_error(self, err_msg):
        self.badge_label.config(text="Error", foreground="#dc2626")
        self.status_var.set(f"Error: {err_msg}")
        messagebox.showerror("Scan Error", f"Could not process image:\n{err_msg}")

    def set_view(self, view_key):
        self.active_view = view_key
        if not self.current_result:
            return

        img_bgr = None
        if view_key == "scan_vis":
            img_bgr = self.current_result["scan_visualization"]
        elif view_key == "solved_overlay":
            img_bgr = self.current_result["solved_original_overlay"]
        elif view_key == "solved_grid":
            img_bgr = self.current_result["solved_warped_overlay"]
        elif view_key == "original":
            img_bgr = self.current_result["original_image"]

        if img_bgr is not None:
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            self.current_display_img = Image.fromarray(img_rgb)
            self._update_image_display()

    def _on_canvas_resize(self, event):
        if self.current_display_img:
            self._update_image_display()

    def _update_image_display(self):
        if not self.current_display_img:
            return
        cw = max(200, self.canvas_frame.winfo_width())
        ch = max(200, self.canvas_frame.winfo_height())

        img = self.current_display_img.copy()
        img.thumbnail((cw - 20, ch - 20), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # keep reference

    def _render_board(self, grid, is_solved=False):
        for r in range(9):
            for c in range(9):
                val = grid[r][c]
                entry = self.cells[r][c]
                entry.delete(0, tk.END)
                if val != 0:
                    entry.insert(0, str(val))
                    if self.initial_clues[r][c] != 0:
                        entry.config(fg="#1d4ed8", bg="#eff6ff")  # Blue for initial clues
                    elif is_solved:
                        entry.config(fg="#15803d", bg="#f0fdf4")  # Green for solution
                    else:
                        entry.config(fg="#1e293b", bg="#ffffff")
                else:
                    entry.config(fg="#1e293b", bg="#ffffff")

    def _on_cell_change(self, r, c):
        val = self.cells[r][c].get().strip()
        if len(val) > 1:
            val = val[-1]
            self.cells[r][c].delete(0, tk.END)
            self.cells[r][c].insert(0, val)
        if val in "123456789":
            self.cells[r][c].config(fg="#1d4ed8", bg="#eff6ff")
        else:
            self.cells[r][c].delete(0, tk.END)
            self.cells[r][c].config(fg="#1e293b", bg="#ffffff")

    def solve_current_grid(self):
        grid = [[0]*9 for _ in range(9)]
        for r in range(9):
            for c in range(9):
                val = self.cells[r][c].get().strip()
                if val in "123456789":
                    grid[r][c] = int(val)

        is_valid, err = validate_sudoku_grid(grid)
        if not is_valid:
            messagebox.showwarning("Validation Warning", err)
            return

        success, sol, elapsed_ms, err = solve_sudoku(grid)
        if success and sol:
            self._render_board(sol, is_solved=True)
            self.badge_label.config(text=f"Solved ({elapsed_ms:.1f} ms)", foreground="#059669")
            self.status_var.set(f"Solved puzzle configuration in {elapsed_ms:.2f} ms!")
        else:
            messagebox.showerror("Solver Error", err or "No valid solution exists for this configuration.")

    def clear_board(self):
        self.initial_clues = [[0]*9 for _ in range(9)]
        for r in range(9):
            for c in range(9):
                self.cells[r][c].delete(0, tk.END)
                self.cells[r][c].config(fg="#1e293b", bg="#ffffff")
        self.badge_label.config(text="Ready", foreground="#059669")
        self.status_var.set("Board cleared.")

def main():
    root = tk.Tk()
    app = SudokuGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()
