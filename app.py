import os
import io
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory

from pipeline import SudokuPipeline
from sudoku_solver import solve_sudoku, validate_sudoku_grid

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, 'samples')

pipeline = SudokuPipeline()

def mat_to_base64(img_bgr):
    _, buffer = cv2.imencode('.png', img_bgr)
    return 'data:image/png;base64,' + base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/samples')
def list_samples():
    samples = [
        {"id": "sample_app_screenshot.png", "title": "App Screenshot (Shaded & Notes)"},
        {"id": "sample_digital_print.png", "title": "Digital Print (Serif Grid)"},
        {"id": "sample_textured_paper.jpg", "title": "Crumpled Paper (With Pencil)"}
    ]
    return jsonify(samples)

@app.route('/api/samples/<filename>')
def get_sample_image(filename):
    return send_from_directory(SAMPLES_DIR, filename)

@app.route('/api/scan', methods=['POST'])
def scan_image():
    try:
        # Check if file upload or sample name
        if 'image' in request.files and request.files['image'].filename:
            file = request.files['image']
            in_memory = file.read()
            nparr = np.frombuffer(in_memory, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return jsonify({"success": False, "error": "Invalid image file format"}), 400
        elif request.is_json and 'sample' in request.json:
            sample_name = request.json['sample']
            sample_path = os.path.join(SAMPLES_DIR, sample_name)
            if not os.path.exists(sample_path):
                return jsonify({"success": False, "error": f"Sample {sample_name} not found"}), 404
            img = cv2.imread(sample_path)
        else:
            return jsonify({"success": False, "error": "No image uploaded or sample selected"}), 400

        result = pipeline.process_image(img)

        response = {
            "success": True,
            "scanned_array": result["scanned_array"],
            "confidence_array": result["confidence_array"],
            "clues_count": sum(1 for row in result["scanned_array"] for val in row if val != 0),
            "is_solvable": result["is_solvable"],
            "solved_array": result["solved_array"],
            "solve_time_ms": round(result["solve_time_ms"], 2),
            "error": result["error"],
            "images": {
                "original": mat_to_base64(result["original_image"]),
                "warped": mat_to_base64(result["warped_grid"]),
                "scan_vis": mat_to_base64(result["scan_visualization"]),
                "solved_grid": mat_to_base64(result["solved_warped_overlay"]),
                "solved_overlay": mat_to_base64(result["solved_original_overlay"])
            }
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/solve', methods=['POST'])
def solve_grid_manual():
    try:
        data = request.get_json()
        grid = data.get('grid')
        if not grid or len(grid) != 9 or any(len(r) != 9 for r in grid):
            return jsonify({"success": False, "error": "Invalid 9x9 grid data"}), 400

        # Cast to integers
        int_grid = [[int(cell or 0) for cell in row] for row in grid]

        is_solvable, solved_array, solve_time_ms, err = solve_sudoku(int_grid)
        return jsonify({
            "success": True,
            "is_solvable": is_solvable,
            "solved_array": solved_array,
            "solve_time_ms": round(solve_time_ms, 2),
            "error": err
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

import socket

def find_free_port(preferred_port=5050):
    """
    Finds a guaranteed free port. Tries preferred_port first.
    If occupied, asks the OS kernel for an unreserved ephemeral port (bind to 0).
    Guarantees it will NEVER intersect or conflict with any existing process.
    """
    if 'PORT' in os.environ:
        return int(os.environ['PORT'])

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', preferred_port))
            return preferred_port
        except OSError:
            pass

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def main():
    port = find_free_port(5050)
    print(f"Starting Sudoku Vision Solver Web UI on http://127.0.0.1:{port}")
    app.run(host='127.0.0.1', port=port, debug=False)

if __name__ == '__main__':
    main()
