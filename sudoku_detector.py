"""
Sudoku Grid and Cell Detector.
Handles grid boundary localization, perspective transformation,
cell extraction, and digit ROI isolation.
"""

import cv2
import numpy as np

def order_corner_points(pts):
    """
    Orders 4 points in top-left, top-right, bottom-right, bottom-left order.
    """
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # Top-left has smallest sum
    rect[2] = pts[np.argmax(s)]       # Bottom-right has largest sum
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # Top-right has smallest difference
    rect[3] = pts[np.argmax(diff)]    # Bottom-left has largest difference
    return rect

def find_sudoku_grid(image):
    """
    Finds the 4 corners of the outer Sudoku grid in an image.
    Uses adaptive thresholding, morphological closing, and convex hull polygon approximation.
    Falls back to image bounding box if no quad is found.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    # Find external contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")

    # Sort by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    img_area = h * w

    for c in contours[:5]:
        area = cv2.contourArea(c)
        if area < 0.20 * img_area:
            continue
        
        # Try direct approxPolyDP
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return order_corner_points(approx.reshape(4, 2))
        
        # Try convex hull approxPolyDP (rejects small intrusions like pencils/fingers)
        hull = cv2.convexHull(c)
        hull_peri = cv2.arcLength(hull, True)
        hull_approx = cv2.approxPolyDP(hull, 0.02 * hull_peri, True)
        if len(hull_approx) == 4:
            return order_corner_points(hull_approx.reshape(4, 2))
        
        # MinAreaRect box
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        return order_corner_points(box)

    # Fallback to image boundary
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")

def warp_grid(image, corners, target_size=900):
    """
    Warps the quadrilateral grid bounded by corners to a square of target_size x target_size.
    Returns warped image, forward transform matrix M, and inverse transform matrix M_inv.
    """
    ordered = order_corner_points(corners)
    dst = np.array([
        [0, 0],
        [target_size - 1, 0],
        [target_size - 1, target_size - 1],
        [0, target_size - 1]
    ], dtype="float32")
    
    M = cv2.getPerspectiveTransform(ordered, dst)
    M_inv = cv2.getPerspectiveTransform(dst, ordered)
    warped = cv2.warpPerspective(image, M, (target_size, target_size))
    return warped, M, M_inv

def extract_cell_roi(cell_gray):
    """
    Analyzes a single 100x100 cell.
    Returns a standardized 28x28 normalized float ROI if a main digit is detected,
    or None if the cell is empty or contains only noise/pencil notes.
    """
    ch, cw = cell_gray.shape
    rng = int(cell_gray.max()) - int(cell_gray.min())
    if rng < 45:
        return None

    # Estimate background as the 90th percentile of brightness
    bg = np.percentile(cell_gray, 90)
    # Ink is significantly darker than background
    ink_mask = (cell_gray < (bg - 40)).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_mask)
    candidates = []
    
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[i]

        # Digit geometric constraints in ~70x70 inner cell:
        # - Height: 22 to 65 pixels (30% to 90% of cell)
        # - Width: 8 to 62 pixels
        # - Area: 100 to 1400 pixels (rejects tiny pencil notes and huge paper textures)
        # - Center: near center of cell
        if 20 <= h <= 66 and 7 <= w <= 62 and 100 <= area <= 1400:
            if abs(cx - cw / 2) < 24 and abs(cy - ch / 2) < 24:
                candidates.append((area, i, (x, y, w, h)))

    if not candidates:
        return None

    # Select the largest central candidate
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, label_idx, (x, y, w, h) = candidates[0]

    # Isolate only the selected digit component
    digit_crop = (labels[y:y+h, x:x+w] == label_idx).astype(np.uint8) * 255

    # Pad to square
    max_dim = max(h, w)
    pad_y = (max_dim - h) // 2
    pad_x = (max_dim - w) // 2
    padded = np.zeros((max_dim, max_dim), dtype=np.uint8)
    padded[pad_y:pad_y+h, pad_x:pad_x+w] = digit_crop

    # 15% uniform border margin
    border = max(2, int(max_dim * 0.15))
    padded = cv2.copyMakeBorder(padded, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)

    return resized.astype(np.float32) / 255.0
