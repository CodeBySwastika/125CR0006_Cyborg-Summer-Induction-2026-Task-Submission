#!/usr/bin/env python3
import cv2
import numpy as np


def analyze_arena(input_image):

    # ==========================================
    # LOAD IMAGE
    # ==========================================

    image = cv2.imread(input_image)

    if image is None:

        print("Error loading image.")
        return {}

    # ==========================================
    # INITIALIZE OUTPUT
    # ==========================================

    result = {

        "arena_size": None,
        "start": None,
        "goal": None,
        "special_cells": {}

    }

    # ==========================================
    # WRITE YOUR LOGIC BELOW
    # ==========================================

    '''
    Steps you may follow:

    1. Detect arena size
    2. Divide arena into grid cells
    3. Convert image to HSV 
    4. Detect START cell
    5. Detect GOAL cell
    6. Detect special colored cells
    7. Map cells to arena coordinates
    8. Store outputs in result dictionary

    Color Meaning
    Red : Danger Zone
    Green : Safe Zone
    Blue : Refuel Station
    Orange : Slow Terrain
    Yellow : Start Position
    Cyan : Goal Position
    '''

    # ------------------------------------------
    # STEP 1: Convert to HSV
    # HSV separates color (Hue) from brightness,
    # making color detection reliable under
    # different lighting conditions.
    # H: 0-179  S: 0-255  V: 0-255  (OpenCV)
    # ------------------------------------------
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # ------------------------------------------
    # STEP 2: Find arena bounding box
    # The arena is a large bright-bordered square
    # on a dark background. Threshold for bright
    # pixels and take the largest contour.
    # ------------------------------------------
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return result

    # Largest contour = arena border
    largest = max(contours, key=cv2.contourArea)
    ax, ay, aw, ah = cv2.boundingRect(largest)

    # ------------------------------------------
    # STEP 3: Detect grid size (6/8/10/12)
    # Find all small square white-cell contours
    # inside the arena, measure their median width,
    # then: size = round(arena_width / cell_width)
    # ------------------------------------------
    all_contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cell_widths = []
    for c in all_contours:
        area = cv2.contourArea(c)
        cx_c, cy_c, cw, ch = cv2.boundingRect(c)
        # Keep only square-ish contours strictly inside the arena
        if area < 500 or area > aw * ah * 0.05:
            continue
        if not (0.8 < cw / max(ch, 1) < 1.2):
            continue
        if cx_c > ax and cy_c > ay and (cx_c + cw) < (ax + aw) and (cy_c + ch) < (ay + ah):
            cell_widths.append(cw)

    if not cell_widths:
        arena_size = 8  # safe default
    else:
        median_w  = int(np.median(cell_widths))
        estimated = round(aw / median_w)
        arena_size = min([6, 8, 10, 12], key=lambda s: abs(s - estimated))

    result["arena_size"] = arena_size

    cell_w = aw / arena_size   # width of one cell in pixels
    cell_h = ah / arena_size   # height of one cell in pixels

    # ------------------------------------------
    # STEP 4 & 5: Define HSV color ranges
    #
    # Navigation cells fill the entire cell,
    # so we require >= 40% patch coverage.
    #
    # START (yellow "S") and GOAL (cyan "G") are
    # small text labels, so only >= 5% is needed.
    #
    # Color  | Hue range (OpenCV 0-179)
    # --------|------------------------
    # Red     | 0-10  AND  170-179  (wraps around)
    # Green   | 50-75
    # Blue    | 110-130
    # Orange  | 12-28
    # Yellow  | 25-38  (high S and V)
    # Cyan    | 82-105
    # ------------------------------------------
    COLOR_RANGES = {
        "DANGER": [
            (np.array([0,   150,  80]), np.array([10,  255, 255])),  # red low
            (np.array([170, 150,  80]), np.array([179, 255, 255])),  # red high
        ],
        "SAFE":   [(np.array([50,  150,  80]), np.array([75,  255, 255]))],  # green
        "REFUEL": [(np.array([110, 150,  80]), np.array([130, 255, 255]))],  # blue
        "SLOW":   [(np.array([12,  150,  80]), np.array([28,  255, 255]))],  # orange
        "START":  [(np.array([25,  150, 180]), np.array([38,  255, 255]))],  # yellow
        "GOAL":   [(np.array([82,   60,  80]), np.array([105, 255, 255]))],  # cyan
    }

    def get_coverage(patch, label):
        """
        Return fraction [0-1] of patch pixels that match the given color label.
        Uses OR of all ranges for that label (needed for red which wraps).
        """
        mask = np.zeros(patch.shape[:2], dtype=np.uint8)
        for lo, hi in COLOR_RANGES[label]:
            mask |= cv2.inRange(patch, lo, hi)
        total = patch.shape[0] * patch.shape[1]
        return cv2.countNonZero(mask) / max(total, 1)

    # ------------------------------------------
    # STEP 6 & 7: Scan every cell, classify it,
    # and map pixel (row, col) → grid coordinate
    #
    # Coordinate system (per task spec):
    #   Columns  → A, B, C, ...  (left to right)
    #   Rows     → 1, 2, 3, ...  (bottom to top)
    #   A1 = bottom-left cell
    #
    # So for an 8x8 grid:
    #   top-left     → A8
    #   bottom-right → H1
    # ------------------------------------------
    SAMPLE_RADIUS = 25  # half-size of the patch we sample (pixels)

    for row in range(arena_size):       # row 0 = top of image
        for col in range(arena_size):   # col 0 = left of image

            # Pixel coordinate of this cell's center
            px = int(ax + (col + 0.5) * cell_w)
            py = int(ay + (row + 0.5) * cell_h)

            # Extract patch around center
            h_img, w_img = hsv.shape[:2]
            x1 = max(0, px - SAMPLE_RADIUS);  x2 = min(w_img, px + SAMPLE_RADIUS)
            y1 = max(0, py - SAMPLE_RADIUS);  y2 = min(h_img, py + SAMPLE_RADIUS)
            patch = hsv[y1:y2, x1:x2]

            if patch.size == 0:
                continue

            # Convert pixel (row, col) → alphanumeric coordinate
            # col index 0 → 'A', 1 → 'B', etc.
            # row index 0 (top) → highest row number (arena_size)
            col_letter = chr(ord('A') + col)
            row_number  = arena_size - row
            coord = f"{col_letter}{row_number}"

            # ── Navigation cells (full cell colored) ──────────────
            # They fill the whole cell, so check for high coverage (>= 40%)
            classified = False
            for label in ("DANGER", "SAFE", "REFUEL", "SLOW"):
                if get_coverage(patch, label) >= 0.40:
                    result["special_cells"][coord] = label
                    classified = True
                    break

            if classified:
                continue

            # ── Marker labels (small text on a cell) ──────────────
            # Yellow "S" = START,  Cyan "G" = GOAL
            # Text is small so a lower coverage threshold (>= 5%) is used
            if get_coverage(patch, "START") >= 0.05:
                result["start"] = coord
            elif get_coverage(patch, "GOAL") >= 0.05:
                result["goal"] = coord

    # ==========================================
    # SORT SPECIAL CELLS
    # ==========================================

    sorted_cells = dict(

        sorted(

            result["special_cells"].items(),

            key=lambda item: (

                item[0][0],
                int(item[0][1:])

            )
        )
    )

    result["special_cells"] = sorted_cells

    # ==========================================
    # RETURN FINAL OUTPUT
    # ==========================================

    return result