import cv2
import numpy as np


def analyze_video(video_path):

    # ==========================================
    # OUTPUT DICTIONARY
    # ==========================================

    result = {

        "top_wall_hits": 0,
        "bottom_wall_hits": 0,
        "left_wall_hits": 0,
        "right_wall_hits": 0

    }

    # ==========================================
    # OPEN VIDEO
    # ==========================================

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("Error opening video")
        return result

    # ==========================================
    # GREEN COLOR RANGE (HSV)
    # ==========================================

    # Students may modify/tune these values

    lower_green = np.array([40, 80, 80])
    upper_green = np.array([85, 255, 255])

    # ==========================================
    # FRAME DIMENSIONS
    # ==========================================

    WIDTH  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ==========================================
    # COLLISION FLAGS
    # ==========================================

    left_collision   = False
    right_collision  = False
    top_collision    = False
    bottom_collision = False

    # ==========================================
    # WALL THRESHOLD
    # ==========================================

    wall_threshold = 50

    # ==========================================
    # PROCESS VIDEO
    # ==========================================

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # ==========================================
        # CONVERT FRAME TO HSV
        # ==========================================

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        # ==========================================
        # CREATE GREEN MASK
        # ==========================================

        mask = cv2.inRange(
            hsv,
            lower_green,
            upper_green
        )

        # ==========================================
        # FIND CONTOURS
        # ==========================================

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # ==========================================
        # WRITE YOUR LOGIC BELOW
        # ==========================================

        # ------------------------------------------
        # STEP 1: Find the largest contour
        # Among all green blobs detected, the largest
        # one is our target (the green payload).
        # ------------------------------------------

        if not contours:
            continue   # no green detected this frame — skip

        largest_contour = max(contours, key=cv2.contourArea)

        # ------------------------------------------
        # STEP 2: Ignore very small contours
        # Small blobs are noise or reflections.
        # Only process if area > 300 px².
        # ------------------------------------------

        if cv2.contourArea(largest_contour) < 300:
            continue

        # ------------------------------------------
        # STEP 3: Compute contour centroid
        # Image moments give us the "centre of mass"
        # of the contour.
        #   m00 = area
        #   m10 = sum of x positions
        #   m01 = sum of y positions
        # centroid = (m10/m00 , m01/m00)
        # ------------------------------------------

        M = cv2.moments(largest_contour)

        if M["m00"] == 0:
            continue   # degenerate contour

        cx = int(M["m10"] / M["m00"])   # centroid x (column)
        cy = int(M["m01"] / M["m00"])   # centroid y (row)

        # ------------------------------------------
        # STEP 4 & 5: Detect wall collisions
        #
        # State-machine (rising-edge) approach:
        #   - Each collision FLAG starts as False.
        #   - When the ball enters a wall zone
        #     (flag goes False → True) we count +1.
        #   - While it stays in the zone the flag
        #     remains True so we don't double-count.
        #   - When it leaves the zone, flag → False,
        #     ready for the next collision.
        #
        # Wall zone = within wall_threshold pixels
        # of that edge.
        # ------------------------------------------

        # ── LEFT WALL ─────────────────────────────
        if cx <= wall_threshold:
            if not left_collision:              # just entered → count it
                result["left_wall_hits"] += 1
                left_collision = True           # stay True while inside zone
        else:
            left_collision = False              # exited zone → reset flag

        # ── RIGHT WALL ────────────────────────────
        if cx >= WIDTH - wall_threshold:
            if not right_collision:
                result["right_wall_hits"] += 1
                right_collision = True
        else:
            right_collision = False

        # ── TOP WALL ──────────────────────────────
        if cy <= wall_threshold:
            if not top_collision:
                result["top_wall_hits"] += 1
                top_collision = True
        else:
            top_collision = False

        # ── BOTTOM WALL ───────────────────────────
        if cy >= HEIGHT - wall_threshold:
            if not bottom_collision:
                result["bottom_wall_hits"] += 1
                bottom_collision = True
        else:
            bottom_collision = False

    # ==========================================
    # RELEASE VIDEO
    # ==========================================

    cap.release()

    return result