import cv2
import numpy as np
import os

def map_arena():
    """
    Task 2B: Perspective Transformation and Coordinate Mapping
    """
    result = {
        "corner_points_detected": [],
        "robot_pixel_coord": [],
        "robot_real_world_coord": []
    }

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # STEP 1: Corner Detection (Color Tracking)
    # ==========================================
    img = cv2.imread(os.path.join(BASE_DIR, 'test_images', 'angled_arena.png'))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    def get_centroid(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] == 0:
            return None
        return [int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])]

    # Red (Top-Left) — needs two ranges combined
    mask_r1 = cv2.inRange(hsv, np.array([0, 100, 100]),   np.array([10, 255, 255]))
    mask_r2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
    red    = get_centroid(cv2.bitwise_or(mask_r1, mask_r2))

    # Green (Top-Right)
    green  = get_centroid(cv2.inRange(hsv, np.array([40, 100, 100]),  np.array([80, 255, 255])))

    # Blue (Bottom-Right)
    blue   = get_centroid(cv2.inRange(hsv, np.array([100, 100, 100]), np.array([130, 255, 255])))

    # Yellow (Bottom-Left)
    yellow = get_centroid(cv2.inRange(hsv, np.array([20, 100, 100]),  np.array([35, 255, 255])))

    # Order: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
    result["corner_points_detected"] = [red, green, blue, yellow]

    # ==========================================
    # STEP 2: Perspective Transformation
    # ==========================================
    src_pts = np.array([red, green, blue, yellow], dtype=np.float32)
    dst_pts = np.array([[0, 0], [499, 0], [499, 499], [0, 499]], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img, matrix, (500, 500))

    # ==========================================
    # STEP 3: Robot Detection on Warped Arena
    # ==========================================
    aruco_dict   = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector     = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    corners, ids, _ = detector.detectMarkers(warped)

    if ids is not None:
        for i, marker_id in enumerate(ids.flatten()):
            if marker_id == 1:
                c  = corners[i][0]
                cx = int(np.mean(c[:, 0]))
                cy = int(np.mean(c[:, 1]))
                result["robot_pixel_coord"] = [cx, cy]

                # ==========================================
                # STEP 4: Real-World Coordinate Conversion
                # ==========================================
                # 500 pixels = 200 cm  →  1 pixel = 0.4 cm
                x_cm = round(cx * 200.0 / 500, 1)
                y_cm = round(cy * 200.0 / 500, 1)
                result["robot_real_world_coord"] = [x_cm, y_cm]

    return result

if __name__ == "__main__":
    output = map_arena()
    print("Task 2B Output:")
    print(output)