import cv2
import numpy as np
import glob
import os

def localize_bot():
    """
    Task 2A: Camera Calibration and ArUco Pose Estimation
    """
    result = {
        "camera_matrix_trace": 0.0,
        "markers": {}
    }

    # Get the directory where script2a.py lives — all paths relative to this
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # STEP 1: Camera Calibration
    # ==========================================
    CHECKERBOARD = (9, 6)
    square_size = 2.5  # cm

    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= square_size

    obj_points = []
    img_points = []

    calib_dir = os.path.join(BASE_DIR, 'calibration_images')
    images = sorted(glob.glob(os.path.join(calib_dir, '*.png')) +
                    glob.glob(os.path.join(calib_dir, '*.jpg')))

    gray_shape = None
    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_shape = gray.shape

        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners_refined)

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, gray_shape[::-1], None, None
    )

    trace_value = float(mtx[0, 0] + mtx[1, 1] + mtx[2, 2])
    result["camera_matrix_trace"] = round(trace_value, 2)

    # ==========================================
    # STEP 2: Image Undistortion
    # ==========================================
    test_img_path = os.path.join(BASE_DIR, 'test_images', 'test_arena.jpg')
    test_img = cv2.imread(test_img_path)

    h, w = test_img.shape[:2]
    new_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    undistorted = cv2.undistort(test_img, mtx, dist, None, new_mtx)

    # ==========================================
    # STEP 3: ArUco Detection & Pose Estimation
    # ==========================================
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    corners, ids, rejected = detector.detectMarkers(undistorted)

    if ids is not None:
        marker_size = 5.0  # cm
        half = marker_size / 2.0

        marker_obj_pts = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0]
        ], dtype=np.float32)

        for i, marker_id in enumerate(ids.flatten()):
            img_pts = corners[i][0].astype(np.float32)

            success, rvec, tvec = cv2.solvePnP(
                marker_obj_pts,
                img_pts,
                new_mtx,
                dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if success:
                x_offset = round(float(tvec[0][0]), 1)
                distance_z = round(float(tvec[2][0]), 1)

                result["markers"][f"id_{marker_id}"] = {
                    "distance_z": distance_z,
                    "x_offset": x_offset
                }

    # ==========================================
    # SORT MARKERS BY ARUCO ID (descending)
    # ==========================================
    result["markers"] = dict(
        sorted(
            result["markers"].items(),
            key=lambda item: int(item[0].split("_")[1]),
            reverse=True
        )
    )

    return result

if __name__ == "__main__":
    output = localize_bot()
    print("Task 2A Output:")
    print(output)