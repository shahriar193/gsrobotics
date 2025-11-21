#!/usr/bin/env python3
# calibrate_chessboard_rs_or_webcam.py
# Calibrate camera intrinsics from a (9,7) squares checkerboard
# (=> inner corners are (8,6)); square size default = 25.0 mm.
#
# Keys:
#   c : capture frame (when pattern is detected)
#   s : solve calibration (prints K, dist, RMS) and saves JSON
#   q : quit

import json, time, sys
from pathlib import Path
import numpy as np
import cv2

# ---------- USER SETTINGS ----------
# Total squares printed on the board (NOT inner corners)
BOARD_SQ_X, BOARD_SQ_Y = 9, 7          # total squares across (cols), down (rows)
SQUARE_SIZE_MM = 25.0                  # edge length of one square in millimeters
USE_REALSENSE = True                   # try RealSense first (color 640x480)

# Derived inner-corner grid for OpenCV:
INNER_COLS = BOARD_SQ_X - 1            # 8
INNER_ROWS = BOARD_SQ_Y - 1            # 6
SQUARE_SIZE_M = SQUARE_SIZE_MM / 1000.0

# Calibration flags (good for moderate/wide lenses)
CALIB_FLAGS = cv2.CALIB_RATIONAL_MODEL

OUT_JSON = Path("color_intrinsics.json")

# ---------- helpers ----------
def init_capture():
    if USE_REALSENSE:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available, using webcam.", e)
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Cannot open default camera.")
            return cap, None
        pipe = rs.pipeline()
        cfg  = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        prof = pipe.start(cfg)
        return None, (rs, pipe, prof)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Cannot open default camera.")
        return cap, None

def read_frame(cap, rs_bundle):
    if rs_bundle is None:
        ok, frame = cap.read()
        if not ok: raise RuntimeError("Failed to read frame.")
        return frame
    else:
        rs, pipe, _ = rs_bundle
        f = pipe.wait_for_frames()
        c = f.get_color_frame()
        if not c: raise RuntimeError("No RS color frame.")
        return np.asanyarray(c.get_data())

def build_obj_corners(cols, rows, square_m):
    # object points for a single chessboard view: (cols*rows, 3)
    objp = np.zeros((rows*cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
    objp[:, :2] = grid * square_m
    return objp

def fmt_mat(M, n=6):
    return "\n".join("[" + ", ".join(f"{M[i,j]:.{n}f}" for j in range(M.shape[1])) + "]" for i in range(M.shape[0]))

# ---------- main ----------
def main():
    print(f"[INFO] Looking for inner-corner grid = ({INNER_COLS}, {INNER_ROWS}), square = {SQUARE_SIZE_MM} mm")
    cap, rs_bundle = init_capture()
    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)

    # Storage
    objpoints = []   # list of (N,3) arrays
    imgpoints = []   # list of (N,1,2) arrays
    imsize = None

    # Precompute one board's 3D points
    objp = build_obj_corners(INNER_COLS, INNER_ROWS, SQUARE_SIZE_M)

    print("\nControls:  [c]=capture  [s]=solve  [q]=quit")
    print("Make sure the board is sharp, well-lit, and covers varied positions/angles.\n")

    last_info = ""
    captures = 0

    while True:
        img = read_frame(cap, rs_bundle)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if imsize is None:
            imsize = (gray.shape[1], gray.shape[0])

        # Detect inner corners
        pattern_found, corners = cv2.findChessboardCorners(
            gray, (INNER_COLS, INNER_ROWS),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        disp = img.copy()
        if pattern_found:
            # Sub-pixel refinement
            corners = cv2.cornerSubPix(
                gray, corners, (11,11), (-1,-1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
            )
            cv2.drawChessboardCorners(disp, (INNER_COLS, INNER_ROWS), corners, pattern_found)
            cv2.putText(disp, "Pattern: FOUND", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            cv2.putText(disp, "Pattern: not found", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.putText(disp, f"Captures: {captures}", (12,56), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        if last_info:
            cv2.putText(disp, last_info, (12,86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2)

        cv2.imshow("calib", disp)
        k = cv2.waitKey(1) & 0xFF

        if k in (ord('q'), 27):
            break

        if k == ord('c') and pattern_found:
            objpoints.append(objp.copy())
            imgpoints.append(corners.copy())
            captures += 1
            last_info = f"Captured view #{captures}."

        if k == ord('s'):
            if len(objpoints) < 10:
                last_info = "Need at least 10 good captures before solving."
                continue
            # Calibrate
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                objectPoints=objpoints,
                imagePoints=imgpoints,
                imageSize=imsize,
                cameraMatrix=None,
                distCoeffs=None,
                flags=CALIB_FLAGS
            )
            print("\n=========== CALIBRATION RESULT ===========")
            print(f"RMS reprojection error: {rms:.4f} px")
            print("K (camera matrix):")
            print(fmt_mat(K, 6))
            print("dist (k1 k2 p1 p2 k3 k4 k5 k6 ...):")
            print(np.array2string(dist.ravel(), precision=6, separator=", "))
            print("==========================================\n")

            # Save JSON
            OUT_JSON.write_text(json.dumps({
                "image_width": imsize[0],
                "image_height": imsize[1],
                "board": {"total_squares": [BOARD_SQ_X, BOARD_SQ_Y],
                          "inner_corners": [INNER_COLS, INNER_ROWS],
                          "square_size_mm": SQUARE_SIZE_MM},
                "rms_px": float(rms),
                "K": K.tolist(),
                "dist": dist.ravel().tolist(),
                "flags": int(CALIB_FLAGS),
                "captures": len(objpoints)
            }, indent=2))
            print(f"[SAVED] {OUT_JSON.resolve()}")

            # Make and save an undistorted preview with same K
            map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K, imsize, cv2.CV_32FC1)
            undist = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
            cv2.imwrite("undist_preview.png", undist)
            print("[SAVED] undist_preview.png")

            last_info = f"SOLVED: RMS={rms:.3f}px  (saved JSON + undistorted preview)"

    if rs_bundle is None:
        cap.release()
    else:
        rs_bundle[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
