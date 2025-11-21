#!/usr/bin/env python3
# OpenCV calibration with RealSense: capture + calibrate (8x6, 25mm)

import os, sys, glob, json, time
from pathlib import Path
import numpy as np
import cv2

# ===== USER SETTINGS =====
CHECKERBOARD = (8, 6)      # inner corners (columns, rows)
SQUARE_SIZE  = 0.025       # meters (25 mm per square)
SAVE_DIR     = Path("calib_images")  # where images will be saved/loaded
SAVE_DIR.mkdir(exist_ok=True, parents=True)
PATTERN_GLOB = str(SAVE_DIR / "calib_*.png")

# RealSense stream params
COLOR_W, COLOR_H, FPS = 640, 480, 30

# ===== HELPERS =====
def capture_images():
    """Capture images from RealSense color stream and save to SAVE_DIR.
       Press Enter to save current frame; Esc to exit."""
    try:
        import pyrealsense2 as rs
    except Exception as e:
        print("Missing pyrealsense2. Install: pip install pyrealsense2")
        sys.exit(1)

    print("Starting RealSense. Press Enter to save a frame, Esc to quit.")
    pipe = rs.pipeline(); cfg = rs.config()
    cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, FPS)
    pipe.start(cfg)
    time.sleep(0.5)

    count = len(glob.glob(PATTERN_GLOB))
    try:
        while True:
            frames = pipe.wait_for_frames()
            color  = frames.get_color_frame()
            if not color:
                continue
            img = np.asanyarray(color.get_data())
            disp = img.copy()
            cv2.putText(disp, "Enter=save  Esc=quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
            cv2.imshow("Capture (checkerboard in view)", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # Enter
                fname = SAVE_DIR / f"calib_{count:02d}.png"
                cv2.imwrite(str(fname), img)
                print(f"Saved {fname}")
                count += 1
            elif key == 27:  # Esc
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    print(f"Done. Total saved: {count}")

def calibrate_from_folder():
    """Run calibration on images in SAVE_DIR; write camera_intrinsics.json and preview."""
    files = sorted(glob.glob(PATTERN_GLOB))
    if not files:
        print(f"No images found in {SAVE_DIR}. Run with --capture first.")
        sys.exit(1)

    print(f"Found {len(files)} images. Detecting corners for {CHECKERBOARD} inner corners...")
    # Prepare world points for a single view
    objp = np.zeros((1, CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints, imgpoints = [], []
    img_size = None
    kept = 0
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    for fn in files:
        img = cv2.imread(fn)
        if img is None:
            print(f"[skip] Cannot read {fn}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(
            gray, CHECKERBOARD,
            flags=(cv2.CALIB_CB_ADAPTIVE_THRESH |
                   cv2.CALIB_CB_FAST_CHECK |
                   cv2.CALIB_CB_NORMALIZE_IMAGE)
        )
        if not ret:
            print(f"[skip] No corners in {fn}")
            continue

        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), crit)
        objpoints.append(objp)
        imgpoints.append(corners2)
        kept += 1
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])  # (w,h)

    print(f"Kept {kept} images with valid detections.")
    if kept < 8:
        print("Not enough good views (need ~10–25 at varied angles/distances).")
        sys.exit(1)

    # Calibrate
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )

    # Print tidy results
    np.set_printoptions(precision=6, suppress=True)
    print("\n=== Calibration Result ===")
    print(f"RMS reprojection error: {ret:.4f}")
    print("Image size (w,h):", img_size)
    print("Camera matrix K:\n", K)
    print("Distortion coeffs [k1,k2,p1,p2,k3,...]:\n", dist.ravel())

    # Save JSON
    out = {
        "image_size": [int(img_size[0]), int(img_size[1])],
        "checkerboard_inner_corners": [CHECKERBOARD[0], CHECKERBOARD[1]],
        "square_size_m": SQUARE_SIZE,
        "RMS": float(ret),
        "K": K.tolist(),
        "dist": dist.tolist()
    }
    with open("camera_intrinsics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved -> camera_intrinsics.json")

    # Undistortion preview (on first valid image)
    sample = cv2.imread(files[0])
    h, w = sample.shape[:2]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w,h), alpha=0.0)
    und = cv2.undistort(sample, K, dist, None, newK)
    preview = Path("undistort_preview.png")
    cv2.imwrite(str(preview), und)
    print(f"Saved undistorted preview -> {preview}")

def main():
    mode = "--both" if len(sys.argv)==1 else sys.argv[1]
    if mode == "--capture":
        capture_images()
    elif mode == "--calibrate":
        calibrate_from_folder()
    elif mode == "--both":
        capture_images()
        calibrate_from_folder()
    else:
        print("Usage:")
        print("  python3 camera_intrinsics_full.py --capture")
        print("  python3 camera_intrinsics_full.py --calibrate")
        print("  python3 camera_intrinsics_full.py --both   (default)")
        sys.exit(1)

if __name__ == "__main__":
    main()
