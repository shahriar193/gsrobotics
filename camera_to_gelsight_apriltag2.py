#!/usr/bin/env python3
# interactive_tag_ee_calib.py
# Calibrate camera->modified end-effector (left_carriage) using:
#  - 5 known 3D points in EE frame (center + 4 corners)
#  - 1 ArUco 36h11 (id=2) of known size mounted on the tool
#
# Result:
#   - T_c_e      : camera -> EE (from PnP with 5 user clicks)
#   - T_c_tag    : camera -> ArUco tag (from detectMarkers + estimatePoseSingleMarkers)
#   - T_tag_to_e : tag -> EE  (fixed offset), s.t. future EE pose = T_c_tag @ T_tag_to_e
#
# Keys:
#   q : quit
#   s : run solve for current frame (after 5 clicks)
#   r : reset clicked points
#   space : capture+process current frame immediately (if 5 clicks exist)
#
# Notes:
#   - Replace K and dist with your calibrated intrinsics.
#   - Replace EE_POINTS_M with your own 3D coordinates in meters, in the EE (left_carriage) frame.
#   - The 2D click order MUST match the EE_POINTS_M order (center, TL, TR, BR, BL or whichever you choose).
#   - Prints 4x4 matrices with 5 decimals, saves all results to JSON.

import os, json, time, math, sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2

# ========================== USER EDIT: CAMERA INTRINSICS ==========================
# Put your RealSense intrinsics here (in pixels). Example placeholders:
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],q
              [0.0,                 0.0,                1.0]], dtype=np.float64)

# Distortion coefficients (k1, k2, p1, p2, [k3, k4, k5, k6,...])
dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# ========================== USER EDIT: EE 5-POINT SET (meters) ====================
# ORDER must match the click order on the image!
# Example layout (center, TL, TR, BR, BL) relative to EE origin:
# Replace with your measured coordinates in the left_carriage frame.
EE_POINTS_M = np.array([
    [ 0.0000,  0.0000,  0.0000],   # Center  (the EE origin / effective tool point)
    [ 0.0000 - 0.02525/2,  0.0000,  0.0000 + 0.02075/2],   # Top-Left corner
    [ 0.0000 + 0.02525/2,  0.0000,  0.0000 + 0.02075/2],   # Top-Right
    [ 0.0000 + 0.02525/2,  0.0000,  0.0000 - 0.02075/2],   # Bottom-Right
    [ 0.0000 - 0.02525/2,  0.0000,  0.0000 - 0.02075/2],   # Bottom-Left
], dtype=np.float64)

# ========================== USER EDIT: ARUCO SETTINGS =============================
TAG_DICT      = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)  # 36h11 ~= DICT_6X6_250 alternative
# If you have opencv-contrib with 36h11 specifically:
# TAG_DICT    = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # <-- replace with proper 36h11 if available
# (OpenCV uses predefined dicts; if your build includes DICT_36h11, use it.)
TAG_ID        = 2
TAG_SIZE_M    = 0.020  # 20 mm

# ========================== CAPTURE SOURCE ==========================
# If you prefer RealSense via pyrealsense2, set USE_REALSENSE=True
USE_REALSENSE = True

# ========================== OUTPUT ==========================
OUT_DIR = Path("./calib_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ========================== HELPERS ==========================
def rodrigues_to_Rt(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.reshape(3)
    return T

def invert_T(T):
    R = T[:3, :3]
    p = T[:3,  3]
    Tinv = np.eye(4, dtype=np.float64)
    Tinv[:3, :3] = R.T
    Tinv[:3,  3] = -R.T @ p
    return Tinv

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def draw_clicks(img, pts):
    for i, (u,v) in enumerate(pts):
        cv2.circle(img, (int(u), int(v)), 5, (0,255,0), -1)
        cv2.putText(img, f"{i}", (int(u)+6, int(v)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

def detect_aruco_once(gray):
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(TAG_DICT, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    # find our tag id
    ids = ids.flatten()
    if TAG_ID not in ids:
        return None
    # select first occurrence of our tag id
    idx = int(np.where(ids == TAG_ID)[0][0])
    c = corners[idx]  # (1,4,2) -> (4,2)
    # Estimate pose
    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers([c], TAG_SIZE_M, K, dist)
    rvec = rvec[0,0,:].reshape(3,1)
    tvec = tvec[0,0,:].reshape(3,1)
    return c, rvec, tvec

# ========================== CLICK STATE ==========================
CLICKED = []

def on_mouse(event, x, y, flags, userdata):
    global CLICKED
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(CLICKED) < 5:
            CLICKED.append((float(x), float(y)))
            print(f"[CLICK] {len(CLICKED)}/{len(EE_POINTS_M)} at (u={x}, v={y})")
        else:
            print("[INFO] Already have 5 clicks. Press 'r' to reset if needed.")

# ========================== CAPTURE INIT ==========================
def init_capture():
    if USE_REALSENSE:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available. Falling back to OpenCV VideoCapture(0).", e)
            return cv2.VideoCapture(0), None

        pipe = rs.pipeline()
        cfg = rs.config()
        # You can tweak resolution and FPS if you want:
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipe.start(cfg)
        return None, (rs, pipe)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Cannot open default camera.")
        return cap, None

def read_frame(cap, rs_pair):
    if rs_pair is None:
        # OpenCV capture
        ok, frame = cap.read()
        if not ok: 
            raise RuntimeError("Failed to grab frame from VideoCapture.")
        return frame
    else:
        rs, pipe = rs_pair
        frames = pipe.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("No color frame from RealSense.")
        # np array
        img = np.asanyarray(color.get_data())
        return img

# ========================== SOLVE & SAVE ==========================
@dataclass
class CalibResult:
    timestamp: str
    tag_id: int
    tag_size_m: float
    K: list
    dist: list
    ee_points_m: list
    image_points_px: list
    rvec_c_e: list
    tvec_c_e: list
    T_c_e: list
    rvec_c_tag: list
    tvec_c_tag: list
    T_c_tag: list
    T_tag_to_e: list
    notes: str

def run_solve(img, img_pts):
    """
    img_pts: 5x2 (u,v) list matching EE_POINTS_M order.
    Returns (T_c_e, T_c_tag, T_tag_to_e) and details for saving.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- 1) SolvePnP for camera->EE with 5 points ---
    obj = EE_POINTS_M.reshape(-1,1,3)     # Nx1x3
    imgp = np.array(img_pts, dtype=np.float64).reshape(-1,1,2)  # Nx1x2

    # Use a robust flag; IPPE works well for planar, but we have arbitrary points—ITERATIVE is fine
    ok, rvec_e, tvec_e = cv2.solvePnP(obj, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed for EE points.")
    T_c_e = rodrigues_to_Rt(rvec_e, tvec_e)

    # --- 2) Detect ArUco and get camera->tag ---
    det = detect_aruco_once(gray)
    if det is None:
        raise RuntimeError("Aruco tag (id={}) not found.".format(TAG_ID))
    c, rvec_tag, tvec_tag = det
    T_c_tag = rodrigues_to_Rt(rvec_tag, tvec_tag)

    # --- 3) Compute fixed offset tag->EE ---
    T_tag_to_e = invert_T(T_c_tag) @ T_c_e

    return (rvec_e, tvec_e, T_c_e), (rvec_tag, tvec_tag, T_c_tag), T_tag_to_e

def save_result(path, img, res: CalibResult):
    # Save JSON
    with open(path, "w") as f:
        json.dump(asdict(res), f, indent=2)
    # Save the image next to it
    cv2.imwrite(str(Path(path).with_suffix(".png")), img)

# ========================== MAIN ==========================
def main():
    global CLICKED

    cap, rs_pair = init_capture()

    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calib", on_mouse)

    print("\n=== Instructions ===")
    print("1) Ensure the ArUco (id=2, size=20 mm) on the tool is visible to the camera.")
    print("2) Click the 5 image points in this ORDER (matching EE_POINTS_M):")
    print("   0: Center  | 1: Top-Left | 2: Top-Right | 3: Bottom-Right | 4: Bottom-Left")
    print("3) Press 's' or SPACE to solve when 5 clicks are collected.")
    print("   'r' resets clicks; 'q' quits.\n")

    last_info = ""
    while True:
        img = read_frame(cap, rs_pair)
        disp = img.copy()

        # Draw clicks
        draw_clicks(disp, CLICKED)

        # Try to overlay tag detection for feedback
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            det = detect_aruco_once(gray)
            if det is not None:
                c, rvec_tag, tvec_tag = det
                cv2.polylines(disp, [c.astype(int)], True, (0,255,255), 2, cv2.LINE_AA)
                cv2.drawFrameAxes(disp, K, dist, rvec_tag, tvec_tag, TAG_SIZE_M*0.5)
                cv2.putText(disp, f"Tag {TAG_ID} OK", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
            else:
                cv2.putText(disp, "Tag not found", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
        except Exception:
            pass

        # Status text
        cv2.putText(disp, f"Clicks: {len(CLICKED)}/5  [q:quit  r:reset  s/SPACE:solve]", (12,56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        if last_info:
            cv2.putText(disp, last_info, (12,86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2, cv2.LINE_AA)

        cv2.imshow("calib", disp)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        if key == ord('r'):
            CLICKED = []
            last_info = "Reset clicks."
        if key in (ord('s'), 32):  # 's' or SPACE
            if len(CLICKED) != len(EE_POINTS_M):
                last_info = f"Need {len(EE_POINTS_M)} clicks; have {len(CLICKED)}."
                continue
            try:
                (rvec_e, tvec_e, T_c_e), (rvec_tag, tvec_tag, T_c_tag), T_tag_to_e = run_solve(img, CLICKED)

                print("\n=================== RESULTS ===================")
                print("T_c_e  (camera -> EE) 4x4:")
                print(fmt_T(T_c_e, 5))
                print("-----------------------------------------------")
                print("T_c_tag(camera -> tag) 4x4:")
                print(fmt_T(T_c_tag, 5))
                print("-----------------------------------------------")
                print("T_tag_to_e (tag -> EE) 4x4:")
                print(fmt_T(T_tag_to_e, 5))
                print("================================================\n")

                # Save
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_json = OUT_DIR / f"calib_tag_ee_{stamp}.json"
                res = CalibResult(
                    timestamp=stamp,
                    tag_id=TAG_ID,
                    tag_size_m=TAG_SIZE_M,
                    K=K.tolist(),
                    dist=dist.tolist(),
                    ee_points_m=EE_POINTS_M.tolist(),
                    image_points_px=CLICKED,
                    rvec_c_e=rvec_e.reshape(-1).tolist(),
                    tvec_c_e=tvec_e.reshape(-1).tolist(),
                    T_c_e=T_c_e.tolist(),
                    rvec_c_tag=rvec_tag.reshape(-1).tolist(),
                    tvec_c_tag=tvec_tag.reshape(-1).tolist(),
                    T_c_tag=T_c_tag.tolist(),
                    T_tag_to_e=T_tag_to_e.tolist(),
                    notes="Use future EE pose as T_c_e = T_c_tag @ T_tag_to_e"
                )
                save_result(str(out_json), img, res)
                last_info = f"Saved {out_json.name} (and image)."
            except Exception as e:
                last_info = f"ERROR: {e}"
                print(last_info)

    # Cleanup
    if rs_pair is None:
        cap.release()
    else:
        rs_pair[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
