#!/usr/bin/env python3
# interactive_tag_ee_calib_path2.py
# Camera -> modified EE (left_carriage) calibration using:
#   (A) 5 clicked image points that correspond to known 3D points in the EE frame  -> T_c_e
#   (B) AprilTag 36h11 id=0 (size=0.025 m) attached to the tool                    -> T_c_tag
# We AVOID cv2.aruco.estimatePoseSingleMarkers (not present in your build).
# Instead, we compute pose from the detected 2D corners via solvePnP on a known square.
#
# Final fixed offset:
#     T_tag_ee = inv(T_c_tag) @ T_c_e
# Save JSON with all results. Later you can compute live:
#     T_c_e_live = T_c_tag_live @ T_tag_ee
#
# Keys:
#   q : quit
#   r : reset 5 clicks
#   s / SPACE : solve when 5 clicks collected
#
# Notes:
#   - Edit K, dist, EE_POINTS_M as needed.
#   - Updated to AprilTag 36h11 ID=0, size=0.025 m (25 mm).

import os, json, time, math, sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

# ====================== USER: CAMERA INTRINSICS ======================
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# ====================== USER: EE 5-POINT SET (meters) ======================
# Order must match clicks: Center, TL, TR, BR, BL
EE_POINTS_M = np.array([
    [ 0.0000,            0.0000,            0.0000],    # Center
    [ -0.02525/2,        0.0000,           +0.02075/2], # TL
    [ +0.02525/2,        0.0000,           +0.02075/2], # TR
    [ +0.02525/2,        0.0000,           -0.02075/2], # BR
    [ -0.02525/2,        0.0000,           -0.02075/2], # BL
], dtype=np.float64)

# ====================== APRILTAG SETTINGS (UPDATED) ======================
TAG_ID       = 0
TAG_SIZE_M   = 0.025  # 25 mm edge length
USE_REALSENSE = True

# ====================== OUTPUT ======================
OUT_DIR = Path("./calib_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ====================== HELPERS ======================
def rodrigues_to_Rt(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.reshape(3)
    return T

def invert_T(T):
    R = T[:3,:3]; p = T[:3,3]
    Tinv = np.eye(4, dtype=np.float64)
    Tinv[:3,:3] = R.T
    Tinv[:3, 3] = -R.T @ p
    return Tinv

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def draw_clicks(img, pts):
    for i, (u,v) in enumerate(pts):
        cv2.circle(img, (int(u), int(v)), 5, (0,255,0), -1)
        cv2.putText(img, f"{i}", (int(u)+6, int(v)-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

def reproj_error(obj_pts_3d, img_pts_2d, rvec, tvec, K, dist):
    """Returns per-point and RMS reprojection error (pixels)."""
    obj = obj_pts_3d.reshape(-1,1,3).astype(np.float64)
    img_gt = img_pts_2d.reshape(-1,1,2).astype(np.float64)
    img_proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    diffs = img_proj - img_gt
    errs = np.linalg.norm(diffs.reshape(-1,2), axis=1)
    rms = float(np.sqrt(np.mean(errs**2))) if len(errs)>0 else float('nan')
    return errs.tolist(), rms

# ====================== APRILTAG DETECTION (NO POSE API) ======================
def build_apriltag36h11_detector_no_pose():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco missing. Install OpenCV with aruco support.")
    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError("OpenCV build lacks DICT_APRILTAG_36h11.")
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()

    # Tunings that help with small/blurred tags
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate   = 0.02
    params.maxMarkerPerimeterRate   = 4.0
    params.cornerRefinementMethod   = cv2.aruco.CORNER_REFINE_SUBPIX

    return cv2.aruco.ArucoDetector(dic, params)

_DET = None

def detect_apriltag36h11_corners(gray, tag_id):
    """
    Returns (corners_2d[4,2], why)
    OpenCV corner order is TL, TR, BR, BL.
    """
    global _DET
    if _DET is None:
        _DET = build_apriltag36h11_detector_no_pose()
    corners, ids, _ = _DET.detectMarkers(gray)
    if ids is None:
        return None, "No tags detected"
    ids = ids.flatten()
    if tag_id not in ids:
        return None, f"Seen tags {ids.tolist()}, not id={tag_id}"
    idx = int(np.where(ids == tag_id)[0][0])
    c = corners[idx].reshape(4,2)
    return c, "OK"

def pose_from_tag_corners(corners_2d, K, dist, tag_size_m):
    """
    Compute camera->tag pose from 2D corners via solvePnP.
    Uses the known square (Z=0) 3D points in the tag's own frame.
    Corner order must match OpenCV ArUco convention: TL, TR, BR, BL.
    """
    s = float(tag_size_m)
    obj = np.array([[-s/2,  s/2, 0.0],   # TL
                    [ s/2,  s/2, 0.0],   # TR
                    [ s/2, -s/2, 0.0],   # BR
                    [-s/2, -s/2, 0.0]],  # BL
                   dtype=np.float64).reshape(-1,1,3)
    img = corners_2d.astype(np.float64).reshape(-1,1,2)

    # Prefer IPPE for planar squares if available; otherwise use ITERATIVE
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("solvePnP failed for tag pose.")
    T = rodrigues_to_Rt(rvec, tvec)
    return rvec, tvec, T, obj.reshape(4,3), img.reshape(4,2)

# ====================== CLICK STATE ======================
CLICKED = []

def on_mouse(event, x, y, flags, userdata):
    global CLICKED
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(CLICKED) < 5:
            CLICKED.append((float(x), float(y)))
            print(f"[CLICK] {len(CLICKED)}/5 at (u={x}, v={y})")
        else:
            print("[INFO] Already have 5 clicks. Press 'r' to reset.")

# ====================== CAPTURE ======================
def init_capture():
    if USE_REALSENSE:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available. Falling back to VideoCapture(0).", e)
            cap = cv2.VideoCapture(0)
            if not cap.isOpened(): raise RuntimeError("Cannot open default camera.")
            return cap, None
        pipe = rs.pipeline()
        cfg  = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipe.start(cfg)
        return None, (rs, pipe)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened(): raise RuntimeError("Cannot open default camera.")
        return cap, None

def read_frame(cap, rs_pair):
    if rs_pair is None:
        ok, frame = cap.read()
        if not ok: raise RuntimeError("Failed to grab frame from VideoCapture.")
        return frame
    else:
        rs, pipe = rs_pair
        frames = pipe.wait_for_frames()
        color = frames.get_color_frame()
        if not color: raise RuntimeError("No color frame from RealSense.")
        return np.asanyarray(color.get_data())

# ====================== SOLVE & SAVE ======================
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
    T_tag_ee: list
    ee_reproj_errs_px: list
    ee_rms_px: float
    tag_reproj_errs_px: list
    tag_rms_px: float
    notes: str

def run_solve(img, img_pts):
    """
    img_pts: 5x2 (u,v) list matching EE_POINTS_M order.
    Returns ((rvec_e,tvec_e,T_c_e, ee_errs, ee_rms),
             (rvec_tag,tvec_tag,T_c_tag, tag_errs, tag_rms),
             T_tag_ee)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- 1) camera->EE via 5 clicked points ---
    obj  = EE_POINTS_M.reshape(-1,1,3)
    imgp = np.array(img_pts, dtype=np.float64).reshape(-1,1,2)
    ok, rvec_e, tvec_e = cv2.solvePnP(obj, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed for EE points.")
    T_c_e = rodrigues_to_Rt(rvec_e, tvec_e)
    ee_errs, ee_rms = reproj_error(EE_POINTS_M, np.array(img_pts), rvec_e, tvec_e, K, dist)

    # --- 2) camera->tag via tag corners + solvePnP (no estimatePoseSingleMarkers) ---
    c, why = detect_apriltag36h11_corners(gray, TAG_ID)
    if c is None:
        raise RuntimeError(f"AprilTag 36h11 id={TAG_ID} not found: {why}")
    rvec_tag, tvec_tag, T_c_tag, tag_obj4, tag_img4 = pose_from_tag_corners(c, K, dist, TAG_SIZE_M)
    tag_errs, tag_rms = reproj_error(tag_obj4, tag_img4, rvec_tag, tvec_tag, K, dist)

    # --- 3) fixed tag->EE offset ---
    T_tag_ee = invert_T(T_c_tag) @ T_c_e
    return (rvec_e, tvec_e, T_c_e, ee_errs, ee_rms), (rvec_tag, tvec_tag, T_c_tag, tag_errs, tag_rms), T_tag_ee

def save_result(path, img, res: CalibResult):
    with open(path, "w") as f:
        json.dump(asdict(res), f, indent=2)
    cv2.imwrite(str(Path(path).with_suffix(".png")), img)

# ====================== MAIN ======================
def main():
    print(f"[INFO] OpenCV: {cv2.__version__}")
    # Early checks (clear errors instead of silent fails)
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not available. Install OpenCV with aruco support.")
    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError("This build lacks DICT_APRILTAG_36h11.")

    cap, rs_pair = init_capture()
    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calib", on_mouse)

    print("\n=== Instructions ===")
    print("1) Ensure AprilTag 36h11 (id=0, size=25 mm) is visible to the camera.")
    print("2) Click 5 image points in ORDER (matching EE_POINTS_M):")
    print("   0: Center  | 1: Top-Left | 2: Top-Right | 3: Bottom-Right | 4: Bottom-Left")
    print("3) Press 's' or SPACE to solve. 'r' resets, 'q' quits.\n")

    last_info = ""
    while True:
        img  = read_frame(cap, rs_pair)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        disp = img.copy()

        # Draw current clicks
        draw_clicks(disp, CLICKED)

        # Live tag overlay (detect corners + pose via PnP)
        det_corners, why = detect_apriltag36h11_corners(gray, TAG_ID)
        if det_corners is not None:
            try:
                rvec_tag, tvec_tag, T_c_tag, _, _ = pose_from_tag_corners(det_corners, K, dist, TAG_SIZE_M)
                cv2.polylines(disp, [det_corners.astype(int)], True, (0,255,255), 2, cv2.LINE_AA)
                try:
                    cv2.drawFrameAxes(disp, K, dist, rvec_tag, tvec_tag, TAG_SIZE_M*0.5)
                except Exception:
                    pass
                cv2.putText(disp, f"AprilTag 36h11 id={TAG_ID} OK (25mm)", (12,28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
            except Exception as e:
                cv2.putText(disp, f"Pose fail: {e}", (12,28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)
        else:
            cv2.putText(disp, f"Tag not found: {why}", (12,28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2, cv2.LINE_AA)

        # Status
        cv2.putText(disp, f"Clicks: {len(CLICKED)}/5  [q:quit  r:reset  s/SPACE:solve]",
                    (12,56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        if last_info:
            cv2.putText(disp, last_info, (12,86),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2, cv2.LINE_AA)

        cv2.imshow("calib", disp)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        if key == ord('r'):
            CLICKED.clear()
            last_info = "Reset clicks."
        if key in (ord('s'), 32):  # 's' or SPACE
            if len(CLICKED) != len(EE_POINTS_M):
                last_info = f"Need {len(EE_POINTS_M)} clicks; have {len(CLICKED)}."
                continue
            try:
                (rvec_e, tvec_e, T_c_e, ee_errs, ee_rms), (rvec_tag, tvec_tag, T_c_tag, tag_errs, tag_rms), T_tag_ee = run_solve(img, CLICKED)

                print("\n=================== RESULTS ===================")
                print("T_c_e   (camera -> EE) 4x4:");   print(fmt_T(T_c_e, 5))
                print("-----------------------------------------------")
                print("T_c_tag (camera -> tag) 4x4:");  print(fmt_T(T_c_tag, 5))
                print("-----------------------------------------------")
                print("T_tag_ee (tag -> EE) 4x4:");     print(fmt_T(T_tag_ee, 5))
                print("-----------------------------------------------")
                print(f"EE reproj errors (px): {'  '.join(f'{e:.2f}' for e in ee_errs)} | RMS: {ee_rms:.2f}")
                print(f"TAG reproj errors(px): {'  '.join(f'{e:.2f}' for e in tag_errs)} | RMS: {tag_rms:.2f}")
                print("================================================\n")

                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_json = OUT_DIR / f"calib_tag0_25mm_to_ee_{stamp}.json"
                res = CalibResult(
                    timestamp=stamp, tag_id=TAG_ID, tag_size_m=TAG_SIZE_M,
                    K=K.tolist(), dist=dist.tolist(),
                    ee_points_m=EE_POINTS_M.tolist(), image_points_px=CLICKED,
                    rvec_c_e=rvec_e.reshape(-1).tolist(), tvec_c_e=tvec_e.reshape(-1).tolist(),
                    T_c_e=T_c_e.tolist(),
                    rvec_c_tag=rvec_tag.reshape(-1).tolist(), tvec_c_tag=tvec_tag.reshape(-1).tolist(),
                    T_c_tag=T_c_tag.tolist(), T_tag_ee=T_tag_ee.tolist(),
                    ee_reproj_errs_px=ee_errs, ee_rms_px=ee_rms,
                    tag_reproj_errs_px=tag_errs, tag_rms_px=tag_rms,
                    notes="Use live: T_c_e_live = T_c_tag_live @ T_tag_ee"
                )
                save_result(str(out_json), img, res)
                last_info = f"Saved {out_json.name} (and image)."
            except Exception as e:
                last_info = f"ERROR: {e}"
                print(last_info)

    if rs_pair is None:
        cap.release()
    else:
        rs_pair[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
