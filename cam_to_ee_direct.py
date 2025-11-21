#!/usr/bin/env python3
# cam_to_ee_from_5points.py
# Find T_c_e (camera -> end-effector) directly from 5 clicked 2D-3D correspondences.
# No AprilTag required.
#
# Hotkeys:
#   Left-click : add a point (order matters: Center, TL, TR, BR, BL)
#   r          : reset clicks
#   s / SPACE  : solve PnP, print/save results, draw axes
#   q / ESC    : quit
#
# Output: ./calib_outputs/cte_YYYYmmdd_HHMMSS.json + PNG of the frame.

import os, sys, time, json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

# ====================== CAMERA INTRINSICS (edit to match your stream) ======================
# RealSense color @ 640x480 (use your calibrated values)
K = np.array([[385.4389953613281,   0.0,                316.2204895019531],
              [  0.0,               384.87786865234375, 240.33718872070312],
              [  0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

USE_REALSENSE = True  # use RealSense color stream if available

# ====================== EE 5-POINT MODEL (meters, in EE frame) ============================
# Order must match the clicks: Center, TL, TR, BR, BL
EE_POINTS_M = np.array([
    [ 0.00000,      0.00000,       0.00000],        # Center (this is the EE origin)
    [-0.02525/2,    0.00000,      +0.02075/2],      # Top-Left
    [+0.02525/2,    0.00000,      +0.02075/2],      # Top-Right
    [+0.02525/2,    0.00000,      -0.02075/2],      # Bottom-Right
    [-0.02525/2,    0.00000,      -0.02075/2],      # Bottom-Left
], dtype=np.float64)

# ====================== OUTPUT DIR ======================
OUT_DIR = Path("./calib_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ====================== HELPERS ======================
def rodrigues_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3, 3] = tvec.reshape(3)
    return T

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def reproj_error(K, dist, rvec, tvec, obj_pts, img_pts):
    proj, _ = cv2.projectPoints(obj_pts.reshape(-1,1,3), rvec, tvec, K, dist)
    proj = proj.reshape(-1,2)
    img  = np.asarray(img_pts, dtype=np.float64).reshape(-1,2)
    err  = np.linalg.norm(proj - img, axis=1)
    return err, proj

def draw_clicks(img, pts):
    for i, (u,v) in enumerate(pts):
        cv2.circle(img, (int(u), int(v)), 6, (0,255,0), -1)
        cv2.putText(img, f"{i}", (int(u)+6, int(v)-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)

# ====================== CAPTURE ======================
def init_capture():
    if USE_REALSENSE:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available; falling back to VideoCapture(0).", e)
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
        color  = frames.get_color_frame()
        if not color: raise RuntimeError("No color frame from RealSense.")
        return np.asanyarray(color.get_data())

# ====================== MOUSE ======================
CLICKED = []
def on_mouse(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(CLICKED) < 5:
            CLICKED.append((float(x), float(y)))
            print(f"[CLICK] {len(CLICKED)}/5 at (u={x}, v={y})")
        else:
            print("[INFO] Already have 5 clicks. Press 'r' to reset.")

# ====================== SAVE STRUCT ======================
@dataclass
class CalibResult:
    timestamp: str
    K: list
    dist: list
    ee_points_m: list
    image_points_px: list
    rvec_c_e: list
    tvec_c_e: list
    T_c_e: list
    rms_reproj_px: float
    per_point_err_px: list
    notes: str

# ====================== MAIN ======================
def main():
    print(f"[INFO] OpenCV: {cv2.__version__}")
    cap, rs_pair = init_capture()

    cv2.namedWindow("calib", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calib", on_mouse)

    print("\n=== Instructions ===")
    print("Click 5 image points in ORDER that correspond to EE_POINTS_M:")
    print("   0: Center  | 1: Top-Left | 2: Top-Right | 3: Bottom-Right | 4: Bottom-Left")
    print("Press 's' or SPACE to solve. 'r' resets, 'q' quits.\n")

    last_info = ""
    last_pose = None  # (rvec, tvec)

    while True:
        img  = read_frame(cap, rs_pair)
        disp = img.copy()

        # draw current clicks
        draw_clicks(disp, CLICKED)

        # draw axes if we have a last pose (visual feedback)
        if last_pose is not None:
            rvec, tvec = last_pose
            try:
                cv2.drawFrameAxes(disp, K, dist, rvec, tvec, 0.05)  # 5 cm axis
            except Exception:
                pass

        # HUD
        cv2.putText(disp, f"Clicks: {len(CLICKED)}/5  [q:quit  r:reset  s/SPACE:solve]",
                    (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        if last_info:
            cv2.putText(disp, last_info, (12,56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2, cv2.LINE_AA)

        cv2.imshow("calib", disp)
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        if key == ord('r'):
            CLICKED.clear()
            last_info = "Reset clicks."
            last_pose = None
        if key in (ord('s'), 32):  # 's' or SPACE
            if len(CLICKED) != len(EE_POINTS_M):
                last_info = f"Need {len(EE_POINTS_M)} clicks; have {len(CLICKED)}."
                continue
            try:
                obj  = EE_POINTS_M.reshape(-1,1,3)
                imgp = np.array(CLICKED, dtype=np.float64).reshape(-1,1,2)

                # Initial solve: use ITERATIVE (robust with 5 points)
                ok, rvec, tvec = cv2.solvePnP(obj, imgp, K, dist,
                                               flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    raise RuntimeError("solvePnP failed.")

                # Optional refinement (if available)
                if hasattr(cv2, "solvePnPRefineLM"):
                    rvec, tvec = cv2.solvePnPRefineLM(obj, imgp, K, dist, rvec, tvec)

                # Build T_c_e and report
                T_c_e = rodrigues_to_T(rvec, tvec)

                # Reprojection error
                err_px, proj = reproj_error(K, dist, rvec, tvec, EE_POINTS_M, CLICKED)
                rms = float(np.sqrt((err_px**2).mean()))

                print("\n=================== T_c_e (camera -> EE) ===================")
                print(fmt_T(T_c_e, 5))
                print("------------------------------------------------------------")
                print("Per-point reprojection error (px):", "  ".join(f"{e:.2f}" for e in err_px))
                print(f"RMS reprojection error: {rms:.2f} px")
                print("============================================================\n")

                # Save JSON + PNG
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_json = OUT_DIR / f"cte_{stamp}.json"
                res = CalibResult(
                    timestamp=stamp,
                    K=K.tolist(), dist=dist.tolist(),
                    ee_points_m=EE_POINTS_M.tolist(), image_points_px=CLICKED,
                    rvec_c_e=rvec.reshape(-1).tolist(), tvec_c_e=tvec.reshape(-1).tolist(),
                    T_c_e=T_c_e.tolist(),
                    rms_reproj_px=rms, per_point_err_px=err_px.tolist(),
                    notes="EE origin is EE_POINTS_M[0] (Center). Axes: +x right, +z up, +y outward normal."
                )
                with open(out_json, "w") as f:
                    json.dump(asdict(res), f, indent=2)
                cv2.imwrite(str(out_json.with_suffix(".png")), img)

                last_info = f"Saved {out_json.name} (+ image)."
                last_pose = (rvec, tvec)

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
