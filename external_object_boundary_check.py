#!/usr/bin/env python3
# object_lock_reproject_from_base.py
# Live feed + BASE-frame reprojection (no clicks). Robot runs a motion script.
# Draw the saved BASE-frame boundary only when it is visible in the color image.

import os, sys, time, json, threading
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

# ----------------------- USER CONFIG -----------------------
ROBOT_IP = "192.168.1.99"
RS_WIDTH, RS_HEIGHT, RS_FPS = 640, 480, 15
SAVE_DIR = Path.home() / "widowx_gelsight" / "object_lock_demo"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Camera intrinsics (from your earlier calibration)
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# Fixed EE -> camera_color_optical_frame (CONFIRMED)
T_ee_cam = np.array([
    [ 0.00000, -0.34202,  0.93969, -0.097412],
    [-1.00000,  0.00000,  0.00000,  0.009000],
    [ 0.00000, -0.93969, -0.34202,  0.054272],
    [ 0.00000,  0.00000,  0.00000,  1.00000],
], dtype=np.float64)

# Your saved BOUNDARY in BASE frame (meters) — the 4 corners
BND_BASE = np.array([
    [ 0.02353, -0.41595,  0.19299],
    [-0.01479, -0.41229,  0.19280],
    [-0.01347, -0.40622,  0.04368],
    [ 0.02485, -0.40988,  0.04387],
], dtype=np.float64)

# Hysteresis for visibility (avoid flicker)
VISIBLE_CONSEC_N = 3

# Cartesian nudge magnitudes (meters) for up/left/down/right
NUDGE_DZ = +0.020   # up/down along +Z (base frame up)
NUDGE_DY = +0.020   # left/right along +Y (base frame left)

# ----------------------- IMPORTS -----------------------
try:
    import pyrealsense2 as rs
except Exception as e:
    print("[ERROR] pyrealsense2 not available:", e); sys.exit(1)

try:
    import trossen_arm
    from trossen_arm import Mode
except Exception as e:
    print("[ERROR] trossen_arm SDK not available:", e); sys.exit(1)

# ----------------------- UTILS -----------------------
def make_T(R, t):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t; return T

def mat_str(M):
    return "\n".join(["[" + "  ".join(f"{v: .5f}" for v in row) + "]" for row in M])

def to_int32_pixels(uv, w, h):  # safe cast & clip
    uv_i = np.rint(uv).astype(np.int32)
    uv_i[:,0] = np.clip(uv_i[:,0], 0, w-1)
    uv_i[:,1] = np.clip(uv_i[:,1], 0, h-1)
    return uv_i

def boundary_cam_from_base(T_base_cam, B_base):
    """Transform BASE->CAM and return Nx3 CAM points."""
    N = B_base.shape[0]
    B_h = np.hstack([B_base, np.ones((N,1))])              # Nx4
    X_cam = (np.linalg.inv(T_base_cam) @ B_h.T).T[:, :3]   # Nx3
    return X_cam

def project_points_cam(X_cam):
    """(N,3) -> (N,2) float using current K/dist (rvec=tvec zero since in CAM)."""
    uv, _ = cv2.projectPoints(X_cam.reshape(-1,1,3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1,2)

def mostly_in_frame(uv_i, w, h, min_in=3):
    inside = (uv_i[:,0] >= 0) & (uv_i[:,0] < w) & (uv_i[:,1] >= 0) & (uv_i[:,1] < h)
    return int(np.count_nonzero(inside)) >= min_in

def get_T_base_ee_from_driver(driver):
    x, y, z, rx, ry, rz = driver.get_cartesian_positions()
    # angle-axis (rx,ry,rz) -> R with Rodrigues
    R_be, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    return make_T(R_be, np.array([x, y, z], dtype=np.float64))

def try_set_cartesian_by(driver, dxyz=(0,0,0), drvec=(0,0,0), secs=1.5, blocking=True):
    """
    Attempt a small Cartesian nudge relative to current EE pose.
    If SDK lacks set_cartesian_positions, print a warning.
    """
    try:
        # Current pose
        x, y, z, rx, ry, rz = driver.get_cartesian_positions()
        tgt_xyz  = np.array([x, y, z], dtype=np.float64) + np.array(dxyz, dtype=np.float64)
        tgt_rvec = np.array([rx, ry, rz], dtype=np.float64) + np.array(drvec, dtype=np.float64)
        if hasattr(driver, "set_cartesian_positions"):
            driver.set_cartesian_positions(np.hstack([tgt_xyz, tgt_rvec]), secs, blocking)
        else:
            print("[WARN] driver.set_cartesian_positions(...) not available; skipping Cartesian nudge.")
    except Exception as e:
        print("[WARN] Cartesian nudge failed:", e)

# ----------------------- MAIN -----------------------
def main():
    # Init robot
    print("Initializing robot...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        ROBOT_IP,
        False
    )
    driver.set_all_modes(Mode.position)

    # Move to joint zeros, open gripper
    try:
        driver.set_arm_positions(np.array([0,0,0,0,0,0], dtype=np.float64), 2.0, True)
    except Exception:
        pass
    try:
        driver.set_gripper_position(0.03, goal_time=1.0, blocking=True)
    except Exception:
        pass

    # Motion sequence in a background thread
    def motion_thread():
        try:
            def goJ(q0_deg, t=1.6):
                q = np.array([np.deg2rad(q0_deg), 0,0,0,0,0], dtype=np.float64)
                driver.set_arm_positions(q, t, True)

            # 1) J0 -> -90°
            goJ(-90); time.sleep(3.0)

            # 2) J0 -> -85° (rest)
            goJ(-85); time.sleep(3.0)

            # 3) J0 -> -95° (rest)
            goJ(-95); time.sleep(3.0)

            # 4) Cartesian nudges around same spot (rest 3s after each)
            #    Up (+Z), Left (+Y), Down (-Z), Right (-Y)
            print("[MOTION] Cartesian nudge: UP")
            try_set_cartesian_by(driver, dxyz=(0, 0, +NUDGE_DZ), secs=1.6, blocking=True)
            time.sleep(3.0)

            print("[MOTION] Cartesian nudge: LEFT")
            try_set_cartesian_by(driver, dxyz=(0, +NUDGE_DY, 0), secs=1.6, blocking=True)
            time.sleep(3.0)

            print("[MOTION] Cartesian nudge: DOWN")
            try_set_cartesian_by(driver, dxyz=(0, 0, -NUDGE_DZ), secs=1.6, blocking=True)
            time.sleep(3.0)

            print("[MOTION] Cartesian nudge: RIGHT")
            try_set_cartesian_by(driver, dxyz=(0, -NUDGE_DY, 0), secs=1.6, blocking=True)
            time.sleep(3.0)

            # 5) Return to J0 = -90° (rest)
            goJ(-90); time.sleep(3.0)

            print("[MOTION] Sequence complete.")
        except Exception as e:
            print("[WARN] Motion thread exception:", e)

    th = threading.Thread(target=motion_thread, daemon=True)
    th.start()

    # Start RealSense
    print("Starting RealSense...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    prof = pipe.start(cfg)
    time.sleep(0.3)

    # Live overlay loop
    print("Overlay running. Press 'q' to quit.")
    font = cv2.FONT_HERSHEY_SIMPLEX
    visible_counter = 0

    while True:
        fs = pipe.wait_for_frames()
        cf = fs.get_color_frame()
        if not cf:
            continue
        img = np.asanyarray(cf.get_data())
        h, w = img.shape[:2]

        # Live Base->Cam
        T_base_ee_live = get_T_base_ee_from_driver(driver)
        T_base_cam_live = T_base_ee_live @ T_ee_cam

        # Transform boundary BASE->CAM and project
        X_cam = boundary_cam_from_base(T_base_cam_live, BND_BASE)   # Nx3
        Zpos = X_cam[:, 2] > 0.0
        if np.all(Zpos):
            uv = project_points_cam(X_cam)                         # Nx2 (float)
            uv_i = to_int32_pixels(uv, w, h)                       # Nx2 (int)
            if mostly_in_frame(uv_i, w, h, min_in=3):
                visible_counter = min(VISIBLE_CONSEC_N, visible_counter + 1)
            else:
                visible_counter = max(0, visible_counter - 1)
        else:
            visible_counter = max(0, visible_counter - 1)

        # Draw only if stably visible
        if visible_counter >= VISIBLE_CONSEC_N:
            poly = uv_i.reshape(-1,1,2)
            for i,(uu,vv) in enumerate(uv_i.tolist()):
                cv2.circle(img, (uu,vv), 3, (0,255,0), -1)
                cv2.putText(img, f"{i+1}", (uu+6, vv-6), font, 0.6, (0,255,0), 1)
            cv2.polylines(img, [poly], True, (0,255,0), 2)

            # Optional: annotate current J0 and small telemetry
            try:
                q = driver.get_arm_positions()
                j0_deg = np.rad2deg(float(q[0]))
                cv2.putText(img, f"J0 = {j0_deg:+.1f} deg", (10,25), font, 0.7, (0,255,255), 1, cv2.LINE_AA)
            except Exception:
                pass
        else:
            # Soft hint that we’re waiting for visibility
            cv2.putText(img, "Waiting for object visibility...", (10,25), font, 0.7, (0,200,255), 1, cv2.LINE_AA)

        cv2.imshow("BASE-locked boundary (auto when visible)", img)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break

    pipe.stop()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
