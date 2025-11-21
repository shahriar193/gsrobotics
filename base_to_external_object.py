#!/usr/bin/env python3
# object_lock_demo.py
# Click-4 planar object registration + persistent boundary reprojection while robot moves
# Robot: Trossen/Interbotix WidowX AI Follower (WXAI V0)
# Camera: Intel RealSense (color stream), using provided intrinsics/distortion.
#
# Notes:
# - Provide 4 coplanar object points in the object's local frame (meters), in the SAME order you will click.
# - We estimate T_cam_obj via PnP, then lift to base: T_base_obj = T_base_cam · T_cam_obj.
# - We overlay the boundary in the image continuously by reprojecting with the *live* T_base_cam.
# - We then jog Joint-0 by -5° and +5° to demonstrate the boundary stays fixed to the object.

import os, sys, time, json
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

# ----------------------- USER CONFIG (EDIT THIS) -----------------------
# 4 object points in object's local frame (meters), in the SAME order you will click.
# Example placeholder (square 0.05 m side, Z=0 plane); REPLACE with your actual points:
OBJ_PTS_OBJ = np.array([
    [0.00, 0.00, 0.00],
    [0.0385, 0.00, 0.00],
    [0.0385, -0.14925, 0.00],
    [0.0, -0.14925, 0.00],
], dtype=np.float64)

# RealSense intrinsics & distortion (from user)
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# Which stream to show (color)
RS_WIDTH, RS_HEIGHT, RS_FPS = 640, 480, 15  # matches intrinsics scale you provided

# Robot connection
ROBOT_IP = "192.168.1.99"

# Where to save the calibration pack
SAVE_DIR = Path.home() / "widowx_gelsight" / "object_lock_demo"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------- FIXED CALIB: T_ee_cam (URDF) -----------------------
# Camera = camera_color_optical_frame; EE = ee_gripper_link.
# From your URDF-derived constants (meters), rounded to 5 decimals:
T_ee_cam = np.array([
    [ 0.00000, -0.34202,  0.93969,  0.05865],
    [-1.00000,  0.00000,  0.00000,  0.16506],
    [-0.00000, -0.93969, -0.34202,  0.05427],
    [ 0.00000,  0.00000,  0.00000,  1.00000],
], dtype=np.float64)

# ----------------------- IMPORT ROBOT + REALSENSE -----------------------
try:
    import pyrealsense2 as rs
    RS_OK = True
except Exception as e:
    RS_OK = False
    print("[ERROR] pyrealsense2 not available:", e)
    sys.exit(1)

try:
    import trossen_arm
    from trossen_arm import Mode
except Exception as e:
    print("[ERROR] trossen_arm SDK not available:", e)
    sys.exit(1)

# ----------------------- UTILS -----------------------
def rpy_to_R(roll, pitch, yaw):
    # yaw-pitch-roll (Z-Y-X)
    cr, sr = np.cos(roll),  np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw),   np.sin(yaw)
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return Rz @ Ry @ Rx

def make_T(R, t):
    T = np.eye(4)
    T[:3,:3] = R
    T[:3, 3] = t
    return T

def mat_str(M):
    # Pretty 4x4 with 5 decimals
    return "\n".join(["[" + "  ".join(f"{v: .5f}" for v in row) + "]" for row in M])

def ensure_four_points(obj_pts):
    if obj_pts.shape != (4,3):
        raise ValueError("OBJ_PTS_OBJ must be a (4,3) array of 3D points (meters).")

# ----------------------- MOUSE CLICK HANDLER -----------------------
CLICK_PTS = []
def on_mouse(event, x, y, flags, param):
    global CLICK_PTS
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(CLICK_PTS) < 4:
            CLICK_PTS.append((float(x), float(y)))

# ----------------------- MAIN -----------------------
def main():
    ensure_four_points(OBJ_PTS_OBJ)

    # %% Initialize robot
    print("Initializing robot...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        ROBOT_IP,
        False
    )
    driver.set_all_modes(Mode.position)

    # Move all joints to zeros
    print("Homing to joint zeros...")
    try:
        driver.set_arm_positions(np.array([0.0,0.0,0.,0.,0.,0.], dtype=np.float64), 2.0, True)
    except Exception:
        pass
    # Open Gripper
    driver.set_gripper_position(0.03, goal_time=1.0, blocking=True)

    # Move all joints to -90
    print("Homing to joint zeros...")
    try:
        driver.set_arm_positions(np.array([-np.pi/2,0.,0.,0.,0.,0.], dtype=np.float64), 2.0, True)
    except Exception:
        pass

    # %% Start RealSense (color)
    print("Starting RealSense...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    prof = pipe.start(cfg)
    time.sleep(0.3)  # small settle

    # %% UI window + clicks
    win = "Click 4 points (ESC to quit)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    print(">> Provide 4 clicks on the object corners (order must match OBJ_PTS_OBJ).")
    print("   Press ESC to cancel.")
    img_ref = None

    # Acquire clicks
    while True:
        fs = pipe.wait_for_frames()
        cf = fs.get_color_frame()
        if not cf: 
            continue
        img = np.asanyarray(cf.get_data())
        img_ref = img.copy()

        # draw current clicks
        for i,(u,v) in enumerate(CLICK_PTS):
            cv2.circle(img, (int(u), int(v)), 4, (0,255,0), -1)
            cv2.putText(img, f"{i+1}", (int(u)+6, int(v)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        cv2.imshow(win, img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("Cancelled.")
            pipe.stop()
            cv2.destroyAllWindows()
            return
        if len(CLICK_PTS) == 4:
            break

    img0 = img_ref.copy()
    img_h, img_w = img0.shape[:2]

    # %% Solve PnP: object (OBJ_PTS_OBJ) -> camera (clicks)
    print("Solving PnP...")
    obj_pts = OBJ_PTS_OBJ.reshape(-1,1,3)               # (4,1,3)
    img_pts = np.array(CLICK_PTS, dtype=np.float64).reshape(-1,1,2)  # (4,1,2)

    # Use ITERATIVE; planar 4-pt is fine; IPPE available if desired.
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        print("[ERROR] solvePnP failed.")
        pipe.stop()
        cv2.destroyAllWindows()
        return

    R_co, _ = cv2.Rodrigues(rvec)  # R_cam_obj
    t_co = tvec.reshape(3)         # t_cam_obj
    T_cam_obj = make_T(R_co, t_co)

    # %% Build T_base_cam at detection time (from driver pose)
    # driver.get_cartesian_positions() returns Base→EE pose as [x,y,z, rx,ry,rz]
    x,y,z, rx,ry,rz = driver.get_cartesian_positions()
    R_bee = rpy_to_R(rx, ry, rz)
    T_base_ee = make_T(R_bee, np.array([x,y,z], dtype=np.float64))
    T_base_cam = T_base_ee @ T_ee_cam

    # Lift object to base
    T_base_obj = T_base_cam @ T_cam_obj

    # Prepare boundary vertices (object/local and base)
    # Here we use the same 4 points as the boundary polygon; you can densify if desired.
    BND_OBJ = OBJ_PTS_OBJ.copy()
    BND_BASE = (T_base_obj @ np.vstack([BND_OBJ.T, np.ones((1,BND_OBJ.shape[0]))])).T[:, :3]

    # %% Print everything you need to store (rounded to 5 decimals)
    print("\n========== STORE THESE ==========")
    np.set_printoptions(precision=5, suppress=True)
    print("K =\n", K)
    print("dist =\n", dist)
    print("\nT_ee_cam =\n", mat_str(T_ee_cam))
    print("\nT_cam_obj (at detection) =\n", mat_str(T_cam_obj))
    print("\nT_base_cam (at detection) =\n", mat_str(T_base_cam))
    print("\nT_base_obj (at detection) =\n", mat_str(T_base_obj))
    print("\nBoundary vertices (object frame, m):\n", np.round(BND_OBJ, 5))
    print("\nBoundary vertices (base frame, m):\n", np.round(BND_BASE, 5))
    print("=================================\n")

    # Save JSON pack
    pack = {
        "timestamp": datetime.now().isoformat(),
        "K": K.tolist(),
        "dist": dist.tolist(),
        "T_ee_cam": T_ee_cam.tolist(),
        "T_cam_obj_at_detection": T_cam_obj.tolist(),
        "T_base_cam_at_detection": T_base_cam.tolist(),
        "T_base_obj": T_base_obj.tolist(),
        "boundary_obj": BND_OBJ.tolist(),
        "boundary_base": BND_BASE.tolist(),
        "image_size": [img_w, img_h],
        "clicks_uv": CLICK_PTS,
    }
    out_json = SAVE_DIR / f"object_lock_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_json, "w") as f:
        json.dump(pack, f, indent=2)
    print(f"[INFO] Saved pack -> {out_json}")

    # %% Begin live overlay; show boundary while robot moves
    def project_pts_cam_to_img(X_cam):
        # X_cam: (N,3), returns (N,2)
        x,_ = cv2.projectPoints(X_cam.reshape(-1,1,3), np.zeros(3), np.zeros(3), K, dist)
        return x.reshape(-1,2)

    def object_polygon_pixels(T_base_cam_live):
        # Compute T_cam_obj_live = inv(T_base_cam_live) · T_base_obj
        T_cam_base_live = np.linalg.inv(T_base_cam_live)
        T_cam_obj_live = T_cam_base_live @ T_base_obj
        # Transform boundary (object->cam)
        B = np.vstack([BND_OBJ.T, np.ones((1,BND_OBJ.shape[0]))])          # (4xN)
        X_cam = (T_cam_obj_live @ B).T[:, :3]                               # (N,3)
        # Project to pixels
        uv = project_pts_cam_to_img(X_cam)                                  # (N,2)
        return uv

    print("Starting live overlay. Press 'q' to quit after motion demo...")
    t0 = time.time()
    phase = 0
    moved_left = False
    moved_right = False

    while True:
        # Read current camera image
        fs = pipe.wait_for_frames()
        cf = fs.get_color_frame()
        if not cf:
            continue
        img = np.asanyarray(cf.get_data())

        # Live Base→EE and Base→Cam
        x,y,z, rx,ry,rz = driver.get_cartesian_positions()
        R_bee = rpy_to_R(rx, ry, rz)
        T_base_ee_live = make_T(R_bee, np.array([x,y,z], dtype=np.float64))
        T_base_cam_live = T_base_ee_live @ T_ee_cam

        # Project boundary
        uv = object_polygon_pixels(T_base_cam_live).astype(int)

        # Draw polygon and points
        for i,(u,v) in enumerate(uv):
            cv2.circle(img, (u,v), 3, (0,255,0), -1)
            cv2.putText(img, f"{i+1}", (u+5, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        cv2.polylines(img, [uv.reshape(-1,1,2)], isClosed=True, color=(0,255,0), thickness=2)

        # Simple motion demo: after 2s, jog J0 to -5°, after another 2s, +5°, then return to 0
        t = time.time() - t0
        if (t > 2.0) and (not moved_left):
            target = np.deg2rad(np.array([-5, 0, 0, 0, 0, 0], dtype=np.float64))
            driver.set_arm_positions(target, 1.5, True)
            moved_left = True
        if (t > 4.0) and (not moved_right):
            target = np.deg2rad(np.array([+5, 0, 0, 0, 0, 0], dtype=np.float64))
            driver.set_arm_positions(target, 1.5, True)
            moved_right = True
        if (t > 6.0) and (phase == 0):
            target = np.deg2rad(np.array([0, 0, 0, 0, 0, 0], dtype=np.float64))
            driver.set_arm_positions(target, 1.5, True)
            phase = 1  # only once

        cv2.imshow("Object-locked boundary (press q to quit)", img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q or ESC
            break

    pipe.stop()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
