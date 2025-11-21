#!/usr/bin/env python3
# object_lock_demo_fixed.py
# 4-click planar registration -> T_cam_obj, lift to base (T_base_obj),
# live reprojection from BASE (not camera) while robot jogs J0.
#
# - Moves all joints to zero, opens gripper, then sets J0 = -90 deg for capture.
# - After clicks & solvePnP, spawns a motion thread: J0 = -95°, -85°, back to -90°.
# - Overlay uses T_base_obj (fixed) + live T_base_cam to project boundary each frame.
# - Draws boundary with safe int32 casting/clipping and shows base-frame coordinates.

import os, sys, time, json, threading
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2

# ----------------------- USER CONFIG -----------------------
# OBJ_PTS_OBJ = np.array([
#     [0.00,   0.00,    0.00],
#     [0.0385, 0.00,    0.00],
#     [0.0385,-0.14925, 0.00],
#     [0.00,  -0.14925, 0.00],
# ], dtype=np.float64)


OBJ_PTS_OBJ = np.array([
    [0.00,   0.00,    0.00],
    [0.0385, 0.00,    0.00],
    [0.0385,-0.14925, 0.00],
    [0.00,  -0.14925, 0.00],
], dtype=np.float64)

K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

RS_WIDTH, RS_HEIGHT, RS_FPS = 640, 480, 15
ROBOT_IP = "192.168.1.99"
SAVE_DIR = Path.home() / "widowx_gelsight" / "object_lock_demo"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------- FIXED CALIB: T_ee_cam -----------------------
# T_ee_cam = np.array([
#     [ 0.00000, -0.34202,  0.93969,  0.05865],
#     [-1.00000,  0.00000,  0.00000,  0.16506],
#     [-0.00000, -0.93969, -0.34202,  0.05427],
#     [ 0.00000,  0.00000,  0.00000,  1.00000],
# ], dtype=np.float64)

# The above is replaced by following


T_ee_cam = np.array([
    [ 0.00000, -0.34202,  0.93969, -0.097412],  # x
    [-1.00000,  0.00000,  0.00000,  0.009000],  # y
    [ 0.00000, -0.93969, -0.34202,  0.054272],  # z
    [ 0.00000,  0.00000,  0.00000,  1.00000],
], dtype=np.float64)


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
def rpy_to_R(roll, pitch, yaw):
    cr, sr = np.cos(roll),  np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw),   np.sin(yaw)
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return Rz @ Ry @ Rx

def make_T(R, t):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t; return T

def mat_str(M):
    return "\n".join(["[" + "  ".join(f"{v: .5f}" for v in row) + "]" for row in M])

def ensure_four_points(obj_pts):
    if obj_pts.shape != (4,3):
        raise ValueError("OBJ_PTS_OBJ must be (4,3) meters.")

def project_points_cam(X_cam):  # (N,3) -> (N,2) float
    uv,_ = cv2.projectPoints(X_cam.reshape(-1,1,3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1,2)

def to_int32_pixels(uv, w, h):  # safe cast & clip
    uv_i = np.rint(uv).astype(np.int32)
    uv_i[:,0] = np.clip(uv_i[:,0], 0, w-1)
    uv_i[:,1] = np.clip(uv_i[:,1], 0, h-1)
    return uv_i

# ----------------------- MOUSE -----------------------
CLICK_PTS = []
def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(CLICK_PTS) < 4:
        CLICK_PTS.append((float(x), float(y)))

# ----------------------- MAIN -----------------------
def main():
    ensure_four_points(OBJ_PTS_OBJ)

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

    # Go to joint zeros
    print("Moving to joint zeros...")
    try:
        driver.set_arm_positions(np.array([0,0,0,0,0,0], dtype=np.float64), 2.0, True)
    except Exception:
        pass
    driver.set_gripper_position(0.03, goal_time=1.0, blocking=True)

    # Set J0 = -90 deg absolute for capture
    print("Setting J0 to -90° for capture pose...")
    try:
        driver.set_arm_positions(np.array([-np.pi/2,0,0,0,0,0], dtype=np.float64), 2.0, True)
    except Exception:
        pass

    # Start RealSense
    print("Starting RealSense...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    prof = pipe.start(cfg)
    time.sleep(0.3)

    # Click UI
    win = "Click 4 points (ESC cancels)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    print(">> Click the 4 object corners in the SAME order as OBJ_PTS_OBJ.")
    img_ref = None
    while True:
        fs = pipe.wait_for_frames()
        cf = fs.get_color_frame()
        if not cf: continue
        img = np.asanyarray(cf.get_data()); img_ref = img.copy()
        for i,(u,v) in enumerate(CLICK_PTS):
            cv2.circle(img, (int(u),int(v)), 4, (0,255,0), -1)
            cv2.putText(img, f"{i+1}", (int(u)+6,int(v)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        cv2.imshow(win, img)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:  # ESC
            pipe.stop(); cv2.destroyAllWindows(); return
        if len(CLICK_PTS) == 4:
            break

    img_h, img_w = img_ref.shape[:2]

    # Solve PnP
    print("Solving PnP...")
    obj_pts = OBJ_PTS_OBJ.reshape(-1,1,3)
    img_pts = np.array(CLICK_PTS, dtype=np.float64).reshape(-1,1,2)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        print("[ERROR] solvePnP failed."); pipe.stop(); cv2.destroyAllWindows(); return

    R_co, _ = cv2.Rodrigues(rvec)   # cam->obj rotation
    t_co = tvec.reshape(3)          # cam->obj translation
    T_cam_obj = make_T(R_co, t_co)

    # Base->Cam at detection
    x,y,z, rx,ry,rz = driver.get_cartesian_positions()
    # T_base_ee = make_T(rpy_to_R(rx,ry,rz), np.array([x,y,z], dtype=np.float64))

    # the above line is replaced by the following 2 lines

    R_be, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    T_base_ee = make_T(R_be, np.array([x, y, z], dtype=np.float64))

    T_base_cam = T_base_ee @ T_ee_cam

    # Lift to base once (this is what "fixes" the object in world)
    T_base_obj = T_base_cam @ T_cam_obj

    # Boundary in object and base
    BND_OBJ = OBJ_PTS_OBJ.copy()
    B_h = np.vstack([BND_OBJ.T, np.ones((1,BND_OBJ.shape[0]))])         # 4xN
    BND_BASE = (T_base_obj @ B_h).T[:, :3]                               # Nx3
    CENT_BASE = BND_BASE.mean(axis=0)

    # Print & save pack
    print("\n========== STORE THESE ==========")
    np.set_printoptions(precision=5, suppress=True)
    print("K =\n", K)
    print("dist =\n", dist)
    print("\nT_ee_cam =\n", mat_str(T_ee_cam))
    print("\nT_cam_obj (at detection) =\n", mat_str(T_cam_obj))
    print("\nT_base_cam (at detection) =\n", mat_str(T_base_cam))
    print("\nT_base_obj (at detection) =\n", mat_str(T_base_obj))
    print("\nBoundary (object frame, m):\n", np.round(BND_OBJ, 5))
    print("\nBoundary (base frame, m):\n", np.round(BND_BASE, 5))
    print("Centroid (base, m):", np.round(CENT_BASE, 5))
    print("=================================\n")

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
        "centroid_base": CENT_BASE.tolist(),
        "image_size": [img_w, img_h],
        "clicks_uv": [tuple(map(float, p)) for p in CLICK_PTS],
    }
    out_json = SAVE_DIR / f"object_lock_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_json, "w") as f:
        json.dump(pack, f, indent=2)
    print(f"[INFO] Saved pack -> {out_json}")

    # -------- Motion thread (absolute targets around -90°) --------
    def jog_thread():
        try:
            base = np.array([-np.pi/2, 0,0,0,0,0], dtype=np.float64)
            driver.set_arm_positions(base + np.deg2rad(np.array([-5,0,0,0,0,0])), 1.2, True)
            time.sleep(3.0)
            driver.set_arm_positions(base + np.deg2rad(np.array([+5,0,0,0,0,0])), 1.2, True)
            time.sleep(3.0)
            driver.set_arm_positions(base, 1.2, True)
        except Exception as e:
            print("[WARN] Motion thread:", e)

    th = threading.Thread(target=jog_thread, daemon=True)
    th.start()

    # -------- Live overlay loop (reprojection from BASE) --------
    print("Overlay running. Press 'q' to quit.")
    font = cv2.FONT_HERSHEY_SIMPLEX

    while True:
        fs = pipe.wait_for_frames()
        cf = fs.get_color_frame()
        if not cf: continue
        img = np.asanyarray(cf.get_data())
        h, w = img.shape[:2]

        # Live Base->Cam
        x,y,z, rx,ry,rz = driver.get_cartesian_positions()
        T_base_ee_live = make_T(rpy_to_R(rx,ry,rz), np.array([x,y,z], dtype=np.float64))
        T_base_cam_live = T_base_ee_live @ T_ee_cam

        # Cam->Obj live = inv(Base->Cam_live) · (Base->Obj)
        T_cam_obj_live = np.linalg.inv(T_base_cam_live) @ T_base_obj

        # Transform boundary OBJ->CAM
        X_cam = (T_cam_obj_live @ B_h).T[:, :3]
        # Keep only points in front of camera (Z>0); for a convex quad it’s fine.
        # (We still draw the full quad; projection will be valid if all Z>0)
        uv = project_points_cam(X_cam)
        uv_i = to_int32_pixels(uv, w, h)

        # Draw polygon
        poly = uv_i.reshape(-1,1,2)
        for i,(uu,vv) in enumerate(uv_i.tolist()):
            cv2.circle(img, (uu,vv), 3, (0,255,0), -1)
            cv2.putText(img, f"{i+1}", (uu+6, vv-6), font, 0.5, (0,255,0), 1)
        cv2.polylines(img, [poly], True, (0,255,0), 2)

        # Display base-frame info (centroid & first vertex)
        cB = CENT_BASE
        v0 = BND_BASE[0]
        txt1 = f"Centroid_base [m]: x={cB[0]:+.3f}, y={cB[1]:+.3f}, z={cB[2]:+.3f}"
        txt2 = f"V0_base [m]: x={v0[0]:+.3f}, y={v0[1]:+.3f}, z={v0[2]:+.3f}"
        cv2.rectangle(img, (5,5), (5+540, 5+40), (0,0,0), -1)
        cv2.putText(img, txt1, (10,25), font, 0.6, (0,255,255), 1, cv2.LINE_AA)
        cv2.putText(img, txt2, (10,45), font, 0.6, (0,255,255), 1, cv2.LINE_AA)

        cv2.imshow("Object-locked boundary (BASE-driven reprojection)", img)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break

    pipe.stop()
    cv2.destroyAllWindows()
    print("Done.")

if __name__ == "__main__":
    main()
