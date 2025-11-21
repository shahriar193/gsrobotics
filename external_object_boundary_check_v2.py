#!/usr/bin/env python3
# external_object_boundary_check_J0_sequence.py
# Live RealSense feed + BASE-frame reprojection (no clicks, no nudges).
# Motion sequence on J0 only: -90, -85, -95, -80, -100, -75, -105, -90 (3s rest each).

import sys, time, threading
import numpy as np
import cv2

# ----------------------- USER CONFIG -----------------------
ROBOT_IP = "192.168.1.99"
RS_WIDTH, RS_HEIGHT, RS_FPS = 640, 480, 15
VISIBLE_CONSEC_N = 3       # frames to confirm visibility before drawing
REST_SEC = 3.0             # rest time after each J0 target (seconds)

# Camera intrinsics (your calibration)
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# ---------- Fixed EE -> camera_color_optical_frame (CONFIRMED by you) ----------
T_ee_cam = np.array([
    [ 0.00000, -0.34202,  0.93969, -0.097412],
    [-1.00000,  0.00000,  0.00000,  0.009000],
    [ 0.00000, -0.93969, -0.34202,  0.054272],
    [ 0.00000,  0.00000,  0.00000,  1.00000],
], dtype=np.float64)

# ---------- Your saved 4-corner boundary in BASE frame (meters) ----------
# BND_BASE = np.array([
#     [ 0.02353, -0.41595,  0.19299],
#     [-0.01479, -0.41229,  0.19280],
#     [-0.01347, -0.40622,  0.04368],
#     [ 0.02485, -0.40988,  0.04387],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.02339, -0.40105,  0.19325],
#     [-0.01511, -0.40152,  0.19319],
#     [-0.0148,  -0.40591,  0.044  ],
#     [ 0.02369, -0.40544,  0.04407],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.02044, -0.41369,  0.17954],
#     [-0.01806, -0.41302,  0.17925],
#     [-0.01696, -0.41493,  0.03001],
#     [ 0.02153, -0.4156,   0.0303 ],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.02049, -0.41457,  0.17979],
#     [-0.01798, -0.41303,  0.17952],
#     [-0.01696, -0.41349,  0.03028],
#     [ 0.02151, -0.41503,  0.03055],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.02076, -0.42306,  0.17841],
#     [-0.01774, -0.4233,   0.1781 ],
#     [-0.01658, -0.41752,  0.02897],
#     [ 0.02192, -0.41728,  0.02927],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.0189,  -0.43112,  0.18703],
#     [-0.0196,  -0.4312,   0.18711],
#     [-0.01993, -0.4116,   0.03915],
#     [ 0.01857, -0.41151,  0.03908],
# ], dtype=np.float64)

# BND_BASE = np.array([
#     [ 0.01768, -0.43306,  0.18654],
#     [-0.02076, -0.4352,   0.18626],
#     [-0.02086, -0.41392,  0.03853],
#     [ 0.01758, -0.41178,  0.03881],
# ], dtype=np.float64)

# BND_BASE = np.array([
#  [ 0.01832, -0.43445,  0.18676],
#  [-0.02013, -0.43634,  0.18653],
#  [-0.02038, -0.41288,  0.03913],
#  [ 0.01808, -0.41099,  0.03937],
#  ], dtype=np.float64)

BND_BASE = np.array([
    [ 0.0185,  -0.43783,  0.18641],
    [-0.01991, -0.44044,  0.18594],
    [-0.01998, -0.41304,  0.03923],
    [ 0.01843, -0.41042,  0.0397 ],
], dtype=np.float64)


# J0 sequence (degrees)
J0_SEQUENCE = [-90, -85, -95, -80, -100, -75, -105, -90]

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

# ----------------------- HELPERS -----------------------
def make_T(R, t):
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = t; return T

def project_points_cam(X_cam):
    uv, _ = cv2.projectPoints(X_cam.reshape(-1,1,3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1,2)

def to_int32_pixels(uv, w, h):
    uv_i = np.rint(uv).astype(np.int32)
    uv_i[:,0] = np.clip(uv_i[:,0], 0, w-1)
    uv_i[:,1] = np.clip(uv_i[:,1], 0, h-1)
    return uv_i

def mostly_in_frame(uv_i, w, h, min_in=3):
    inside = (uv_i[:,0] >= 0) & (uv_i[:,0] < w) & (uv_i[:,1] >= 0) & (uv_i[:,1] < h)
    return int(np.count_nonzero(inside)) >= min_in

def safe_get_cartesian_positions(driver, retries=3, delay=0.12):
    for k in range(retries):
        try:
            return driver.get_cartesian_positions()
        except Exception:
            if k == retries - 1: raise
            time.sleep(delay)

def get_T_base_ee_from_driver(driver):
    x, y, z, rx, ry, rz = safe_get_cartesian_positions(driver)
    # (rx,ry,rz) is angle-axis; convert via Rodrigues
    R_be, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
    return make_T(R_be, np.array([x, y, z], dtype=np.float64))

def boundary_cam_from_base(T_base_cam, B_base):
    B_h = np.hstack([B_base, np.ones((B_base.shape[0],1))])    # Nx4
    X_cam = (np.linalg.inv(T_base_cam) @ B_h.T).T[:, :3]       # Nx3
    return X_cam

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

    # Go to joint zeros and open gripper (best-effort)
    try:
        driver.set_arm_positions(np.array([0,0,0,0,0,0], dtype=np.float64), 1.8, True)
    except Exception:
        pass
    try:
        driver.set_gripper_position(0.03, goal_time=1.0, blocking=True)
    except Exception:
        pass

    # Start motion thread: J0-only sequence, with REST_SEC between each
    def motion_thread():
        try:
            def goJ0(deg, t=1.5, rest=REST_SEC):
                q = np.array([np.deg2rad(deg), 0,0,0,0,0], dtype=np.float64)
                driver.set_arm_positions(q, t, True)
                time.sleep(rest)

            for d in J0_SEQUENCE:
                goJ0(d)
            print("[MOTION] J0 sequence complete.")
        except Exception as e:
            print("[WARN] Motion thread exception:", e)

    threading.Thread(target=motion_thread, daemon=True).start()

    # Start RealSense
    print("Starting RealSense...")
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, RS_WIDTH, RS_HEIGHT, rs.format.bgr8, RS_FPS)
    pipe.start(cfg)
    time.sleep(0.35)  # small settle

    # Live overlay loop
    print("Overlay running. Press 'q' to quit.")
    font = cv2.FONT_HERSHEY_SIMPLEX
    visible_counter = 0

    try:
        while True:
            fs = pipe.wait_for_frames()
            cf = fs.get_color_frame()
            if not cf:
                continue
            img = np.asanyarray(cf.get_data())
            h, w = img.shape[:2]

            # Base->Cam (live): T_base_cam_live = T_base_ee_live @ T_ee_cam
            T_base_ee_live = get_T_base_ee_from_driver(driver)
            T_base_cam_live = T_base_ee_live @ T_ee_cam

            # Transform saved boundary BASE->CAM and project
            X_cam = boundary_cam_from_base(T_base_cam_live, BND_BASE)
            if np.all(X_cam[:,2] > 0.0):
                uv = project_points_cam(X_cam)
                uv_i = to_int32_pixels(uv, w, h)
                if mostly_in_frame(uv_i, w, h, min_in=3):
                    visible_counter = min(VISIBLE_CONSEC_N, visible_counter + 1)
                else:
                    visible_counter = max(0, visible_counter - 1)
            else:
                visible_counter = max(0, visible_counter - 1)

            # Draw if stably visible
            if visible_counter >= VISIBLE_CONSEC_N:
                poly = uv_i.reshape(-1,1,2)
                for i,(uu,vv) in enumerate(uv_i.tolist()):
                    cv2.circle(img, (uu,vv), 3, (0,255,0), -1)
                    cv2.putText(img, f"{i+1}", (uu+6, vv-6), font, 0.6, (0,255,0), 1)
                cv2.polylines(img, [poly], True, (0,255,0), 2)

                # Optional: annotate J0
                try:
                    q = driver.get_arm_positions()
                    j0_deg = np.rad2deg(float(q[0]))
                    cv2.putText(img, f"J0 = {j0_deg:+.1f} deg", (10,25), font, 0.7, (0,255,255), 1, cv2.LINE_AA)
                except Exception:
                    pass
            else:
                cv2.putText(img, "Waiting for object visibility...", (10,25), font, 0.7, (0,200,255), 1, cv2.LINE_AA)

            cv2.imshow("BASE-locked boundary (J0 sequence)", img)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                break

    finally:
        pipe.stop()
        cv2.destroyAllWindows()
        print("Done.")

if __name__ == "__main__":
    main()
