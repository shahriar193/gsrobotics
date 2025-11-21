#!/usr/bin/env python3
# ee_correction_live_grip_sweep.py
# Live corrected projection while sweeping gripper opening u:
#   0.040 -> 0.035 -> 0.030 -> 0.025 -> 0.020  (with dwells)
#
# Uses ΔT (end correction) from your earlier calibration:
#   T_b_ee_out = T_b_ee_nom(u) @ DeltaT
#
# Blue markers = 5 model points (center + 4 corners) projected with corrected pose.

import math, time
import numpy as np
import cv2

# Prefer RealSense; fallback to webcam
try:
    import pyrealsense2 as rs
    RS_OK = True
except Exception:
    RS_OK = False

import trossen_arm
from trossen_arm import Mode

# ------------------- User geometry (meters, EE frame) -------------------
DX = 0.02525 / 2.0
DZ = 0.02075 / 2.0

# ------------------- Left-carriage model params (meters) -------------------
Lx  = 0.06950 - 0.083
Ly0 = 0.02300 - 0.0199
Lz  = 0.0

# ------------------- ΔT from your calibration (update if you recalibrate) -------------------
# DeltaT = np.array([
#     [ 0.999738, -0.018292,  0.013758,  0.003088],
#     [ 0.018092,  0.999731,  0.014543,  0.001458],
#     [-0.014020, -0.014290,  0.999800, -0.002141],
#     [ 0.      ,  0.      ,  0.      ,  1.      ],
# ], dtype=float)

# DeltaT = np.array([
#  [ 0.999788, -0.006721,  0.019445,  0.00294],
#  [ 0.006461,  0.999889,  0.013404,  0.001348],
#  [-0.019533, -0.013275,  0.999721, -0.002218],
#  [ 0.,        0.,        0.,        1.      ],], dtype=float)

DeltaT_corr = np.array([
    [ 0.999582, -0.028879, -0.001583,  0.002955],
    [ 0.028909,  0.999303,  0.023615,  0.00007 ],
    [ 0.0009,   -0.023651,  0.99972,  -0.002194],
    [ 0.,        0.,        0.,        1.      ],
], dtype=float)

# ------------------- Tiny, crisp markers -------------------
MARKER_SIZE = 5       # pixels
MARKER_THICK = 1

# ------------------- Math helpers -------------------
def rpy_to_rotmat(roll, pitch, yaw):
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)
    Rz = np.array([[ cy, -sy, 0.0],
                   [ sy,  cy, 0.0],
                   [0.0, 0.0, 1.0]], dtype=float)
    Ry = np.array([[ cp, 0.0,  sp],
                   [0.0, 1.0, 0.0],
                   [-sp, 0.0,  cp]], dtype=float)
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0,  cr, -sr],
                   [0.0,  sr,  cr]], dtype=float)
    return Rz @ Ry @ Rx

def T_from_rpy_xyz(rpy, xyz):
    T = np.eye(4, dtype=float)
    T[:3,:3] = rpy_to_rotmat(*rpy)
    T[:3, 3] = np.array(xyz, dtype=float)
    return T

def invert_T(T):
    R = T[:3,:3]; t = T[:3,3]
    Ti = np.eye(4, dtype=float)
    Ti[:3,:3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def pose6_to_T_bE0(pose6):
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    T = np.eye(4, dtype=float)
    T[:3,:3] = rpy_to_rotmat(rx, ry, rz)
    T[:3, 3] = np.array([x,y,z], dtype=float)
    return T

# def left_carriage_from_pose6_and_u(pose6, u):
#     x, y, z, rx, ry, rz = [float(v) for v in pose6]
#     p_ee = np.array([x,y,z], dtype=float)
#     R_ee = rpy_to_rotmat(rx, ry, rz)
#     v_left_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
#     p_left = p_ee + R_ee @ v_left_ee
#     return p_left, R_ee

# def T_be_from_left_carriage(pose6, u):
#     p_left, R_ee = left_carriage_from_pose6_and_u(pose6, u)
#     T = np.eye(4, dtype=float)
#     T[:3,:3] = R_ee
#     T[:3, 3] = p_left
#     return T

# ----- small-angle rotation helpers (EE-frame) -----
def Rx(theta):  # roll
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=float)

def Ry(theta):  # pitch
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=float)

def Rz(theta):  # yaw
    c,s = math.cos(theta), math.sin(theta)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=float)

# ======== fitted gripper-width correction params (from your CSV) ========
U0_REF = 0.04000       # [m] reference opening used in the sweep
S_Y    = 1.0641        # unitless scale on u along +Y_ee

AX_M_PER_M = 0.000004  # X cross-translation per meter of Δu
BZ_M_PER_M = 0.000011  # Z cross-translatio


DeltaT = np.array([
    [ 0.999582, -0.028879, -0.001583,  0.002955],
    [ 0.028909,  0.999303,  0.023615,  0.00007 ],
    [ 0.0009,   -0.023651,  0.99972,  -0.002194],
    [ 0.,        0.,        0.,        1.      ],
], dtype=float)



ROLL_RAD_PER_M  = -0.6851913  # α, Rx per meter of Δu
PITCH_RAD_PER_M =  0.7965433  # β, Ry per meter of Δu
YAW_RAD_PER_M   =  0.2435981  # γ, Rz per meter of Δu

# ======== corrected left-carriage pose from EE pose + u ========
def left_carriage_from_pose6_and_u(pose6, u):
    """
    pose6: [x,y,z, rx,ry,rz] in base frame (meters, radians) -- EE (stock) pose
    u    : gripper opening [m]
    Returns: (p_left_base, R_left_base) for the modified EE (left_carriage)
    """
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x, y, z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)

    # width change relative to reference
    du = float(U0_REF - u)   # [m]; positive when closing from 0.040 toward smaller

    # --- corrected offset expressed in the EE frame ---
    # translation with Y-scale and small cross-axis couplings
    v_left_ee = np.array([
        -Lx + AX_M_PER_M * du,         # mostly -X with tiny Δu-dependent tweak
         Ly0 + S_Y * float(u),         # scale u along +Y (dominant)
         Lz  + BZ_M_PER_M * du         # tiny Δu-dependent Z tweak
    ], dtype=float)

    # tiny Δu-dependent rotation of the carriage in the EE frame
    R_corr = Rx(ROLL_RAD_PER_M  * du) @ \
             Ry(PITCH_RAD_PER_M * du) @ \
             Rz(YAW_RAD_PER_M   * du)

    # map into base: first rotate offset inside EE, then send to base
    p_left = p_ee + R_ee @ (R_corr @ v_left_ee)
    R_left = R_ee @ R_corr

    return p_left, R_left

def T_be_from_left_carriage(pose6, u):
    """
    Homogeneous transform base -> modified EE (left_carriage),
    including the u-dependent corrections above.
    """
    p_left, R_left = left_carriage_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R_left
    T[:3,  3] = p_left
    return T




def project_points_cv(P_cam, K, D):
    P = P_cam.reshape(-1,1,3).astype(np.float64)
    rvec = np.zeros((3,1)); tvec = np.zeros((3,1))
    uv, _ = cv2.projectPoints(P, rvec, tvec, K, D)
    return uv.reshape(-1,2)

# ------------------- Fixed transforms from URDF -------------------
# link_6 -> camera_color_optical
T_mount     = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.012, 0.0, 0.0))
T_cam_joint = T_from_rpy_xyz((0.0, 0.3490658503988659, 0.0),
                             (0.02927207801, 0.0, 0.03824951197))
T_link      = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.01085, 0.009, 0.021))
T_color     = np.eye(4, dtype=float)
T_optical   = T_from_rpy_xyz((-math.pi/2, 0.0, -math.pi/2), (0.0, 0.0, 0.0))
T_l6_opt    = T_mount @ T_cam_joint @ T_link @ T_color @ T_optical

# stock EE -> link_6 (inverse of ee_gripper +X 0.156062)
T_E0_l6     = T_from_rpy_xyz((0.0, 0.0, 0.0), (-0.156062, 0.0, 0.0))

# ------------------- EE-frame model points (5) -------------------
P_EE = np.array([
    [ 0.0 , 0.0,  0.0 ],
    [ +DX , 0.0, +DZ ],
    [ +DX , 0.0, -DZ ],
    [ -DX , 0.0, -DZ ],
    [ -DX , 0.0, +DZ ],
], dtype=np.float64)

# ------------------- Gripper sweep plan -------------------
TARGETS = [0.040, 0.035, 0.030, 0.025, 0.020, 0.025, 0.030, 0.035, 0.040]  # meters
GOAL_TIME_S = 2.0    # seconds per segment (smoothness)
DWELL_S     = 2.0    # hold at each target
REACHED_TOL = 0.0006 # meters tolerance for considering "reached"

def main():
    # ---- Robot init ----
    print("Initializing robot driver...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        "192.168.1.99",
        False
    )
    driver.set_all_modes(Mode.position)
    try:
        driver.set_arm_positions(np.array([0,0,0,0,0,0], dtype=float), 2.0, True)
    except Exception:
        pass
    driver.set_gripper_position(TARGETS[0], goal_time=1.0, blocking=True)
    time.sleep(0.2)

    # ---- Camera init ----
    K=None; D=None; pipe=None; cap=None
    if RS_OK:
        pipe = rs.pipeline()
        cfg  = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        prof = pipe.start(cfg)
        color_stream = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
        coeffs = list(intr.coeffs)
        if len(coeffs) < 5: coeffs += [0.0]*(5-len(coeffs))
        K = np.array([[fx,0.0,cx],[0.0,fy,cy],[0.0,0.0,1.0]], dtype=np.float64)
        D = np.array(coeffs[:5], dtype=np.float64).reshape(-1,1)
        for _ in range(20): pipe.wait_for_frames()
        print(f"[INFO] RealSense intrinsics fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    else:
        print("[WARN] pyrealsense2 not found. Using webcam; replace K,D with your calibration!")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30)
        K = np.array([[600.0,0.0,320.0],[0.0,600.0,240.0],[0.0,0.0,1.0]], dtype=np.float64)
        D = np.zeros((5,1), dtype=np.float64)

    # ---- Compute base->camera optical ONCE (arm joints fixed) ----
    pose6 = driver.get_cartesian_positions()
    T_bE0   = pose6_to_T_bE0(pose6)
    T_b_l6  = T_bE0 @ T_E0_l6
    T_b_opt = T_b_l6 @ T_l6_opt
    T_opt_b = invert_T(T_b_opt)  # useful for any back-projection if needed

    print("[INFO] Live corrected overlay (blue). Press 'q' to quit.")
    cv2.namedWindow("EE corrected overlay", cv2.WINDOW_NORMAL)

    # ---- Sweep state machine ----
    idx = 0
    in_motion = False
    dwell_until = 0.0

    # Command the first target (we already set it blocking=True above)
    in_motion = False
    dwell_until = time.time() + DWELL_S

    while True:
        # Frame
        if RS_OK:
            frames = pipe.wait_for_frames()
            color = frames.get_color_frame()
            if not color: continue
            img = np.asanyarray(color.get_data())
        else:
            ok, img = cap.read()
            if not ok: continue

        # Read current gripper opening and cartesian
        u     = driver.get_gripper_position()
        pose6 = driver.get_cartesian_positions()

        # Nominal base->modified EE for current u
        T_b_ee_nom = T_be_from_left_carriage(pose6, u)

        # Apply end correction
        T_b_ee_out = T_b_ee_nom @ DeltaT

        # Project 5 points
        P_base = (T_b_ee_out @ np.hstack([P_EE, np.ones((5,1))]).T).T[:, :3]
        P_opt  = (T_opt_b @ np.hstack([P_base, np.ones((5,1))]).T).T[:, :3]  # camera optical
        uv     = project_points_cv(P_opt, K, D)

        # Draw tiny blue crosshairs
        H,W = img.shape[:2]
        for (u_px, v_px) in uv:
            u_i, v_i = int(round(u_px)), int(round(v_px))
            if 0 <= u_i < W and 0 <= v_i < H:
                cv2.drawMarker(img, (u_i, v_i), (255,0,0),
                               markerType=cv2.MARKER_CROSS, markerSize=MARKER_SIZE,
                               thickness=MARKER_THICK, line_type=cv2.LINE_AA)

        # Text status (minimal)
        cv2.putText(img, f"u={u:.5f} m  target={TARGETS[idx]:.5f}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

        cv2.imshow("EE corrected overlay", img)
        if (cv2.waitKey(1) & 0xFF) == 'q':
            break

        # --- Update sweep state ---
        now = time.time()
        if not in_motion:
            # Dwell period at current target
            if now >= dwell_until:
                # Move to next target if available
                if idx + 1 < len(TARGETS):
                    idx += 1
                    driver.set_gripper_position(TARGETS[idx], goal_time=GOAL_TIME_S, blocking=False)
                    in_motion = True
                else:
                    # Finished sweep; keep overlay running
                    pass
        else:
            # Check if reached target
            if abs(float(u) - TARGETS[idx]) <= REACHED_TOL:
                in_motion = False
                dwell_until = now + DWELL_S

    # Cleanup
    if RS_OK:
        pipe.stop()
    else:
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
