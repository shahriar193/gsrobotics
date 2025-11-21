#!/usr/bin/env python3
# project_left_carriage_points_live.py
# Overlay 5 points (center + 4 EE-frame offsets) onto live camera color image.
# No ROS. Uses your trossen_arm driver + pyrealsense2 (preferred) or OpenCV webcam fallback.
#
# Procedure:
# 1) Move arm to zeros; set gripper opening (as you requested).
# 2) Read pose6 (base->stock EE) and u (gripper).
# 3) Compute T_be (base->modified EE = left_carriage) using your calibration offsets.
# 4) Build 4 points around the center in the MODIFIED EE frame by [±dx, 0, ±dz].
# 5) Compute T_bopt (base->camera_color_optical) from URDF fixed joints with link_6.
#    Use:  T_bopt = T_bE0 * T_E0_l6 * T_l6_opt
# 6) Transform base points to optical frame and project to pixels with intrinsics; draw.

import math
import time
import numpy as np
import cv2

# ---- Try RealSense first; if unavailable, we fallback to webcam (needs K,D from a file) ----
try:
    import pyrealsense2 as rs
    RS_OK = True
except Exception:
    RS_OK = False

import trossen_arm
from trossen_arm import Mode


# ---- marker style (pixels) ----
MARKER_BASE_PX = 5     # tiny crosshair size (end-to-end)
MARKER_THICK   = 1     # hairline thickness
SCALE_WITH_DEPTH = True
DEPTH_REF_M = 0.20     # reference distance for apparent size (meters)
MIN_PX = 3             # clamp small
MAX_PX = 7             # clamp small


# ===================== USER INPUT: Offsets in MODIFIED EE frame =====================
# dx = 0.02525/2, dz = 0.02075/2 (meters), given by you
DX = 0.02525 / 2.0
DZ = 0.02075 / 2.0
DY = 0.00116894  # small positive, corners sit at y = -DY

# ===================== Your left-carriage calibration constants =====================
# From your previous script (keep consistent with your hardware/tool frame)
Lx  = 0.06950 - 0.083    # [m] along -X_ee from EE origin to carriage line
Ly0 = 0.02300 - 0.0199   # [m] baseline Y_ee offset when u=0
Lz  = 0.0                # [m] baseline Z_ee offset (appears ~0)

# ===================== Math helpers =====================
def rpy_to_rotmat(roll, pitch, yaw):
    """Rz(yaw) * Ry(pitch) * Rx(roll)"""
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)
    Rz = np.array([[ cy, -sy, 0.0],
                   [ sy,  cy, 0.0],
                   [0.0, 0.0, 1.0]])
    Ry = np.array([[ cp, 0.0,  sp],
                   [0.0, 1.0, 0.0],
                   [-sp, 0.0,  cp]])
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0,  cr, -sr],
                   [0.0,  sr,  cr]])
    return Rz @ Ry @ Rx

def rpy_to_quat(roll, pitch, yaw):
    cr2 = math.cos(roll  * 0.5); sr2 = math.sin(roll  * 0.5)
    cp2 = math.cos(pitch * 0.5); sp2 = math.sin(pitch * 0.5)
    cy2 = math.cos(yaw   * 0.5); sy2 = math.sin(yaw   * 0.5)
    w = cr2*cp2*cy2 + sr2*sp2*sy2
    x = sr2*cp2*cy2 - cr2*sp2*sy2
    y = cr2*sp2*cy2 + sr2*cp2*sy2
    z = cr2*cp2*sy2 - sr2*sp2*cy2
    return (x, y, z, w)

def T_from_rpy_xyz(rpy, xyz):
    R = rpy_to_rotmat(*rpy)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R
    T[:3, 3] = np.array(xyz, dtype=float)
    return T

def invert_T(T):
    R = T[:3,:3]; t = T[:3,3]
    Ti = np.eye(4, dtype=float)
    Ti[:3,:3] = R.T
    Ti[:3,3]  = -R.T @ t
    return Ti

def pose6_to_T_bE0(pose6):
    """T_bE0 from pose6 = [x,y,z, rx,ry,rz] (meters, radians) for the STOCK EE origin."""
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    R_ee = rpy_to_rotmat(rx, ry, rz)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R_ee
    T[:3, 3] = np.array([x, y, z], dtype=float)
    return T

def left_carriage_from_pose6_and_u(pose6, u):
    """
    pose6: [x,y,z, rx,ry,rz] in base frame (meters, radians)
    u    : gripper opening [m]
    returns: (p_left, q_left, R_ee)
    """
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x, y, z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)
    q_ee = rpy_to_quat(rx, ry, rz)

    # Left carriage offset in EE frame
    v_left_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)

    # Transform to base frame
    p_left = p_ee + R_ee @ v_left_ee
    q_left = q_ee  # carriage orientation follows EE orientation
    return p_left, q_left, R_ee

def T_be_from_left_carriage(pose6, u):
    """Return T_be (base -> MODIFIED EE = left_carriage)"""
    p_left, _, R_ee = left_carriage_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R_ee
    T[:3, 3] = p_left
    return T

# ===================== URDF-fixed transforms (link_6 -> color optical) =====================
# These come from your URDF:
# camera_mount_joint: origin xyz="0.012 0 0" rpy="0 0 0"
T_mount = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.012, 0.0, 0.0))
# camera_joint: rpy="0 0.3490658503988659 0" (20 deg about Y), xyz="0.02927207801 0 0.03824951197"
T_cam_joint = T_from_rpy_xyz((0.0, 0.3490658503988659, 0.0),
                             (0.02927207801, 0.0, 0.03824951197))
# camera_link_joint: xyz="0.01085 0.009 0.021", rpy="0 0 0"
T_link = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.01085, 0.009, 0.021))
# camera_color_joint: identity
T_color = np.eye(4, dtype=float)
# camera_color_optical_joint: rpy="-pi/2 0 -pi/2", xyz="0 0 0"
T_optical = T_from_rpy_xyz((-math.pi/2, 0.0, -math.pi/2), (0.0, 0.0, 0.0))

# link_6 -> camera_color_optical
T_l6_opt = T_mount @ T_cam_joint @ T_link @ T_color @ T_optical

# stock EE (E0) -> link_6 is -0.156062 along +X of E0 (inverse of ee_gripper xyz)
T_E0_l6 = T_from_rpy_xyz((0.0, 0.0, 0.0), (-0.156062, 0.0, 0.0))

# ===================== Projection helpers =====================
def project_points_cv(P_cam, K, D):
    """
    P_cam: Nx3 points in camera (optical) frame
    K: 3x3 intrinsics
    D: distortion vector (OpenCV format)
    returns: Nx2 pixel coordinates
    """
    P = P_cam.reshape(-1, 1, 3).astype(np.float64)
    rvec = np.zeros((3,1), dtype=np.float64)
    tvec = np.zeros((3,1), dtype=np.float64)
    uv, _ = cv2.projectPoints(P, rvec, tvec, K, D)
    return uv.reshape(-1,2)

# ===================== Main =====================
def main():
    # ---- Initialize robot driver and set pose ----
    print("Initializing robot driver...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        "192.168.1.99",
        False
    )
    driver.set_all_modes(Mode.position)

    # Move to zeros and set gripper (as requested)
    try:
        driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 2.0, True)
    except Exception:
        pass
    driver.set_gripper_position(0.040, goal_time=2.0, blocking=True)

    # Read once (we’ll refresh inside the loop)
    pose6 = driver.get_cartesian_positions()
    u     = driver.get_gripper_position()

    # ---- Camera setup ----
    K = None; D = None
    cap = None
    pipe = None
    align = None

    if RS_OK:
        print("[INFO] Starting RealSense color stream...")
        pipe = rs.pipeline()
        cfg = rs.config()
        # D405 typically supports 640x480 color at 15 fps; adjust if needed
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        profile = pipe.start(cfg)

        # Intrinsics
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
        # Map RS coeffs to OpenCV vector (k1,k2,p1,p2,k3[,k4,k5,k6])
        # RealSense gives up to 5 (or more) coeffs; pad to length OpenCV expects
        coeffs = list(intr.coeffs)
        if len(coeffs) < 5:
            coeffs += [0.0] * (5 - len(coeffs))
        D = np.array(coeffs[:5], dtype=np.float64).reshape(-1,1)
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        print(f"[INFO] Color intrinsics: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}, D={coeffs[:5]}")
        # Warmup frames
        for _ in range(20):
            pipe.wait_for_frames()
    else:
        print("[WARN] pyrealsense2 not available. Falling back to webcam on /dev/video0.")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # You MUST supply your calibrated K, D here for accurate projection:
        # TODO: Replace with your actual calibration
        fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.zeros((5,1), dtype=np.float64)

    print("[INFO] Press 'q' to quit.")
    last_print = 0.0
    while True:
        # ---- Get a frame ----
        if RS_OK:
            frames = pipe.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                continue
            img = np.asanyarray(color.get_data())
        else:
            ok, img = cap.read()
            if not ok:
                continue

        H, W = img.shape[:2]

        # ---- Read current robot state ----
        pose6 = driver.get_cartesian_positions()
        u     = driver.get_gripper_position()

        # base->stock EE (E0)
        T_bE0 = pose6_to_T_bE0(pose6)
        # base->modified EE (left_carriage)
        T_be  = T_be_from_left_carriage(pose6, u)

        # ---- Build 5 points in base frame ----
        # center at left_carriage:
        p_c, _, R_e = left_carriage_from_pose6_and_u(pose6, u)  # R_e is orientation of modified EE
        # 4 corners in MODIFIED EE frame, then to base: p_i = p_c + R_e @ [±DX, 0, ±DZ]
        # offsets_e = np.array([[ +DX, 0.0, +DZ],
        #                       [ +DX, 0.0, -DZ],
        #                       [ -DX, 0.0, -DZ],
        #                       [ -DX, 0.0, +DZ]], dtype=np.float64)
        offsets_e = np.array([
            [ +DX , DY  , +DZ ],    # corner 1
            [ +DX , DY  , -DZ ],    # corner 2
            [ -DX , DY  , -DZ ],    # corner 3
            [ -DX , DY  , +DZ ],    # corner 4
        ], dtype=np.float64)
        P_base = [p_c] + [p_c + R_e @ off for off in offsets_e]  # list of 5, each 3D

        # ---- Compute base->optical (fixed kinematics at zero joints) ----
        # base->link6 = base->E0 * E0->link6
        T_b_l6 = T_bE0 @ T_E0_l6
        # base->opt = base->link6 * link6->opt
        T_b_opt = T_b_l6 @ T_l6_opt
        T_opt_b = invert_T(T_b_opt)

        # ---- Transform points to optical frame and project ----
        P_opt = []
        for p in P_base:
            p_h = np.append(p, 1.0)
            p_opt_h = T_opt_b @ p_h
            P_opt.append(p_opt_h[:3])
        P_opt = np.vstack(P_opt)  # Nx3

        # keep only points with z>0
        z = P_opt[:,2]
        valid = z > 1e-3
        P_opt_valid = P_opt[valid]
        idxs = np.nonzero(valid)[0]

        if P_opt_valid.size > 0:
            uv = project_points_cv(P_opt_valid, K, D)
        else:
            uv = np.zeros((0,2), dtype=np.float64)

        # ---- Draw ----
        # ---- Draw (tiny crosshairs) ----
        for j, (k, (u_px, v_px)) in enumerate(zip(idxs, uv)):
            u_i, v_i = int(round(u_px)), int(round(v_px))
            if 0 <= u_i < W and 0 <= v_i < H:
                # depth-aware tiny size (optional)
                if SCALE_WITH_DEPTH:
                    z_m = float(P_opt[k][2])
                    size = MARKER_BASE_PX * (DEPTH_REF_M / max(z_m, 1e-3))
                    size = int(np.clip(round(size), MIN_PX, MAX_PX))
                else:
                    size = MARKER_BASE_PX

                color = (255,255,0) if k == 0 else (0,255,0)  # center vs corners
                cv2.drawMarker(
                    img,
                    (u_i, v_i),
                    color,
                    markerType=cv2.MARKER_CROSS,
                    markerSize=size,
                    thickness=MARKER_THICK,
                    line_type=cv2.LINE_AA
                )
                # ultra-minimal label (optional): comment out if you want zero clutter
                # cv2.putText(img, "C" if k==0 else f"P{k}", (u_i+4, v_i-4),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)


        # Optionally print a sanity line at 1 Hz
        now = time.time()
        if now - last_print > 1.0:
            last_print = now
            pc = p_c
            print(f"[INFO] u={float(u):.5f}  center_base=({pc[0]:.5f},{pc[1]:.5f},{pc[2]:.5f})  "
                  f"T_bopt.t=({T_b_opt[0,3]:.5f},{T_b_opt[1,3]:.5f},{T_b_opt[2,3]:.5f})")

        cv2.imshow("Left-carriage points overlay (color)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # ---- Cleanup ----
    if RS_OK and pipe is not None:
        pipe.stop()
    if not RS_OK and cap is not None:
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
