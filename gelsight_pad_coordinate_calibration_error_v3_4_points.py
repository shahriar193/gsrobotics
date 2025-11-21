#!/usr/bin/env python3
# cam_ee_calibrate_reprojection_sweep.py
# For each gripper opening u in a sweep:
#   - move gripper to u
#   - click 4 image points (corners: +dx+dz, +dx-dz, -dx-dz, -dx+dz)
#   - solve PnP on 4 corners -> T_cam_ee
#   - compose T_b_ee_corr = T_b_cam @ T_cam_ee  (NO inverse!)
#   - compute ΔT = inv(T_b_ee_nom) @ T_b_ee_corr
#   - compute RMS reprojection error before/after (corners)
#   - save comparison image and print matrices
#
# Fixed: T_b_ee_corr = T_b_cam @ T_cam_ee  (NO inverse!)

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

# ------------------- Given geometry (meters, EE frame) -------------------
DX = 0.02525 / 2.0
DZ = 0.02075 / 2.0
DY = 0.00116894  # your measured offset (positive); corners at y = -DY

# ------------------- Left-carriage model params (meters) -------------------
Lx  = 0.06950 - 0.083
Ly0 = 0.02300 - 0.0199
Lz  = 0.0

# Static global correction from previous calibration (already applied to nominal)
# DeltaT_corr = np.array([
#     [ 0.99947, -0.03204,  0.00503,  0.00605],
#     [ 0.03197,  0.99940,  0.01313,  0.00126],
#     [-0.00544, -0.01296,  0.99990, -0.00353],
#     [ 0.     ,  0.     ,  0.     ,  1.     ],
# ], dtype=float)

DeltaT_corr = np.array([
    [ 0.999582, -0.028879, -0.001583,  0.002955],
    [ 0.028909,  0.999303,  0.023615,  0.00007 ],
    [ 0.0009,   -0.023651,  0.99972,  -0.002194],
    [ 0.,        0.,        0.,        1.      ],
], dtype=float)

# DeltaT_corr = np.array([
#     [ 0.999738, -0.018292,  0.013758,  0.003088],
#     [ 0.018092,  0.999731,  0.014543,  0.001458],
#     [-0.014020, -0.014290,  0.999800, -0.002141],
#     [ 0.      ,  0.      ,  0.      ,  1.      ],
# ], dtype=float)

# DeltaT_corr = np.array(
# [
#     [ 1., -0., -0.,  0.],
#     [ 0.,  1.,  0.,  0. ],
#     [ 0.,   -0.,  1.,  -0.],
#     [ 0.,        0.,        0.,        1.      ],
# ], dtype=float)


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

def rpy_to_quat(roll, pitch, yaw):
    cr2 = math.cos(roll*0.5); sr2 = math.sin(roll*0.5)
    cp2 = math.cos(pitch*0.5); sp2 = math.sin(pitch*0.5)
    cy2 = math.cos(yaw*0.5);   sy2 = math.sin(yaw*0.5)
    w = cr2*cp2*cy2 + sr2*sp2*sy2
    x = sr2*cp2*cy2 - cr2*sp2*sy2
    y = cr2*sp2*cy2 + sr2*cp2*sy2
    z = cr2*cp2*sy2 - sr2*cp2*cy2
    return np.array([x,y,z,w], dtype=float)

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

def left_carriage_from_pose6_and_u(pose6, u):
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x,y,z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)
    v_left_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
    p_left = p_ee + R_ee @ v_left_ee
    q_left = rpy_to_quat(rx, ry, rz)
    return p_left, q_left, R_ee

def T_be_from_left_carriage(pose6, u):
    p_left, _, R_ee = left_carriage_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R_ee
    T[:3, 3] = p_left
    return T

def project_points_cv(P_cam, K, D):
    P = P_cam.reshape(-1,1,3).astype(np.float64)
    rvec = np.zeros((3,1)); tvec = np.zeros((3,1))
    uv, _ = cv2.projectPoints(P, rvec, tvec, K, D)
    return uv.reshape(-1,2)

def mat_to_quat(T):
    R = T[:3,:3].astype(np.float64)
    tr = R[0,0]+R[1,1]+R[2,2]
    if tr > 0:
        S  = math.sqrt(tr+1.0)*2.0
        qw = 0.25*S
        qx = (R[2,1]-R[1,2])/S
        qy = (R[0,2]-R[2,0])/S
        qz = (R[1,0]-R[0,1])/S
    else:
        if R[0,0] > R[1,1] and R[0,0] > R[2,2]:
            S  = math.sqrt(1.0+R[0,0]-R[1,1]-R[2,2])*2.0
            qw = (R[2,1]-R[1,2])/S
            qx = 0.25*S
            qy = (R[0,1]+R[1,0])/S
            qz = (R[0,2]+R[2,0])/S
        elif R[1,1] > R[2,2]:
            S  = math.sqrt(1.0+R[1,1]-R[0,0]-R[2,2])*2.0
            qw = (R[0,2]-R[2,0])/S
            qx = (R[0,1]+R[1,0])/S
            qy = 0.25*S
            qz = (R[1,2]+R[2,1])/S
        else:
            S  = math.sqrt(1.0+R[2,2]-R[0,0]-R[1,1])*2.0
            qw = (R[1,0]-R[0,1])/S
            qx = (R[0,2]+R[2,0])/S
            qy = (R[1,2]+R[2,1])/S
            qz = 0.25*S
    return np.array([qx,qy,qz,qw], dtype=float)

# ------------------- Fixed transforms from URDF -------------------
# link_6 -> camera_color_optical
T_mount     = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.012, 0.0, 0.0))
T_cam_joint = T_from_rpy_xyz((0.0, 0.3490658503988659, 0.0),
                             (0.02927207801, 0.0, 0.03824951197))
T_link      = T_from_rpy_xyz((0.0, 0.0, 0.0), (0.01085, 0.009, 0.021))
T_color     = np.eye(4, dtype=float)
T_optical   = T_from_rpy_xyz((-math.pi/2, 0.0, -math.pi/2), (0.0, 0.0, 0.0))
T_l6_opt    = T_mount @ T_cam_joint @ T_link @ T_color @ T_optical

# stock EE -> link_6  (inverse of ee_gripper +X 0.156062)
T_E0_l6     = T_from_rpy_xyz((0.0, 0.0, 0.0), (-0.156062, 0.0, 0.0))

# ------------------- EE-frame 3D model points (center + 4 corners) -------------------
# Center is EE origin; corners lie in a plane (y=0) around it.
P_EE = np.array([
    [ 0.0 ,  0.0 ,  0.0 ],   # center (EE origin)
    [ +DX , DY , +DZ ],     # corner 1
    [ +DX , DY , -DZ ],     # corner 2
    [ -DX , DY , -DZ ],     # corner 3
    [ -DX , DY , +DZ ],     # corner 4
], dtype=np.float64)

# Subset used for PnP: only 4 corners (planar)
P_EE_PNP = P_EE[1:, :]   # shape (4,3)

# ------------------- Click collector -------------------
class ClickCollector:
    def __init__(self, need=4):
        self.need = need
        self.clicks = []
        self.ready = False
    def cb(self, event, x, y, flags, param):
        if self.ready: 
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((float(x), float(y)))
            if len(self.clicks) >= self.need:
                self.ready = True

# ------------------- PnP wrappers -------------------
def reproj_rms_for_pose(T_cam_ee, K, D, clicked):
    # Project EE corners using this camera<-EE pose and compute RMS px error vs clicks
    R = T_cam_ee[:3,:3]
    t = T_cam_ee[:3,3].reshape(3,1)
    obj  = P_EE_PNP.reshape(-1,1,3).astype(np.float64)  # 4 corners
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    uv, _ = cv2.projectPoints(obj, rvec, t, K, D)
    uv = uv.reshape(-1,2)
    err = uv - clicked
    return math.sqrt(np.mean(np.sum(err*err, axis=1)))

def solve_pnp_best(K, D, clicked):
    """
    Planar 4-corner version:
    - Try IPPE_SQUARE or IPPE with solvePnPGeneric if available
    - Fall back to EPNP (no >=6-point DLT restriction)
    Returns 4x4 T_cam_ee with positive Z and lowest RMS.
    """
    obj = P_EE_PNP.astype(np.float64).reshape(-1,1,3)
    img = clicked.astype(np.float64).reshape(-1,1,2)

    has_generic = hasattr(cv2, "solvePnPGeneric")
    has_ippe = hasattr(cv2, "SOLVEPNP_IPPE")
    has_ippe_square = hasattr(cv2, "SOLVEPNP_IPPE_SQUARE")

    candidates = []

    # Prefer generic IPPE/IPPE_SQUARE for planar quadrilateral
    if has_generic and (has_ippe or has_ippe_square):
        flag = cv2.SOLVEPNP_IPPE_SQUARE if has_ippe_square and abs(DX - DZ) < 1e-12 else cv2.SOLVEPNP_IPPE
        ret = cv2.solvePnPGeneric(obj, img, K, D, flags=flag, useExtrinsicGuess=False)
        rvecs = ret[1] if isinstance(ret, tuple) and len(ret) > 1 else []
        tvecs = ret[2] if isinstance(ret, tuple) and len(ret) > 2 else []
        for rv, tv in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(rv)
            T = np.eye(4, dtype=float)
            T[:3,:3] = R
            T[:3, 3] = tv.reshape(3)
            candidates.append(T)

    # Fallback: EPNP (works with 4+ points)
    if not candidates:
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                raise RuntimeError("solvePnP EPNP failed.")
            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4, dtype=float)
            T[:3,:3] = R
            T[:3, 3] = tvec.reshape(3)
            candidates.append(T)
        except cv2.error as e:
            raise RuntimeError(f"solvePnP (EPNP) failed: {e}")

    # Choose candidate with all Z>0 and minimal RMS (corners vs clicked)
    best = None; best_rms = 1e9
    obj_h = np.hstack([P_EE_PNP, np.ones((4,1))]).T  # 4x4
    clicked_2d = clicked.reshape(-1,2)

    for T in candidates:
        Pc = (T @ obj_h).T[:,:3]
        if np.all(Pc[:,2] > 0.0):  # cheirality
            rms = reproj_rms_for_pose(T, K, D, clicked_2d)
            if rms < best_rms:
                best, best_rms = T, rms

    if best is None:
        for T in candidates:
            rms = reproj_rms_for_pose(T, K, D, clicked_2d)
            if rms < best_rms:
                best, best_rms = T, rms

    return best, best_rms

# ------------------- Main -------------------
def main():
    # Robot init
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

    # Camera init
    K=None; D=None; pipe=None; cap=None
    if RS_OK:
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
        prof = pipe.start(cfg)
        color_stream = prof.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy
        coeffs = list(intr.coeffs)
        if len(coeffs) < 5: coeffs += [0.0]*(5-len(coeffs))
        K = np.array([[fx,0.0,cx],[0.0,fy,cy],[0.0,0.0,1.0]], dtype=np.float64)
        D = np.array(coeffs[:5], dtype=np.float64).reshape(-1,1)
        for _ in range(20):
            pipe.wait_for_frames()
        print(f"[INFO] RealSense intrinsics fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    else:
        print("[WARN] pyrealsense2 not found. Using webcam. Replace K,D with your calibration!")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30)
        K = np.array([[600.0,0.0,320.0],[0.0,600.0,240.0],[0.0,0.0,1.0]], dtype=np.float64)
        D = np.zeros((5,1), dtype=np.float64)

    # Gripper openings to test
    openings = [0.042, 0.040, 0.038, 0.036, 0.034, 0.032, 0.030, 0.028, 0.026]

    results = []
    aborted = False

    np.set_printoptions(precision=6, suppress=True)

    for u_target in openings:
        print("\n============================================")
        print(f"[INFO] Gripper opening u = {u_target:.3f} m")
        print("============================================")

        # Move gripper to this opening
        driver.set_gripper_position(u_target, goal_time=2.0, blocking=True)
        time.sleep(0.5)

        # Live clicking (no overlay) – corners only
        clicker = ClickCollector(need=4)
        win = f"u={u_target:.3f} | Click 4 corners: +DX+DZ, +DX-DZ, -DX-DZ, -DX+DZ"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, clicker.cb)
        print("[INFO] Click the 4 corner points in order. Press 'q' to abort.")
        latest_img = None

        while not clicker.ready:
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
            latest_img = img.copy()
            cv2.imshow(win, img)
            key = (cv2.waitKey(1) & 0xFF)
            if key == ord('q'):
                aborted = True
                break

        cv2.destroyWindow(win)

        if aborted:
            print("[INFO] Aborted by user.")
            break

        clicked = np.array(clicker.clicks, dtype=np.float64)  # (4,2)
        if clicked.shape[0] != 4:
            print(f"[WARN] Expected 4 clicks, got {clicked.shape[0]}. Skipping u={u_target:.3f}")
            continue

        # Build base->camera optical from current pose (joints assumed same, only gripper changed)
        pose6 = driver.get_cartesian_positions()
        u     = driver.get_gripper_position()

        T_bE0   = pose6_to_T_bE0(pose6)
        T_b_l6  = T_bE0 @ T_E0_l6
        T_b_opt = T_b_l6 @ T_l6_opt
        T_opt_b = invert_T(T_b_opt)

        # Nominal base->modified EE for this u, including global correction
        T_b_ee_nom = T_be_from_left_carriage(pose6, u)
        T_b_ee_nom = T_b_ee_nom @ DeltaT_corr

        # Comparison image (green=model corners, red=clicked corners)
        P_base_nom = (T_b_ee_nom @ np.hstack([P_EE_PNP, np.ones((4,1))]).T).T[:, :3]
        P_opt_nom  = (T_opt_b    @ np.hstack([P_base_nom, np.ones((4,1))]).T).T[:, :3]
        uv_nom     = project_points_cv(P_opt_nom, K, D)

        cmp_img = latest_img.copy() if latest_img is not None else np.zeros((480,640,3), np.uint8)
        H,W = cmp_img.shape[:2]
        for (u_g, v_g) in uv_nom:
            ug, vg = int(round(u_g)), int(round(v_g))
            if 0 <= ug < W and 0 <= vg < H:
                cv2.drawMarker(cmp_img, (ug,vg), (0,255,0),
                               markerType=cv2.MARKER_CROSS, markerSize=7, thickness=1, line_type=cv2.LINE_AA)
        for (u_r, v_r) in clicked:
            ur, vr = int(round(u_r)), int(round(v_r))
            if 0 <= ur < W and 0 <= vr < H:
                cv2.drawMarker(cmp_img, (ur,vr), (0,0,255),
                               markerType=cv2.MARKER_TILTED_CROSS, markerSize=9, thickness=1, line_type=cv2.LINE_AA)
        fname_cmp = f"comparison_u_{int(round(u_target*1000))}mm.png"
        cv2.imwrite(fname_cmp, cmp_img)
        print(f"[INFO] Saved comparison image: {fname_cmp}")

        # ---------- PnP: find camera<-EE from corners ----------
        T_cam_ee, rms_chosen = solve_pnp_best(K, D, clicked)
        print(f"[INFO] PnP RMS (chosen, corners) = {rms_chosen:.3f} px")

        # ---------- Compose corrected base<-EE (NO inverse here!) ----------
        T_b_cam     = T_b_opt
        T_b_ee_corr = T_b_cam @ T_cam_ee

        # ---------- End correction ΔT so that: T_b_ee_out = T_b_ee_nom * ΔT ----------
        DeltaT = invert_T(T_b_ee_nom) @ T_b_ee_corr

        dt = DeltaT[:3,3]
        q  = mat_to_quat(DeltaT)

        print("\n=== ΔT for this u (append on right): T_b_ee_out = T_b_ee_nom * ΔT ===")
        print(DeltaT)
        print(f"translation (m):        [{dt[0]:.6f}, {dt[1]:.6f}, {dt[2]:.6f}]")
        print(f"quaternion (x,y,z,w):   [{q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f}]")

        # RMS before/after for this u (corners only)
        def reproj_rms_with_delta(T_b_ee_nom_local, T_opt_b_local, Delta):
            P_base = ((T_b_ee_nom_local @ Delta) @ np.hstack([P_EE_PNP, np.ones((4,1))]).T).T[:, :3]
            P_opt  = (T_opt_b_local @ np.hstack([P_base, np.ones((4,1))]).T).T[:, :3]
            uv     = project_points_cv(P_opt, K, D)
            err    = uv - clicked
            return math.sqrt(np.mean(np.sum(err*err, axis=1)))

        rms_nom  = reproj_rms_with_delta(T_b_ee_nom, T_opt_b, np.eye(4, dtype=float))
        rms_corr = reproj_rms_with_delta(T_b_ee_nom, T_opt_b, DeltaT)
        print(f"RMS reprojection error (px): nominal={rms_nom:.3f}  corrected={rms_corr:.3f}")

        results.append({
            "u": u_target,
            "DeltaT": DeltaT.copy(),
            "rms_nom": rms_nom,
            "rms_corr": rms_corr,
        })

    # Cleanup
    if RS_OK and pipe:
        pipe.stop()
    if cap:
        cap.release()
    cv2.destroyAllWindows()

    # ---------- Summary ----------
    print("\n\n====== Summary over gripper openings ======")
    for r in results:
        u = r["u"]
        DeltaT = r["DeltaT"]
        dt = DeltaT[:3,3]
        q  = mat_to_quat(DeltaT)
        print("--------------------------------------------")
        print(f"u = {u:.3f} m")
        print("ΔT =")
        print(DeltaT)
        print(f"  translation (m):      [{dt[0]:.6f}, {dt[1]:.6f}, {dt[2]:.6f}]")
        print(f"  quaternion (x,y,z,w): [{q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f}]")
        print(f"  RMS (nominal, corr):  ({r['rms_nom']:.3f}, {r['rms_corr']:.3f}) px")

if __name__ == "__main__":
    main()
