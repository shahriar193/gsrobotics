#!/usr/bin/env python3
# ee_diag_sweep_nominal_clicks.py
# Diagnostic sweep at fixed base pose:
# - Show NOMINAL (uncorrected) model overlay (green) at each gripper width u_k
# - You click 5 points (center + 4 corners) -> shown in red as you click
# - Save comparison image with residual arrows, run PnP, print diagnostics
# - Save per-width results to CSV + JSON for later analysis

import math, time, json, csv, os
from dataclasses import asdict, dataclass
from typing import List, Dict, Any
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

# ========================== USER SETTINGS ==========================
# Geometry of your 5 model points in the EE frame (meters)
DX = 0.02525 / 2.0
DZ = 0.02075 / 2.0

# Left-carriage model params (meters)
Lx  = 0.06950 - 0.083
Ly0 = 0.02300 - 0.0199
Lz  = 0.0

# Gripper sweep plan (stay at same base pose)
TARGETS   = [0.040, 0.035, 0.030, 0.025, 0.020, 0.025, 0.030, 0.035, 0.040]
GOAL_TIME = 1.5     # seconds for each move
REACHED_TOL = 0.0006  # meters

# Dwell between targets to stabilize camera/robot (sec)
DWELL_AFTER_REACH_S = 1.0

# Output directory
OUT_DIR = "ee_diag_logs"
os.makedirs(OUT_DIR, exist_ok=True)

# On-image visualization sizes
GREEN_MARKER_SIZE = 6
RED_MARKER_SIZE   = 8
ARROW_THICKNESS   = 1

# ========================== MATH HELPERS ==========================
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

def left_carriage_from_pose6_and_u(pose6, u):
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x,y,z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)
    v_left_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
    p_left = p_ee + R_ee @ v_left_ee
    return p_left, R_ee

def T_be_from_left_carriage(pose6, u):
    p_left, R_ee = left_carriage_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R_ee
    T[:3, 3] = p_left
    return T

def project_points_cv(P_cam, K, D):
    P = P_cam.reshape(-1,1,3).astype(np.float64)
    rvec = np.zeros((3,1)); tvec = np.zeros((3,1))
    uv, _ = cv2.projectPoints(P, rvec, tvec, K, D)
    return uv.reshape(-1,2)

def rotmat_to_rpy(R):
    # ZYX convention (yaw, pitch, roll)
    sy = -R[2,0]
    cy = math.sqrt(max(0.0, 1.0 - sy*sy))
    if cy > 1e-9:
        pitch = math.asin(sy)
        roll  = math.atan2(R[2,1], R[2,2])
        yaw   = math.atan2(R[1,0], R[0,0])
    else:
        # Gimbal lock
        pitch = math.asin(sy)
        roll  = math.atan2(-R[1,2], R[1,1])
        yaw   = 0.0
    return roll, pitch, yaw

# ========================== FIXED TRANSFORMS (URDF) ==========================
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

# ========================== MODEL POINTS (EE frame) ==========================
P_EE = np.array([
    [ 0.0 , 0.0,  0.0 ],
    [ +DX , 0.0, +DZ ],
    [ +DX , 0.0, -DZ ],
    [ -DX , 0.0, -DZ ],
    [ -DX , 0.0, +DZ ],
], dtype=np.float64)

# ========================== CLICK HANDLER ==========================
class ClickCollector:
    def __init__(self, need=5):
        self.need = need
        self.clicks = []
        self.ready = False
    def cb(self, event, x, y, flags, param):
        if self.ready: return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((float(x), float(y)))
            if len(self.clicks) >= self.need:
                self.ready = True

# ========================== PnP HELPERS ==========================
def pnp_candidates(K, D, obj_P_EE, img_points):
    """Return list of candidate T_cam_ee from IPPE/IPPE_SQUARE/ITERATIVE."""
    obj = obj_P_EE.astype(np.float64).reshape(-1,1,3)
    img = img_points.astype(np.float64).reshape(-1,1,2)
    cands = []

    has_generic = hasattr(cv2, "solvePnPGeneric")
    has_ippe = hasattr(cv2, "SOLVEPNP_IPPE")
    has_ippe_square = hasattr(cv2, "SOLVEPNP_IPPE_SQUARE")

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
            cands.append(T)

    if not cands:
        flag = cv2.SOLVEPNP_IPPE_SQUARE if has_ippe_square and abs(DX - DZ) < 1e-12 else \
               (cv2.SOLVEPNP_IPPE if has_ippe else cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=flag)
        if not ok and flag != cv2.SOLVEPNP_ITERATIVE:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4, dtype=float)
            T[:3,:3] = R
            T[:3, 3] = tvec.reshape(3)
            cands.append(T)

    return cands

def reproj_rms_for_T(T_cam_ee, K, D, clicked):
    R = T_cam_ee[:3,:3]; t = T_cam_ee[:3,3].reshape(3,1)
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    obj  = P_EE.reshape(-1,1,3).astype(np.float64)
    uv, _ = cv2.projectPoints(obj, rvec, t, K, D)
    uv = uv.reshape(-1,2)
    err = uv - clicked.reshape(-1,2)
    return math.sqrt(np.mean(np.sum(err*err, axis=1))), uv

def choose_best_pnp(K, D, clicked):
    candidates = pnp_candidates(K, D, P_EE, clicked)
    if not candidates:
        raise RuntimeError("PnP failed: no candidates.")
    obj_h = np.hstack([P_EE, np.ones((5,1))]).T  # 4x5
    best = None; best_rms = 1e9; best_uv = None
    for T in candidates:
        Pc = (T @ obj_h).T[:,:3]
        if np.all(Pc[:,2] > 0.0):  # cheirality
            rms, uv = reproj_rms_for_T(T, K, D, clicked)
            if rms < best_rms:
                best, best_rms, best_uv = T, rms, uv
    # If none satisfy cheirality, pick the lowest RMS anyway
    if best is None:
        for T in candidates:
            rms, uv = reproj_rms_for_T(T, K, D, clicked)
            if rms < best_rms:
                best, best_rms, best_uv = T, rms, uv
    return best, best_rms, best_uv

# ========================== DATA STRUCTS ==========================
@dataclass
class WidthResult:
    idx: int
    u_cmd: float
    u_read: float
    pnp_rms_px: float
    cheirality_ok: bool
    deltaT_tx_mm: float
    deltaT_ty_mm: float
    deltaT_tz_mm: float
    deltaT_rpy_deg: List[float]  # [roll,pitch,yaw] in degrees
    rms_nominal_px: float
    rms_pnp_px: float
    rel_from_u0_dy_mm: float
    rel_from_u0_dx_mm: float
    rel_from_u0_dz_mm: float
    rel_from_u0_rpy_deg: List[float]

# ========================== MAIN ==========================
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
        for _ in range(20): pipe.wait_for_frames()  # warm-up
        print(f"[INFO] RealSense intrinsics fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    else:
        print("[WARN] pyrealsense2 not found. Using webcam; replace K,D with your calibration!")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30)
        K = np.array([[600.0,0.0,320.0],[0.0,600.0,240.0],[0.0,0.0,1.0]], dtype=np.float64)
        D = np.zeros((5,1), dtype=np.float64)

    # ---- Compute base->camera optical ONCE (base pose fixed) ----
    pose6 = driver.get_cartesian_positions()
    T_bE0   = pose6_to_T_bE0(pose6)
    T_b_l6  = T_bE0 @ T_E0_l6
    T_b_opt = T_b_l6 @ T_l6_opt
    T_opt_b = invert_T(T_b_opt)

    # ---- Prep UI ----
    win = "Click 5 points (showing NOMINAL model in green). Click order: center, +dx+dz, +dx-dz, -dx-dz, -dx+dz"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # ---- Logs ----
    csv_path = os.path.join(OUT_DIR, "diag_log.csv")
    json_path= os.path.join(OUT_DIR, "diag_dump.json")
    results: List[WidthResult] = []
    bundle: Dict[str, Any] = {"targets": TARGETS, "widths": []}

    # For relative motion vs u0
    T_cam_ee_u0 = None
    u0_value    = None

    # Ensure we start at the first target
    driver.set_gripper_position(TARGETS[0], goal_time=1.0, blocking=True)
    time.sleep(DWELL_AFTER_REACH_S)

    for idx, u_cmd in enumerate(TARGETS):
        # Move to target
        if idx > 0:
            driver.set_gripper_position(u_cmd, goal_time=GOAL_TIME, blocking=False)
            # Wait until reached
            t0 = time.time()
            while True:
                u_read = float(driver.get_gripper_position())
                if abs(u_read - u_cmd) <= REACHED_TOL:
                    break
                if time.time() - t0 > 10.0:
                    print(f"[WARN] Timeout reaching target u={u_cmd:.5f}. Proceeding anyway.")
                    break
                time.sleep(0.02)
            time.sleep(DWELL_AFTER_REACH_S)

        # Show image + nominal overlay; collect 5 clicks
        clicker = ClickCollector(need=5)
        cv2.setMouseCallback(win, clicker.cb)

        latest_img = None
        print(f"\n=== Width {idx+1}/{len(TARGETS)} : u_cmd={u_cmd:.5f} m ===")
        while not clicker.ready:
            if RS_OK:
                frames = pipe.wait_for_frames()
                color = frames.get_color_frame()
                if not color: continue
                img = np.asanyarray(color.get_data())
            else:
                ok, img = cap.read()
                if not ok: continue
            latest_img = img.copy()

            # Draw NOMINAL model (green)
            u_read = float(driver.get_gripper_position())
            pose6  = driver.get_cartesian_positions()
            T_b_ee_nom = T_be_from_left_carriage(pose6, u_read)
            P_base = (T_b_ee_nom @ np.hstack([P_EE, np.ones((5,1))]).T).T[:, :3]
            P_opt  = (T_opt_b    @ np.hstack([P_base, np.ones((5,1))]).T).T[:, :3]
            uv_nom = project_points_cv(P_opt, K, D)

            vis = latest_img.copy()
            H,W = vis.shape[:2]
            for (uu,vv) in uv_nom:
                xg, yg = int(round(uu)), int(round(vv))
                if 0 <= xg < W and 0 <= yg < H:
                    cv2.drawMarker(vis, (xg,yg), (0,255,0),
                                   markerType=cv2.MARKER_CROSS, markerSize=GREEN_MARKER_SIZE,
                                   thickness=1, line_type=cv2.LINE_AA)

            # Draw clicked so far (red)
            for (ur, vr) in clicker.clicks:
                xr, yr = int(round(ur)), int(round(vr))
                if 0 <= xr < W and 0 <= yr < H:
                    cv2.drawMarker(vis, (xr,yr), (0,0,255),
                                   markerType=cv2.MARKER_TILTED_CROSS, markerSize=RED_MARKER_SIZE,
                                   thickness=1, line_type=cv2.LINE_AA)

            cv2.putText(vis, f"u_read={u_read:.5f} (cmd {u_cmd:.5f})",
                        (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow(win, vis)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                if RS_OK: pipe.stop()
                else: cap.release()
                cv2.destroyAllWindows()
                return

        clicked = np.array(clicker.clicks, dtype=np.float64)  # (5,2)
        u_read_final = float(driver.get_gripper_position())
        pose6_final  = driver.get_cartesian_positions()

        # --- Nominal projection at the captured frame ---
        T_b_ee_nom = T_be_from_left_carriage(pose6_final, u_read_final)
        P_base = (T_b_ee_nom @ np.hstack([P_EE, np.ones((5,1))]).T).T[:, :3]
        P_opt  = (T_opt_b    @ np.hstack([P_base, np.ones((5,1))]).T).T[:, :3]
        uv_nom = project_points_cv(P_opt, K, D)

        # Residuals and RMS (nominal)
        resid = uv_nom - clicked
        rms_nom = math.sqrt(np.mean(np.sum(resid*resid, axis=1)))

        # --- Save comparison image with arrows ---
        cmp_img = latest_img.copy()
        H,W = cmp_img.shape[:2]
        for (u_g, v_g), (u_r, v_r) in zip(uv_nom, clicked):
            ug, vg = int(round(u_g)), int(round(v_g))
            ur, vr = int(round(u_r)), int(round(v_r))
            if 0 <= ug < W and 0 <= vg < H:
                cv2.drawMarker(cmp_img, (ug,vg), (0,255,0),
                               markerType=cv2.MARKER_CROSS, markerSize=GREEN_MARKER_SIZE, thickness=1)
            if 0 <= ur < W and 0 <= vr < H:
                cv2.drawMarker(cmp_img, (ur,vr), (0,0,255),
                               markerType=cv2.MARKER_TILTED_CROSS, markerSize=RED_MARKER_SIZE, thickness=1)
                # Arrow from model (green) to clicked (red)
                cv2.arrowedLine(cmp_img, (ug,vg), (ur,vr), (0,255,255), ARROW_THICKNESS, tipLength=0.25)
        img_path = os.path.join(OUT_DIR, f"cmp_u_{u_cmd:.5f}.png")
        cv2.imwrite(img_path, cmp_img)
        print(f"[SAVE] {img_path}")

        # --- PnP: camera<-EE at this width ---
        T_cam_ee, pnp_rms, uv_pnp = choose_best_pnp(K, D, clicked)
        # Cheirality check (= all Z>0)
        obj_h = np.hstack([P_EE, np.ones((5,1))]).T  # 4x5
        Pc = (T_cam_ee @ obj_h).T[:,:3]
        cheir = bool(np.all(Pc[:,2] > 0.0))

        # Compose corrected base<-EE (for info only; you are not applying it live here)
        T_b_cam   = T_b_opt
        T_b_ee_corr = T_b_cam @ T_cam_ee
        DeltaT_u = invert_T(T_b_ee_nom) @ T_b_ee_corr

        # ΔT(u) components
        dt = DeltaT_u[:3,3]
        R  = DeltaT_u[:3,:3]
        rpy = [ang*180/math.pi for ang in rotmat_to_rpy(R)]

        # PnP reprojection RMS (already pnp_rms). Also compute it explicitly for completeness:
        rms_pnp, _ = reproj_rms_for_T(T_cam_ee, K, D, clicked)

        # Relative motion vs first width u0 (in EE frame observed by camera)
        if T_cam_ee_u0 is None:
            T_cam_ee_u0 = T_cam_ee.copy()
            u0_value    = u_cmd
        T_rel = invert_T(T_cam_ee) @ T_cam_ee_u0  # ee(u_k) <- ee(u0) in camera frame
        rpy_rel = [ang*180/math.pi for ang in rotmat_to_rpy(T_rel[:3,:3])]
        t_rel   = T_rel[:3,3]  # (should be ~ +Y*(u0-u_k) if ideal)
        rel_dy_mm = t_rel[1]*1000.0
        rel_dx_mm = t_rel[0]*1000.0
        rel_dz_mm = t_rel[2]*1000.0

        # Print concise diagnostics to console
        print(f"[u_cmd={u_cmd:.5f} | u_read={u_read_final:.5f}]")
        print(f"  Nominal RMS (px): {rms_nom:.3f}")
        print(f"  PnP RMS (px):     {pnp_rms:.3f}   Cheirality OK: {cheir}")
        print(f"  ΔT(u):  t(mm)=[{dt[0]*1000:+.2f}, {dt[1]*1000:+.2f}, {dt[2]*1000:+.2f}]"
              f"  rpy(deg)=[{rpy[0]:+.2f}, {rpy[1]:+.2f}, {rpy[2]:+.2f}]")
        print(f"  Rel vs u0={u0_value:.5f}: "
              f"t(mm)=[dx {rel_dx_mm:+.2f}, dy {rel_dy_mm:+.2f}, dz {rel_dz_mm:+.2f}]  "
              f"rpy(deg)=[{rpy_rel[0]:+.2f}, {rpy_rel[1]:+.2f}, {rpy_rel[2]:+.2f}]")
        # Ideal check hint:
        ideal_dy_mm = (u0_value - u_cmd)*1000.0
        print(f"  (Ideal pure +Y would be ~ dy={ideal_dy_mm:+.2f} mm, dx~0, dz~0, rpy~0)")

        # Store to structured results
        wr = WidthResult(
            idx=idx,
            u_cmd=u_cmd,
            u_read=u_read_final,
            pnp_rms_px=float(pnp_rms),
            cheirality_ok=cheir,
            deltaT_tx_mm=float(dt[0]*1000.0),
            deltaT_ty_mm=float(dt[1]*1000.0),
            deltaT_tz_mm=float(dt[2]*1000.0),
            deltaT_rpy_deg=[float(rpy[0]), float(rpy[1]), float(rpy[2])],
            rms_nominal_px=float(rms_nom),
            rms_pnp_px=float(rms_pnp),
            rel_from_u0_dy_mm=float(rel_dy_mm),
            rel_from_u0_dx_mm=float(rel_dx_mm),
            rel_from_u0_dz_mm=float(rel_dz_mm),
            rel_from_u0_rpy_deg=[float(rpy_rel[0]), float(rpy_rel[1]), float(rpy_rel[2])]
        )
        results.append(wr)

        bundle["widths"].append({
            "u_cmd": u_cmd,
            "u_read": u_read_final,
            "clicked_px": clicked.tolist(),
            "uv_nominal_px": uv_nom.tolist(),
            "uv_pnp_px": uv_pnp.tolist() if uv_pnp is not None else None,
            "T_cam_ee": T_cam_ee.tolist(),
            "T_b_ee_nom": T_b_ee_nom.tolist(),
            "T_b_ee_corr": T_b_ee_corr.tolist(),
            "DeltaT_u": DeltaT_u.tolist(),
            "T_rel_from_u0": T_rel.tolist(),
            "cmp_image": img_path,
            "metrics": asdict(wr)
        })

    # ---- Save summary CSV + JSON ----
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "idx","u_cmd","u_read",
            "rms_nominal_px","pnp_rms_px","cheirality_ok",
            "DeltaT_tx_mm","DeltaT_ty_mm","DeltaT_tz_mm",
            "DeltaT_roll_deg","DeltaT_pitch_deg","DeltaT_yaw_deg",
            "rel_from_u0_dx_mm","rel_from_u0_dy_mm","rel_from_u0_dz_mm",
            "rel_from_u0_roll_deg","rel_from_u0_pitch_deg","rel_from_u0_yaw_deg"
        ])
        for wr in results:
            writer.writerow([
                wr.idx, f"{wr.u_cmd:.5f}", f"{wr.u_read:.5f}",
                f"{wr.rms_nominal_px:.3f}", f"{wr.pnp_rms_px:.3f}", int(wr.cheirality_ok),
                f"{wr.deltaT_tx_mm:.3f}", f"{wr.deltaT_ty_mm:.3f}", f"{wr.deltaT_tz_mm:.3f}",
                f"{wr.deltaT_rpy_deg[0]:.3f}", f"{wr.deltaT_rpy_deg[1]:.3f}", f"{wr.deltaT_rpy_deg[2]:.3f}",
                f"{wr.rel_from_u0_dx_mm:.3f}", f"{wr.rel_from_u0_dy_mm:.3f}", f"{wr.rel_from_u0_dz_mm:.3f}",
                f"{wr.rel_from_u0_rpy_deg[0]:.3f}", f"{wr.rel_from_u0_rpy_deg[1]:.3f}", f"{wr.rel_from_u0_rpy_deg[2]:.3f}",
            ])
    with open(json_path, "w") as f:
        json.dump(bundle, f, indent=2)
    print(f"\n[SAVED] CSV:  {csv_path}")
    print(f"[SAVED] JSON: {json_path}")
    print("[DONE] Close the window or press 'q' at any time to exit.")

    # Clean up UI/Camera
    cv2.imshow(win, np.zeros((10,10,3), np.uint8))
    cv2.waitKey(500)
    cv2.destroyAllWindows()
    if RS_OK: pipe.stop()
    else: cap.release()

if __name__ == "__main__":
    main()
