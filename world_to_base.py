#!/usr/bin/env python3
# capture_touch_calibrate_base_world_teleop.py
# Calibrate base <- world (W = Tag 3 frame) by touching 4 tag corners (2 per tag)
# + interactive TELEOP to position the EE (cartesian/joint/gripper + optional freedrive).
#
# Hotkeys (window focused):
#   TELEOP:
#     WASD + R/F   : Cartesian XYZ jog (2 mm per tap)
#     U/I/O, J/K/L : Cartesian RPY jog (1 deg per tap)
#     Z/X/C/V/B/N  : Joint 1..6 + (Shift+key for -)
#     [   ]        : Gripper close/open (2 mm per tap)
#     g / p        : Try enable gravity-comp / back to position mode
#
#   CALIBRATION:
#     v            : Capture BOTH tags (id=3,4) once -> compute T_W4_from_W3 (W=Tag3)
#     1,2,3,4      : Record contact for Tag3 TL, Tag3 BL, Tag4 TR, Tag4 BR
#     s            : Solve Umeyama for T_BW (base <- world[Tag3]) and save JSON
#     q / ESC      : Quit

import os, json, math, time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
import importlib

# ----------------- Make trossen_arm importable (adjust if needed) -----------------
# Ensure the parent of 'trossen_arm' is on sys.path, or place a .pth in your venv.
# For your machine this is the path that contains 'trossen_arm/':
WIDOWX_PYROOT = "/home/fahim/widowx_gelsight/src/widowx"
import sys
if WIDOWX_PYROOT not in sys.path:
    sys.path.insert(0, WIDOWX_PYROOT)

import trossen_arm
try:
    from trossen_arm import Mode
except Exception:
    Mode = importlib.import_module("trossen_arm.enums").Mode

# ===================== User config =====================
TAG_SIZE_M = 0.020      # tag square edge length (m)
TAG3_ID = 3
TAG4_ID = 4

# Camera intrinsics (color stream used for tag detection)
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)
dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# Modified-EE geometry (your left_carriage model)
Lx  = 0.06950 - 0.083     # [m] along -X_ee from stock EE origin to carriage line
Ly0 = 0.02300 - 0.0199    # [m] baseline Y_ee offset when u=0
Lz  = 0.0                 # [m]

# Tool-tip (in MODIFIED EE frame) that actually touches the corner.
# If your left_carriage origin is the contact point, leave zeros.
TOOL_TIP_E = np.array([0.0, 0.0, 0.0], dtype=float)

# RealSense color stream
USE_REALSENSE = True
COLOR_W, COLOR_H, COLOR_FPS = 640, 480, 30

# Jog step sizes / timing
LIN_STEP  = 0.002                   # 2 mm per tap
ANG_STEP  = np.deg2rad(1.0)         # 1 deg per tap
JNT_STEP  = np.deg2rad(1.0)         # 1 deg per tap
MOVE_TIME = 0.35
GRIP_STEP = 0.002                   # 2 mm per tap
GRIP_MIN, GRIP_MAX = 0.0, 0.050     # clamp (m)

# Output folder
OUT_DIR = Path("./touch_calib_outputs"); OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===================== Math helpers =====================
def rpy_to_rotmat(roll, pitch, yaw):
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

def T_be_from_left_carriage(pose6, u):
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee  = np.array([x, y, z], dtype=float)
    R_ee  = rpy_to_rotmat(rx, ry, rz)
    v_e   = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
    p_mod = p_ee + R_ee @ v_e
    T = np.eye(4, dtype=float)
    T[:3,:3] = R_ee
    T[:3, 3] = p_mod
    return T

def transform_point(T, p):
    return (T[:3,:3] @ p.reshape(3)) + T[:3,3]

def invert_T(T):
    R = T[:3,:3]; t = T[:3,3]
    Ti = np.eye(4)
    Ti[:3,:3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def umeyama_no_scale(P, Q):
    """Rigid (no scale) alignment: P(3xN)->Q(3xN). Return R(3x3), t(3,)."""
    assert P.shape == Q.shape and P.shape[0] == 3 and P.shape[1] >= 3
    muP = P.mean(axis=1, keepdims=True)
    muQ = Q.mean(axis=1, keepdims=True)
    X = P - muP
    Y = Q - muQ
    S = X @ Y.T / P.shape[1]
    U, _, Vt = np.linalg.svd(S)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2,:] *= -1
        R = Vt.T @ U.T
    t = (muQ - R @ muP).reshape(3)
    return R, t

# ===================== Tag detection (no estimatePoseSingleMarkers) =====================
_DET = None
def build_apriltag36h11_detector():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco missing. Install OpenCV with aruco support.")
    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError("OpenCV build lacks DICT_APRILTAG_36h11.")
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate   = 0.02
    params.maxMarkerPerimeterRate   = 4.0
    params.cornerRefinementMethod   = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dic, params)

def detect_tag_corners(gray):
    """Return dict: id -> corners(4x2), OpenCV order TL,TR,BR,BL."""
    global _DET
    if _DET is None:
        _DET = build_apriltag36h11_detector()
    corners, ids, _ = _DET.detectMarkers(gray)
    out = {}
    if ids is None: return out
    ids = ids.flatten()
    for k, c in zip(ids, corners):
        out[int(k)] = c.reshape(4,2)
    return out

def pose_from_tag_corners(corners_2d, K, dist, tag_size_m):
    s = float(tag_size_m)
    obj = np.array([[-s/2,  s/2, 0.0],   # TL
                    [ s/2,  s/2, 0.0],   # TR
                    [ s/2, -s/2, 0.0],   # BR
                    [-s/2, -s/2, 0.0]],  # BL
                   dtype=np.float64).reshape(-1,1,3)
    img = corners_2d.astype(np.float64).reshape(-1,1,2)
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
    if not ok: raise RuntimeError("solvePnP failed for tag.")
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4); T[:3,:3]=R; T[:3,3]=tvec.reshape(3)
    return T  # tag -> camera

def corner_in_tag_frame(name, s):
    # TL, TR, BR, BL corners in tag frame (origin at center; +x right, +y up, +z out of plane)
    if   name == "TL": return np.array([-s/2,  s/2, 0.0])
    elif name == "TR": return np.array([ s/2,  s/2, 0.0])
    elif name == "BR": return np.array([ s/2, -s/2, 0.0])
    elif name == "BL": return np.array([-s/2, -s/2, 0.0])
    else: raise ValueError("corner name must be TL/TR/BR/BL")

# ===================== I/O structs =====================
@dataclass
class ContactSample:
    tag_id: int
    corner: str
    p_W: list   # 3-vector (in W = Tag 3 frame)
    p_B: list   # 3-vector (in base)
    pose6: list
    u: float

@dataclass
class SolveResult:
    timestamp: str
    tag_size_m: float
    tool_tip_e: list
    K: list
    dist: list
    T_W4_from_W3: list  # world(tag3) <- tag4
    T_BW: list          # base <- world(tag3)
    rms_fit_m: float
    contact_samples: list  # of ContactSample

# ===================== Driver / Teleop helpers =====================
def _get_pose6(drv):
    return np.array([float(v) for v in drv.get_cartesian_positions()], dtype=float)

def _set_pose6_cartesian(drv, pose6, t=MOVE_TIME, blocking=True):
    # Support both APIs; prefer explicit interpolation space if present.
    try:
        space = getattr(trossen_arm, "InterpolationSpace", None)
        if space is not None:
            return drv.set_cartesian_positions(np.array(pose6, dtype=float), float(t), bool(blocking), space.cartesian)
        return drv.set_cartesian_positions(np.array(pose6, dtype=float), float(t), bool(blocking))
    except AttributeError:
        print("[WARN] Cartesian API not found on driver; skipping move.")
        return False

def cart_jog(drv, dxyzrpy, t=MOVE_TIME):
    cur = _get_pose6(drv)
    goal = cur + np.array(dxyzrpy, dtype=float)
    return _set_pose6_cartesian(drv, goal, t=t, blocking=True)

def joint_jog(drv, dq, t=MOVE_TIME):
    try:
        q = np.array([float(v) for v in drv.get_joint_positions()], dtype=float)
        goal = q + np.array(dq, dtype=float)
        return drv.set_arm_positions(goal, float(t), True)
    except Exception as e:
        print(f"[WARN] Joint jog failed: {e}")
        return False

def grip_jog(drv, du, t=0.25):
    try:
        u = float(drv.get_gripper_position())
        goal = max(GRIP_MIN, min(GRIP_MAX, u + du))
        return drv.set_gripper_position(goal, goal_time=float(t), blocking=True)
    except Exception as e:
        print(f"[WARN] Gripper jog failed: {e}")
        return False

def toggle_gravity(drv, on=True):
    try:
        if hasattr(drv, "set_gravity_compensation_enabled"):
            drv.set_gravity_compensation_enabled(bool(on)); return True
        if hasattr(drv, "set_all_modes"):
            if on and hasattr(Mode, "torque"):
                drv.set_all_modes(Mode.torque); return True
            if on and hasattr(Mode, "gravity"):
                drv.set_all_modes(Mode.gravity); return True
            if (not on) and hasattr(Mode, "position"):
                drv.set_all_modes(Mode.position); return True
    except Exception as e:
        print(f"[WARN] Gravity-comp toggle failed: {e}")
    print("[INFO] Gravity-comp not supported on this driver build.")
    return False

# ===================== Capture utils =====================
def init_capture():
    if USE_REALSENSE:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available. Falling back to VideoCapture(0).", e)
            cap = cv2.VideoCapture(0)
            if not cap.isOpened(): raise RuntimeError("Cannot open default camera.")
            return cap, None
        pipe = rs.pipeline(); cfg = rs.config()
        cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, COLOR_FPS)
        pipe.start(cfg)
        return None, (rs, pipe)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened(): raise RuntimeError("Cannot open default camera.")
        return cap, None

def read_frame(cap, rs_pair):
    if rs_pair is None:
        ok, frame = cap.read()
        if not ok: raise RuntimeError("Failed to grab frame.")
        return frame
    else:
        rs, pipe = rs_pair
        frames = pipe.wait_for_frames()
        color = frames.get_color_frame()
        if not color: raise RuntimeError("No color frame.")
        return np.asanyarray(color.get_data())

# ===================== Main =====================
def main():
    print("[INFO] Starting driver...")
    drv = trossen_arm.TrossenArmDriver()
    drv.configure(trossen_arm.Model.wxai_v0,
                  trossen_arm.StandardEndEffector.wxai_v0_follower,
                  "192.168.1.99", False)
    drv.set_all_modes(Mode.position)

    # (Optional) move to a gentle start pose; ignore if not supported
    try:
        drv.set_arm_positions(np.array([0,0,0,0,0,0], dtype=float), 2.0, True)
    except Exception:
        pass

    cap, rs_pair = init_capture()
    cv2.namedWindow("view", cv2.WINDOW_NORMAL)

    samples = []             # list[ContactSample]
    T_W4_from_W3 = None      # 4x4
    both_frame_png = None

    print("\n=== Keys ===")
    print("TELEOP: WASD/R/F=XYZ  U/I/O,J/K/L=RPY  Z/X/C/V/B/N=(J1..J6)+  Shift+key for -")
    print("        [ ] gripper   g freedrive (best-effort)   p position mode\n")
    print("CALIB : v capture both tags | 1 Tag3 TL | 2 Tag3 BL | 3 Tag4 TR | 4 Tag4 BR | s solve | q quit\n")

    while True:
        img = read_frame(cap, rs_pair)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # overlay detections
        det = detect_tag_corners(gray)
        disp = img.copy()
        for tid, c in det.items():
            cv2.polylines(disp, [c.astype(int)], True, (0,255,255), 2, cv2.LINE_AA)
            cv2.putText(disp, f"id={tid}", tuple(c[0,:].astype(int)+np.array([0,-8])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)
        if T_W4_from_W3 is not None:
            cv2.putText(disp, "Inter-tag: OK", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            cv2.putText(disp, "Inter-tag: MISSING (press 'v')", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.imshow("view", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'):
            break

        # ----- TELEOP KEYS -----
        # Cartesian translation: WASD + R/F (Z)
        if k == ord('w'): cart_jog(drv, [0, +LIN_STEP, 0, 0, 0, 0])
        if k == ord('s'): cart_jog(drv, [0, -LIN_STEP, 0, 0, 0, 0])
        if k == ord('a'): cart_jog(drv, [-LIN_STEP, 0, 0, 0, 0, 0])
        if k == ord('d'): cart_jog(drv, [+LIN_STEP, 0, 0, 0, 0, 0])
        if k == ord('r'): cart_jog(drv, [0, 0, +LIN_STEP, 0, 0, 0])
        if k == ord('f'): cart_jog(drv, [0, 0, -LIN_STEP, 0, 0, 0])

        # Cartesian orientation: U/I/O (+) and J/K/L (-) for roll/pitch/yaw
        if k == ord('u'): cart_jog(drv, [0,0,0, +ANG_STEP, 0, 0])
        if k == ord('j'): cart_jog(drv, [0,0,0, -ANG_STEP, 0, 0])
        if k == ord('i'): cart_jog(drv, [0,0,0, 0, +ANG_STEP, 0])
        if k == ord('k'): cart_jog(drv, [0,0,0, 0, -ANG_STEP, 0])
        if k == ord('o'): cart_jog(drv, [0,0,0, 0, 0, +ANG_STEP])
        if k == ord('l'): cart_jog(drv, [0,0,0, 0, 0, -ANG_STEP])

        # Joint jogs: Z/X/C/V/B/N for J1..J6 (+), with Shift for negative
        if k == ord('z'): joint_jog(drv, [ +JNT_STEP,0,0,0,0,0])
        if k == ord('x'): joint_jog(drv, [ 0,+JNT_STEP,0,0,0,0])
        if k == ord('c'): joint_jog(drv, [ 0,0,+JNT_STEP,0,0,0])
        if k == ord('v'): joint_jog(drv, [ 0,0,0,+JNT_STEP,0,0])
        if k == ord('b'): joint_jog(drv, [ 0,0,0,0,+JNT_STEP,0])
        if k == ord('n'): joint_jog(drv, [ 0,0,0,0,0,+JNT_STEP])

        if k == ord('Z'): joint_jog(drv, [ -JNT_STEP,0,0,0,0,0])
        if k == ord('X'): joint_jog(drv, [ 0,-JNT_STEP,0,0,0,0])
        if k == ord('C'): joint_jog(drv, [ 0,0,-JNT_STEP,0,0,0])
        if k == ord('V'): joint_jog(drv, [ 0,0,0,-JNT_STEP,0,0])
        if k == ord('B'): joint_jog(drv, [ 0,0,0,0,-JNT_STEP,0])
        if k == ord('N'): joint_jog(drv, [ 0,0,0,0,0,-JNT_STEP])

        # Gripper: [ = close a bit, ] = open a bit
        if k == ord('['): grip_jog(drv, -GRIP_STEP)
        if k == ord(']'): grip_jog(drv, +GRIP_STEP)

        # Gravity compensation toggle (best-effort)
        if k == ord('g'):
            print("[INFO] Trying to enable gravity-comp / freedrive...")
            toggle_gravity(drv, on=True)
        if k == ord('p'):
            print("[INFO] Back to position mode...")
            try: drv.set_all_modes(Mode.position)
            except Exception: pass

        # ----- INTER-TAG CAPTURE -----
        if k == ord('v'):
            if (TAG3_ID in det) and (TAG4_ID in det):
                T_c_t3 = pose_from_tag_corners(det[TAG3_ID], K, dist, TAG_SIZE_M)  # tag3 -> cam
                T_c_t4 = pose_from_tag_corners(det[TAG4_ID], K, dist, TAG_SIZE_M)  # tag4 -> cam
                T_W_from_c  = invert_T(T_c_t3)      # world(Tag3) <- camera
                T_c_from_t4 = T_c_t4                # camera <- Tag4
                T_W4_from_W3 = T_W_from_c @ T_c_from_t4  # Tag3 <- Tag4
                both_frame_png = img.copy()
                print("\n[INFO] Computed inter-tag transform T_W4_from_W3 (W=Tag3):")
                print(fmt_T(T_W4_from_W3, 5))
            else:
                print("[WARN] Need both tags visible to compute inter-tag transform.")

        # ----- TOUCH CAPTURE KEYS -----
        if k in (ord('1'), ord('2'), ord('3'), ord('4')):
            pose6 = drv.get_cartesian_positions()
            u     = drv.get_gripper_position()
            T_be  = T_be_from_left_carriage(pose6, u)
            p_B   = transform_point(T_be, TOOL_TIP_E)

            if k == ord('1'):  # Tag3 TL
                tag_id, corner = TAG3_ID, "TL"
                p_W = corner_in_tag_frame(corner, TAG_SIZE_M)

            elif k == ord('2'):  # Tag3 BL
                tag_id, corner = TAG3_ID, "BL"
                p_W = corner_in_tag_frame(corner, TAG_SIZE_M)

            elif k == ord('3'):  # Tag4 TR
                tag_id, corner = TAG4_ID, "TR"
                if T_W4_from_W3 is None:
                    print("[WARN] Inter-tag missing. Press 'v' first to compute Tag3<-Tag4."); continue
                p_tag = corner_in_tag_frame(corner, TAG_SIZE_M)
                p_W = (T_W4_from_W3[:3,:3] @ p_tag) + T_W4_from_W3[:3,3]

            else:                # Tag4 BR
                tag_id, corner = TAG4_ID, "BR"
                if T_W4_from_W3 is None:
                    print("[WARN] Inter-tag missing. Press 'v' first to compute Tag3<-Tag4."); continue
                p_tag = corner_in_tag_frame(corner, TAG_SIZE_M)
                p_W = (T_W4_from_W3[:3,:3] @ p_tag) + T_W4_from_W3[:3,3]

            samples.append(ContactSample(tag_id=tag_id, corner=corner,
                                         p_W=p_W.tolist(), p_B=p_B.tolist(),
                                         pose6=[float(v) for v in pose6], u=float(u)))
            print(f"[CAPTURE] tag={tag_id} corner={corner}  p_W={np.array2string(p_W, precision=5)}  p_B={np.array2string(p_B, precision=5)}")

        # ----- SOLVE -----
        if k == ord('s'):
            needed = { (TAG3_ID,"TL"), (TAG3_ID,"BL"), (TAG4_ID,"TR"), (TAG4_ID,"BR") }
            have   = {(s.tag_id, s.corner) for s in samples}
            if T_W4_from_W3 is None or not needed.issubset(have):
                print("[WARN] Need 'v' once and captures for 1,2,3,4 before solving."); continue

            P, Q = [], []
            for s in samples:
                P.append(np.array(s.p_W).reshape(3))
                Q.append(np.array(s.p_B).reshape(3))
            P = np.stack(P, axis=1)  # 3xN
            Q = np.stack(Q, axis=1)  # 3xN

            R, t = umeyama_no_scale(P, Q)  # P_W -> Q_B
            T_BW = np.eye(4); T_BW[:3,:3]=R; T_BW[:3,3]=t

            Q_hat = (R @ P) + t.reshape(3,1)
            err = np.linalg.norm(Q_hat - Q, axis=0)
            rms = float(np.sqrt(np.mean(err**2)))

            print("\n================ SOLVE RESULTS ================")
            print("T_BW (base <- world[Tag3]) 4x4:")
            print(fmt_T(T_BW, 5))
            print("----------------------------------------------")
            print(f"RMS fit error: {rms*1000:.2f} mm (N={P.shape[1]})")
            if T_W4_from_W3 is not None:
                print("----------------------------------------------")
                print("T_W4_from_W3 (Tag3 <- Tag4) 4x4:")
                print(fmt_T(T_W4_from_W3, 5))
            print("==============================================\n")

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_json = OUT_DIR / f"base_world_from_touch_{stamp}.json"
            res = SolveResult(
                timestamp=stamp, tag_size_m=float(TAG_SIZE_M),
                tool_tip_e=TOOL_TIP_E.tolist(), K=K.tolist(), dist=dist.tolist(),
                T_W4_from_W3=(T_W4_from_W3.tolist() if T_W4_from_W3 is not None else None),
                T_BW=T_BW.tolist(), rms_fit_m=rms,
                contact_samples=[asdict(s) for s in samples]
            )
            with open(out_json, "w") as f:
                json.dump(asdict(res), f, indent=2)
            if 'both_frame_png' in locals() and both_frame_png is not None:
                cv2.imwrite(str(out_json.with_suffix(".png")), both_frame_png)
            print(f"[SAVED] {out_json.name} (+ image if available)")

    if rs_pair is None:
        cap.release()
    else:
        rs_pair[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
