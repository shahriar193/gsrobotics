#!/usr/bin/env python3
# capture_grips_demo_match.py
# (strict-ready + longer settle) + optional RealSense RGB capture
# Saves to ./scans/session_YYYYMMDD_HHMMSS/ next to this script.
# After each phase, computes the MODIFIED end_effector pose (this is THE end_effector)
# and saves per-frame data {xyz_m, quat_xyzw, T_be_corr, corners, geom_contact} in metadata,
# with global timestamps.
#
# Phases per vertical step:
#   - initial_touch: gripper at 0.016
#   - press:         gripper at 0.015
#   - open:          gripper at 0.020

import os, sys, time, json, math, threading, collections
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import cv2

# ---- gsrobotics ----
from gsrobotics.config import ConfigModel, GSConfig
from gsrobotics.utilities.image_processing import apply_cmap, color_map_from_txt, normalize_array, trim_outliers
from gsrobotics.utilities.reconstruction import Reconstruction3D
from gsrobotics.utilities.gelsightmini import GelSightMini
from gsrobotics.utilities.logger import log_message

# ---- robot ----
import trossen_arm

# ---- importlib resources (for package file paths) ----
from importlib.resources import files

# ---- RealSense (optional) ----
try:
    import pyrealsense2 as rs
    _RS_AVAILABLE = True
except Exception:
    _RS_AVAILABLE = False
    rs = None


# ===================== geometry model (MODIFIED end_effector) =====================
# Model:
#   p_end = p_ee + R_ee @ [ -Lx, (Ly0 + u), Lz ]
#   q_end = quat(rx,ry,rz)
#
# Calibrated offsets (update if hardware changes):
Lx  = 0.06950 - 0.083     # [m] along -X_ee from STOCK EE origin to modified EE line
Ly0 = 0.02300 - 0.0199    # [m] baseline Y_ee offset when u=0
Lz  = 0.0                 # [m] baseline Z_ee offset

# Gripper contact patch dimensions (meters)
GRIPPER_W_Y = 0.02525     # 25.25 mm along local EE y (width)
GRIPPER_H_Z = 0.02075     # 20.75 mm along local EE z (height)
HALF_W_Y    = GRIPPER_W_Y / 2.0
HALF_H_Z    = GRIPPER_H_Z / 2.0

# DeltaT from camera-based end correction (update if you recalibrate)
DeltaT = np.array([
    [ 0.99972,  -0.021016,  0.010874,  0.001998],
    [ 0.020889,  0.999713,  0.011711,  0.001130],
    [-0.011117, -0.011481,  0.999872, -0.001743],
    [ 0.0,       0.0,       0.0,       1.0     ],
], dtype=float)

# Boundary rectangle in BASE frame (meters)
# Assumed order: top left, top right, bottom right, bottom left
BOUNDARY_POINTS = np.array([
    [ 0.01890, -0.43112, 0.18703],   # top left
    [-0.01960, -0.43120, 0.18711],   # top right
    [-0.01993, -0.41160, 0.03915],   # bottom right
    [ 0.01857, -0.41151, 0.03908],   # bottom left
], dtype=float)


def rpy_to_rotmat(roll, pitch, yaw):
    cr, sr = math.cos(roll),  math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw),   math.sin(yaw)
    Rz = np.array([[ cy, -sy, 0.0],
                   [ sy,  cy, 0.0],
                   [0.0,  0.0, 1.0]])
    Ry = np.array([[ cp, 0.0,  sp],
                   [0.0, 1.0, 0.0],
                   [-sp, 0.0,  cp]])
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0,  cr, -sr],
                   [0.0,  sr,  cr]])
    return Rz @ Ry @ Rx


def rpy_to_quat(roll, pitch, yaw):
    cr2 = math.cos(roll*0.5); sr2 = math.sin(roll*0.5)
    cp2 = math.cos(pitch*0.5); sp2 = math.sin(pitch*0.5)
    cy2 = math.cos(yaw*0.5); sy2 = math.sin(yaw*0.5)
    w = cr2*cp2*cy2 + sr2*sp2*sy2
    x = sr2*cp2*cy2 - cr2*sp2*sy2
    y = cr2*sp2*cy2 + sr2*cp2*sy2
    z = cr2*cp2*sy2 - sr2*sp2*cy2
    return (x, y, z, w)


def rotmat_to_quat(R):
    """Convert a 3x3 rotation matrix to (x,y,z,w) quaternion."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        S = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S

    # normalize
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm > 0.0:
        x /= norm; y /= norm; z /= norm; w /= norm
    return (x, y, z, w)


def modified_end_effector_from_pose6_and_u(pose6, u):
    """
    pose6: [x,y,z, rx,ry,rz] in BASE frame (m, rad) for STOCK EE origin
    u    : gripper opening [m]
    returns: (p_end[3], q_end[4], R_ee[3x3]) for the MODIFIED end_effector center
    """
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x, y, z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)
    # nominal quaternion from rpy (without DeltaT correction)
    q_end = rpy_to_quat(rx, ry, rz)
    v_end_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
    p_end = p_ee + R_ee @ v_end_ee
    return p_end, q_end, R_ee


def T_be_from_end_effector(pose6, u):
    """Return T_be (4x4) where 'e' is the MODIFIED end_effector center (nominal, before DeltaT)."""
    p_end, _, R_ee = modified_end_effector_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[0:3, 0:3] = R_ee
    T[0:3, 3]   = p_end
    return T


def _fit_boundary_line_x_of_z():
    """
    Use bottom-left (index 3) and top-left (index 0) boundary points to define x(z) line.
    Returns (a, b, z_min, z_max) for x(z) = a*z + b.
    """
    p_bl = BOUNDARY_POINTS[3]  # bottom-left
    p_tl = BOUNDARY_POINTS[0]  # top-left
    x1, z1 = float(p_bl[0]), float(p_bl[2])
    x2, z2 = float(p_tl[0]), float(p_tl[2])
    if abs(z2 - z1) < 1e-9:
        # nearly horizontal in z -> treat as constant x line
        a = 0.0
        b = 0.5 * (x1 + x2)
    else:
        a = (x2 - x1) / (z2 - z1)
        b = x1 - a * z1
    z_min = min(z1, z2)
    z_max = max(z1, z2)
    return a, b, z_min, z_max


BND_A, BND_B, BND_Z_MIN, BND_Z_MAX = _fit_boundary_line_x_of_z()


def x_boundary_from_z(z):
    """Return boundary x for a given z (clamped to [BND_Z_MIN, BND_Z_MAX])."""
    z_clamped = float(min(max(z, BND_Z_MIN), BND_Z_MAX))
    return BND_A * z_clamped + BND_B


def compute_geom_contact(p_end_corr, x_tol=0.002):
    """
    Given corrected EE center in BASE frame, compute geometric contact
    relative to the boundary line x(z).
    """
    x_robot = float(p_end_corr[0])
    z_robot = float(p_end_corr[2])
    x_obj   = float(x_boundary_from_z(z_robot))
    dx      = x_obj - x_robot
    touch   = abs(dx) <= x_tol
    return {
        "x_robot":    x_robot,
        "z_robot":    z_robot,
        "x_boundary": x_obj,
        "dx":         dx,
        "touch_geom": bool(touch),
    }


def compute_gripper_corners_from_T(T_be_corr):
    """
    Compute the 4 gripper corner positions in BASE frame from corrected T_be.
    Corner offsets are defined in modified EE local frame (center):
      - top_left:     (0, +HALF_W_Y, +HALF_H_Z)
      - top_right:    (0, -HALF_W_Y, +HALF_H_Z)
      - bottom_right: (0, -HALF_W_Y, -HALF_H_Z)
      - bottom_left:  (0, +HALF_W_Y, -HALF_H_Z)
    Orientation is the same as the EE center.
    """
    R = T_be_corr[0:3, 0:3]
    p = T_be_corr[0:3, 3]
    corners_local = {
        "top_left":     np.array([0.0, +HALF_W_Y, +HALF_H_Z], dtype=float),
        "top_right":    np.array([0.0, -HALF_W_Y, +HALF_H_Z], dtype=float),
        "bottom_right": np.array([0.0, -HALF_W_Y, -HALF_H_Z], dtype=float),
        "bottom_left":  np.array([0.0, +HALF_W_Y, -HALF_H_Z], dtype=float),
    }
    out = {}
    for name, off in corners_local.items():
        p_corner = p + R @ off
        out[name] = [float(p_corner[0]), float(p_corner[1]), float(p_corner[2])]
    return out


# ===================== utilities =====================

def _pkg_path(rel: str = "") -> str:
    return str(files("gsrobotics").joinpath(rel))


def _ensure_paths_in_config(cfg: ConfigModel) -> ConfigModel:
    nn_default = _pkg_path("models/nnmini.pt")
    if not getattr(cfg, "nn_model_path", None) or not os.path.isfile(cfg.nn_model_path):
        cfg.nn_model_path = nn_default
    cmap_default = _pkg_path("cmap.txt")
    if not getattr(cfg, "cmap_txt_path", None) or not os.path.isfile(cfg.cmap_txt_path):
        cfg.cmap_txt_path = cmap_default
    cfg.camera_width  = getattr(cfg, "camera_width", 320) or 320
    cfg.camera_height = getattr(cfg, "camera_height", 240) or 240
    cfg.default_camera_index = getattr(cfg, "default_camera_index", 0)
    cfg.cmap_in_BGR_format   = getattr(cfg, "cmap_in_BGR_format", True)
    cfg.cv_image_stack_scale = getattr(cfg, "cv_image_stack_scale", 1.0)
    cfg.use_gpu              = getattr(cfg, "use_gpu", False)
    if not hasattr(cfg, "marker_mask_min"): cfg.marker_mask_min = 0.0
    if not hasattr(cfg, "marker_mask_max"): cfg.marker_mask_max = 1.0
    return cfg


def move_by(driver, cartesian_positions, delta, goal_time):
    cartesian_positions = cartesian_positions + np.array(delta, dtype=float)
    driver.set_cartesian_positions(
        cartesian_positions, trossen_arm.InterpolationSpace.cartesian, goal_time=goal_time
    )
    return cartesian_positions


def utc_now_pair():
    """Return (epoch_s_float, iso_utc_Z_str with milliseconds)."""
    t = time.time()
    iso = datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return t, iso


# ===================== GelSight pipeline =====================

class GelSightPipeline:
    def __init__(self, cfg: ConfigModel):
        self.cfg = _ensure_paths_in_config(cfg)
        self.recon = Reconstruction3D(self.cfg.camera_width, self.cfg.camera_height, use_gpu=self.cfg.use_gpu)
        if self.recon.load_nn(self.cfg.nn_model_path) is None:
            raise RuntimeError(f"Failed to load model at: {self.cfg.nn_model_path}")
        self.cmap = color_map_from_txt(self.cfg.cmap_txt_path, is_bgr=self.cfg.cmap_in_BGR_format)
        self.cam = GelSightMini(target_width=self.cfg.camera_width, target_height=self.cfg.camera_height)
        devices = self.cam.get_device_list(); log_message(f"Available camera devices: {devices}")
        self.cam.select_device(self.cfg.default_camera_index); self.cam.start()

    def shutdown(self):
        try:
            if self.cam.camera is not None:
                self.cam.camera.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def _process_once(self):
        frm = self.cam.update(dt=0)
        if frm is None:
            return None
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        # ---- fix orientation: vertical flip to match physical sensor ----
        rgb = cv2.flip(rgb, 0)
        # -----------------------------------------------------------------
        depth_map, contact_mask, gx, gy = self.recon.get_depthmap(
            image=rgb, markers_threshold=(self.cfg.marker_mask_min, self.cfg.marker_mask_max)
        )
        if depth_map is None:
            return None
        if not np.isfinite(depth_map).any():
            return None

        depth_trim = trim_outliers(depth_map, 1, 99)
        depth_norm = normalize_array(depth_trim, min_divider=10)
        depth_rgb  = apply_cmap(depth_norm, self.cmap)

        return {
            "rgb": rgb.astype(np.uint8),
            "depth_raw": depth_map.astype(np.float32),
            "depth_color": depth_rgb.astype(np.uint8),
            "mask": contact_mask
        }

    def wait_until_ready(
        self,
        min_warmup_s=3.0,
        stable_window=6,
        eps_mean=0.01,
        finite_frac=0.70,
        max_wait_s=60.0,
        debug_print_every=1.0
    ):
        log_message("Waiting for stable depth/mask (strict gate, relaxed thresholds)...")
        t0 = time.time()
        depths = []
        last_dbg = t0 - debug_print_every - 1
        consec_valid = 0

        while True:
            out = self._process_once()
            now = time.time()
            if out is None:
                consec_valid = 0
            else:
                d = out["depth_raw"]
                finite = np.isfinite(d)
                frac = float(finite.mean())
                if frac >= finite_frac:
                    consec_valid += 1
                    depths.append(d.copy())
                    if len(depths) > stable_window:
                        depths.pop(0)
                else:
                    consec_valid = 0
                    depths.clear()

            if now - last_dbg >= debug_print_every:
                last_dbg = now
                if out is None:
                    log_message("READY-CHECK: no frame")
                else:
                    msg = f"READY-CHECK: finite={frac:.2f}"
                    if len(depths) >= 2:
                        diffs = [np.nanmean(np.abs(depths[k] - depths[k-1])) for k in range(1, len(depths))]
                        mean_diff = float(np.nanmean(diffs))
                        msg += f", win={len(depths)}/{stable_window}, meanΔ={mean_diff:.4f} m"
                    else:
                        msg += f", win={len(depths)}/{stable_window}, meanΔ=NA"
                    log_message(msg)

            if (now - t0) >= min_warmup_s and len(depths) == stable_window:
                diffs = [np.nanmean(np.abs(depths[k] - depths[k-1])) for k in range(1, len(depths))]
                mean_diff = float(np.nanmean(diffs))
                if mean_diff < eps_mean:
                    log_message("GelSight READY: stable window satisfied.")
                    return True

            if (now - t0) >= min_warmup_s and consec_valid >= max(2 * stable_window, 10):
                log_message("GelSight READY: warm & consistently valid (fallback).")
                return True

            if (now - t0) > max_wait_s:
                return False

    def capture_burst_best(self, n=8, max_duration_s=1.2):
        # kept for future use (not used in the new continuous-logging flow)
        t0 = time.time()
        best = None; best_score = (-1, 10**12)
        got = 0
        while got < n and (time.time() - t0) < max_duration_s:
            out = self._process_once()
            if out is None: continue
            mask = out["mask"]
            contact_area = int((mask > 0.5).sum()) if mask is not None else 0
            nan_count = int(np.isnan(out["depth_raw"]).sum())
            score = (contact_area, nan_count)
            if score[0] > best_score[0] or (score[0] == best_score[0] and score[1] < best_score[1]):
                best, best_score = out, score
            got += 1
        return best


# ===================== output helpers =====================

def make_session_dir(root: Path | None = None) -> Path:
    script_dir = Path(__file__).resolve().parent
    if root is None:
        root = script_dir / "scans"
    else:
        root = Path(root)
        if not root.is_absolute():
            root = script_dir / root
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / f"session_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_session_meta(out_dir: Path, cfg: ConfigModel):
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),
        "camera_width": int(cfg.camera_width), "camera_height": int(cfg.camera_height),
        "default_camera_index": int(cfg.default_camera_index),
        "nn_model": str(cfg.nn_model_path), "cmap": str(cfg.cmap_txt_path),
        "use_gpu": bool(cfg.use_gpu),
    }
    with open(out_dir / "session_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def _tolist4x4(T):
    return [[float(T[i, j]) for j in range(4)] for i in range(4)]


def save_step(out_dir: Path, idx: int, frame: dict, pose6: list, u: float, cfg: ConfigModel,
              capture_epoch_s: float | None = None, capture_iso_utc: str | None = None):
    """
    Original step-based saver (kept for backward compatibility; not used in the new flow).
    Now saves corrected T_be_corr and additional information.
    """
    # Nominal and corrected transforms
    T_be_nom = T_be_from_end_effector(pose6, u)
    T_be_corr = T_be_nom @ DeltaT
    p_end_corr = T_be_corr[0:3, 3]
    R_end_corr = T_be_corr[0:3, 0:3]
    q_end_corr = rotmat_to_quat(R_end_corr)
    corners = compute_gripper_corners_from_T(T_be_corr)
    geom_contact = compute_geom_contact(p_end_corr)

    # Timestamp (global)
    if capture_epoch_s is None or capture_iso_utc is None:
        capture_epoch_s, capture_iso_utc = utc_now_pair()

    s = f"{idx:02d}"
    rgb = frame["rgb"]; depth_raw = frame["depth_raw"]; depth_color = frame["depth_color"]
    mask = frame.get("mask", None)
    contact_area = int((mask > 0.5).sum()) if mask is not None else 0

    # Images
    cv2.imwrite(str(out_dir / f"step_{s}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(str(out_dir / f"step_{s}_depth_raw.npy"), depth_raw)
    cv2.imwrite(str(out_dir / f"step_{s}_depth_color.png"), depth_color)

    # Metadata
    with open(out_dir / f"step_{s}_meta.json", "w") as f:
        json.dump({
            "idx": idx,
            "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "timestamp": {
                "utc": capture_iso_utc,
                "epoch_s": round(float(capture_epoch_s), 6)
            },
            "nn_model": str(cfg.nn_model_path),
            "cmap": str(cfg.cmap_txt_path),
            "use_gpu": bool(cfg.use_gpu),
            "gripper_opening_m": round(float(u), 5),
            "end_effector": {
                "xyz_m": [round(float(p_end_corr[0]), 5),
                          round(float(p_end_corr[1]), 5),
                          round(float(p_end_corr[2]), 5)],
                "quat_xyzw": [round(float(q_end_corr[0]), 6),
                              round(float(q_end_corr[1]), 6),
                              round(float(q_end_corr[2]), 6),
                              round(float(q_end_corr[3]), 6)],
                "T_be_corr": _tolist4x4(T_be_corr),
                "T_be_nominal": _tolist4x4(T_be_nom),
                "corners": corners,
                "geom_contact": geom_contact
            },
            "sensor_contact": {
                "contact_area_px": contact_area
            }
        }, f, indent=2)


# ===================== readiness block (pre-motion) =====================

def block_until_reconstruction_ready(gs, post_ready_grace_s=2.0, timeout_s=90.0):
    t0 = time.time()
    ok_since = None
    while True:
        if time.time() - t0 > timeout_s:
            raise RuntimeError("Timed out waiting for Reconstruction to become ready.")
        out = gs._process_once()
        if out is None:
            ok_since = None
            continue
        d = out["depth_raw"]
        if d is None:
            ok_since = None
            continue
        frac_finite = float(np.isfinite(d).mean())
        if frac_finite >= 0.75:
            if ok_since is None:
                ok_since = time.time()
            if time.time() - ok_since >= 2.0:
                time.sleep(post_ready_grace_s)
                return
        else:
            ok_since = None


# ===================== RealSense helpers (optional) =====================

class RealSenseManager:
    def __init__(self, width=640, height=480, fps=30, buffer_size=30, enable_depth=False):
        if not _RS_AVAILABLE:
            raise RuntimeError("pyrealsense2 not available. Install librealsense and pyrealsense2.")
        self.width = width; self.height = height; self.fps = fps
        self.enable_depth = enable_depth
        self.buffer = collections.deque(maxlen=buffer_size)
        self.pipe = None; self.profile = None; self.serial = None
        self._stop = threading.Event(); self._thread = None
        self._intrinsics = None; self._depth_intrinsics = None; self._depth_scale = None

    def start(self, warmup_frames=30, lock_auto_exposure=False):
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        if self.enable_depth:
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.pipe = rs.pipeline()
        self.profile = self.pipe.start(cfg)
        dev = self.profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)
        cprof = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self._intrinsics = cprof.get_intrinsics()
        if self.enable_depth:
            dprof = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
            self._depth_intrinsics = dprof.get_intrinsics()
            dsensor = self.profile.get_device().first_depth_sensor()
            self._depth_scale = dsensor.get_depth_scale()
        if lock_auto_exposure:
            try:
                color_sensor = dev.query_sensors()[1] if len(dev.query_sensors()) > 1 else dev.query_sensors()[0]
                if color_sensor.supports(rs.option.enable_auto_exposure):
                    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
            except Exception as e:
                log_message(f"RealSense exposure lock not applied: {e}")
        for _ in range(max(0, warmup_frames)):
            try:
                frames = self.pipe.wait_for_frames(500)
                _ = frames.get_color_frame()
            except Exception:
                pass
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        log_message(f"RealSense started (S/N {self.serial}) at {self.width}x{self.height}@{self.fps}")

    def _reader_loop(self):
        while not self._stop.is_set():
            try:
                frames = self.pipe.wait_for_frames(200)
            except Exception:
                continue
            color = frames.get_color_frame()
            if color:
                ts = time.time()  # epoch seconds
                frm = np.asanyarray(color.get_data())  # BGR
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                self.buffer.append((ts, rgb))

    def get_latest(self):
        if not self.buffer:
            return None, None
        return self.buffer[-1]

    def color_intrinsics_dict(self):
        if self._intrinsics is None:
            return None
        i = self._intrinsics
        return {
            "width": i.width, "height": i.height,
            "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "distortion_model": str(i.model), "coeffs": list(i.coeffs)
        }

    def depth_info_dict(self):
        if not self.enable_depth or self._depth_intrinsics is None:
            return None
        i = self._depth_intrinsics
        return {
            "width": i.width, "height": i.height,
            "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "distortion_model": str(i.model), "coeffs": list(i.coeffs),
            "depth_scale_m": float(self._depth_scale) if self._depth_scale is not None else None
        }

    def stop(self):
        try:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            if self.pipe is not None:
                self.pipe.stop()
        except Exception:
            pass
        log_message("RealSense stopped.")


def save_rs_step(out_dir: Path, idx: int, rs_rgb: np.ndarray, pose6: list, u: float,
                 color_intrinsics: dict, depth_info: dict = None,
                 rs_epoch_s: float | None = None, rs_iso_utc: str | None = None):
    """
    Original RS step saver (kept for backward compatibility).
    Now uses corrected T_be_corr.
    """
    T_be_nom = T_be_from_end_effector(pose6, u)
    T_be_corr = T_be_nom @ DeltaT
    p_end_corr = T_be_corr[0:3, 3]
    R_end_corr = T_be_corr[0:3, 0:3]
    q_end_corr = rotmat_to_quat(R_end_corr)
    corners = compute_gripper_corners_from_T(T_be_corr)
    geom_contact = compute_geom_contact(p_end_corr)

    if rs_epoch_s is None or rs_iso_utc is None:
        rs_epoch_s, rs_iso_utc = utc_now_pair()

    s = f"{idx:02d}"
    if rs_rgb is None:
        rs_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(out_dir / f"step_{s}_rs_rgb.png"), cv2.cvtColor(rs_rgb, cv2.COLOR_RGB2BGR))
    meta = {
        "idx": idx,
        "image_size": [int(rs_rgb.shape[1]), int(rs_rgb.shape[0])],
        "timestamp": {
            "utc": rs_iso_utc,
            "epoch_s": round(float(rs_epoch_s), 6)
        },
        "sensor": "RealSense color",
        "color_intrinsics": color_intrinsics,
        "gripper_opening_m": round(float(u), 5),
        "end_effector": {
            "xyz_m": [round(float(p_end_corr[0]), 5),
                      round(float(p_end_corr[1]), 5),
                      round(float(p_end_corr[2]), 5)],
            "quat_xyzw": [round(float(q_end_corr[0]), 6),
                          round(float(q_end_corr[1]), 6),
                          round(float(q_end_corr[2]), 6),
                          round(float(q_end_corr[3]), 6)],
            "T_be_corr": _tolist4x4(T_be_corr),
            "T_be_nominal": _tolist4x4(T_be_nom),
            "corners": corners,
            "geom_contact": geom_contact
        }
    }
    if depth_info is not None:
        meta["depth_info"] = depth_info
    with open(out_dir / f"step_{s}_rs_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


# ===================== continuous per-frame saver =====================

def save_frame(out_dir: Path, frame_idx: int, frame: dict,
               pose6: list, u: float, cfg: ConfigModel,
               phase: str,
               color_intrinsics: dict | None = None,
               rs_rgb: np.ndarray | None = None,
               epoch_s: float | None = None,
               iso_utc: str | None = None):
    """
    Save a single GelSight (and optional RealSense) frame with full corrected end_effector info.
    Files:
      frame_000001_rgb.png
      frame_000001_depth_raw.npy
      frame_000001_depth_color.png
      [optional] frame_000001_rs_rgb.png
      frame_000001_meta.json
    """
    if epoch_s is None or iso_utc is None:
        epoch_s, iso_utc = utc_now_pair()

    # Nominal and corrected transforms
    T_be_nom = T_be_from_end_effector(pose6, u)
    T_be_corr = T_be_nom @ DeltaT
    p_end_corr = T_be_corr[0:3, 3]
    R_end_corr = T_be_corr[0:3, 0:3]
    q_end_corr = rotmat_to_quat(R_end_corr)
    corners = compute_gripper_corners_from_T(T_be_corr)
    geom_contact = compute_geom_contact(p_end_corr)

    rgb = frame["rgb"]
    depth_raw = frame["depth_raw"]
    depth_color = frame["depth_color"]
    mask = frame.get("mask", None)
    contact_area = int((mask > 0.5).sum()) if mask is not None else 0

    h, w = rgb.shape[:2]
    s = f"{frame_idx:06d}"

    # Save GelSight images
    cv2.imwrite(str(out_dir / f"frame_{s}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(str(out_dir / f"frame_{s}_depth_raw.npy"), depth_raw)
    cv2.imwrite(str(out_dir / f"frame_{s}_depth_color.png"), depth_color)

    # Save RealSense image if provided
    rs_meta = None
    if rs_rgb is not None:
        cv2.imwrite(str(out_dir / f"frame_{s}_rs_rgb.png"), cv2.cvtColor(rs_rgb, cv2.COLOR_RGB2BGR))
        rs_meta = {
            "image_size": [int(rs_rgb.shape[1]), int(rs_rgb.shape[0])],
            "color_intrinsics": color_intrinsics
        }

    meta = {
        "frame_idx": frame_idx,
        "phase": phase,
        "image_size": [int(w), int(h)],
        "timestamp": {
            "utc": iso_utc,
            "epoch_s": round(float(epoch_s), 6)
        },
        "nn_model": str(cfg.nn_model_path),
        "cmap": str(cfg.cmap_txt_path),
        "use_gpu": bool(cfg.use_gpu),
        "gripper_opening_m": round(float(u), 5),
        "end_effector": {
            "xyz_m": [round(float(p_end_corr[0]), 5),
                      round(float(p_end_corr[1]), 5),
                      round(float(p_end_corr[2]), 5)],
            "quat_xyzw": [round(float(q_end_corr[0]), 6),
                          round(float(q_end_corr[1]), 6),
                          round(float(q_end_corr[2]), 6),
                          round(float(q_end_corr[3]), 6)],
            "T_be_corr": _tolist4x4(T_be_corr),
            "T_be_nominal": _tolist4x4(T_be_nom),
            "corners": corners,
            "geom_contact": geom_contact
        },
        "sensor_contact": {
            "contact_area_px": contact_area
        }
    }
    if rs_meta is not None:
        meta["realsense"] = rs_meta

    with open(out_dir / f"frame_{s}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


# ===================== main =====================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Strict-ready GelSight + WidowX capture (saves modified end_effector pose) with global timestamps."
    )
    parser.add_argument("--gs-config", type=str, default=None,
                        help="Path to gsrobotics JSON config. Defaults to package default_config.json.")
    parser.add_argument("--ip", type=str, default="192.168.1.99")
    parser.add_argument("--root-out", type=str, default="scans",
                        help="Root output folder. Relative paths are resolved next to this script.")
    # readiness / timing
    parser.add_argument("--min-warmup", type=float, default=4.0)
    parser.add_argument("--stable-win", type=int, default=8)
    parser.add_argument("--eps-mean", type=float, default=0.002)
    parser.add_argument("--finite-frac", type=float, default=0.95)
    parser.add_argument("--max-ready-wait", type=float, default=45.0)
    # per-phase capture timing
    parser.add_argument("--phase-duration", type=float, default=1.0,
                        help="Duration (s) to log frames in each phase (initial_touch, press, open).")
    # steps
    parser.add_argument("--steps", type=int, default=5)
    # RealSense options
    parser.add_argument("--rs-enable", action="store_true")
    parser.add_argument("--rs-width", type=int, default=640)
    parser.add_argument("--rs-height", type=int, default=480)
    parser.add_argument("--rs-fps", type=int, default=30)
    parser.add_argument("--rs-lock-exposure", action="store_true")
    args = parser.parse_args()

    # config
    cfg_path = args.gs_config if args.gs_config else _pkg_path("default_config.json")
    gs_config = GSConfig(cfg_path)
    cfg = _ensure_paths_in_config(gs_config.config)

    # init GelSight
    log_message("Initializing GelSight pipeline...")
    gs = GelSightPipeline(cfg)
    log_message("Blocking until Reconstruction reports ready ...")
    block_until_reconstruction_ready(gs, post_ready_grace_s=2.0, timeout_s=args.max_ready_wait)
    ready = gs.wait_until_ready(
        min_warmup_s=args.min_warmup, stable_window=args.stable_win,
        eps_mean=args.eps_mean, finite_frac=args.finite_frac, max_wait_s=args.max_ready_wait
    )
    if not ready:
        gs.shutdown()
        raise RuntimeError("GelSight did not become READY (timed out). No motion executed.")

    # outputs
    script_dir = Path(__file__).resolve().parent
    root_out = Path(args.root_out)
    if not root_out.is_absolute():
        root_out = script_dir / root_out
    out_dir = make_session_dir(root_out)
    write_session_meta(out_dir, cfg)
    log_message(f"Output session directory: {out_dir}")

    # RealSense (optional)
    rs_mgr = None
    rs_color_intr = None
    rs_depth_info = None
    if args.rs_enable:
        if not _RS_AVAILABLE:
            log_message("WARNING: --rs-enable set but pyrealsense2 not found; skipping RealSense.")
        else:
            try:
                rs_mgr = RealSenseManager(width=args.rs_width, height=args.rs_height, fps=args.rs_fps,
                                          buffer_size=30, enable_depth=False)
                rs_mgr.start(warmup_frames=30, lock_auto_exposure=args.rs_lock_exposure)
                rs_color_intr = rs_mgr.color_intrinsics_dict()
                rs_depth_info = rs_mgr.depth_info_dict()
                with open(out_dir / "realsense_session_meta.json", "w") as f:
                    json.dump({
                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),
                        "realsense_serial": rs_mgr.serial,
                        "color_mode": {"width": args.rs_width, "height": args.rs_height,
                                       "fps": args.rs_fps, "format": "RGB8 (saved as PNG)"},
                        "exposure_locked": bool(args.rs_lock_exposure)
                    }, f, indent=2)
            except Exception as e:
                log_message(f"WARNING: RealSense failed to initialize: {e}")
                rs_mgr = None

    # robot init
    log_message("Connecting to the arm...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(trossen_arm.Model.wxai_v0,
                     trossen_arm.StandardEndEffector.wxai_v0_follower,
                     args.ip, False)
    ee = driver.get_end_effector()
    ee.t_flange_tool[0] = 0.0
    driver.set_end_effector(ee)
    driver.set_arm_modes(trossen_arm.Mode.position)
    cart = driver.get_cartesian_positions()

    # move to initial, open, approach
    driver.set_arm_positions(np.array([-np.pi/2, 0, 0, 0, 0, 0]), 3.0, True)
    cart = driver.get_cartesian_positions()
    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)
    cart = move_by(driver, cart, [0.0, -0.16, 0.030, 0.0, 0.0, 0.0], goal_time=2.0)

    TOTAL_STEPS = max(1, int(args.steps))
    frame_idx = 0

    for i in range(TOTAL_STEPS):
        step = i + 1
        log_message(f"Step {step}/{TOTAL_STEPS}: sequence (0.016 touch -> 0.015 press -> 0.020 open).")

        # ----- Phase 1: initial_touch at u=0.016 -----
        driver.set_gripper_position(0.016, goal_time=2.0, blocking=True)
        log_message(f"Step {step}: logging phase 'initial_touch' for {args.phase_duration:.2f} s ...")
        t_start = time.time()
        while time.time() - t_start < args.phase_duration:
            out = gs._process_once()
            if out is None:
                continue
            pose6 = driver.get_cartesian_positions()
            u = driver.get_gripper_position()
            epoch_s, iso = utc_now_pair()
            rs_rgb = None
            if rs_mgr is not None:
                _, rs_rgb = rs_mgr.get_latest()
            frame_idx += 1
            save_frame(out_dir, frame_idx, out, pose6, u, cfg,
                       phase="initial_touch",
                       color_intrinsics=rs_color_intr,
                       rs_rgb=rs_rgb,
                       epoch_s=epoch_s,
                       iso_utc=iso)

        # ----- Phase 2: press at u=0.015 -----
        driver.set_gripper_position(0.015, goal_time=2.0, blocking=True)
        log_message(f"Step {step}: logging phase 'press' for {args.phase_duration:.2f} s ...")
        t_start = time.time()
        while time.time() - t_start < args.phase_duration:
            out = gs._process_once()
            if out is None:
                continue
            pose6 = driver.get_cartesian_positions()
            u = driver.get_gripper_position()
            epoch_s, iso = utc_now_pair()
            rs_rgb = None
            if rs_mgr is not None:
                _, rs_rgb = rs_mgr.get_latest()
            frame_idx += 1
            save_frame(out_dir, frame_idx, out, pose6, u, cfg,
                       phase="press",
                       color_intrinsics=rs_color_intr,
                       rs_rgb=rs_rgb,
                       epoch_s=epoch_s,
                       iso_utc=iso)

        # ----- Phase 3: open at u=0.020 -----
        driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)
        log_message(f"Step {step}: logging phase 'open' for {args.phase_duration:.2f} s ...")
        t_start = time.time()
        while time.time() - t_start < args.phase_duration:
            out = gs._process_once()
            if out is None:
                continue
            pose6 = driver.get_cartesian_positions()
            u = driver.get_gripper_position()
            epoch_s, iso = utc_now_pair()
            rs_rgb = None
            if rs_mgr is not None:
                _, rs_rgb = rs_mgr.get_latest()
            frame_idx += 1
            save_frame(out_dir, frame_idx, out, pose6, u, cfg,
                       phase="open",
                       color_intrinsics=rs_color_intr,
                       rs_rgb=rs_rgb,
                       epoch_s=epoch_s,
                       iso_utc=iso)

        # ----- Move down for next step -----
        if i < TOTAL_STEPS - 1:
            cart = move_by(driver, cart, [0.0, 0.0, -0.002, 0.0, 0.0, 0.0], goal_time=2.0)

    # retreat and finish
    log_message("Retreating...")
    cart = move_by(driver, cart, [0.0, 0.16, 0.050, 0.0, 0.0, 0.0], goal_time=2.0)
    cart = move_by(driver, cart, [0.0, 0.0, -0.02, 0.0, 0.0, 0.0], goal_time=2.0)
    log_message("Returning joints to zero...")
    driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float), 3.0, True)

    if rs_mgr is not None:
        rs_mgr.stop()
    gs.shutdown()
    log_message(f"Done. Frames saved in: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        sys.exit(1)
