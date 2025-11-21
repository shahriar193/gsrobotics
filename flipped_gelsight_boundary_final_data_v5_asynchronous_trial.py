#!/usr/bin/env python3
# capture_grips_demo_match_async_depth.py
# Continuous GelSight + WidowX capture with modified end_effector pose.
#
# NEW BEHAVIOR:
#   - GelSight RGB + robot pose + gripper + RealSense color are saved immediately.
#   - Depth estimation is done asynchronously in separate worker threads.
#
# Per vertical step:
#   - u = 0.016  (initial_touch phase, log frames)
#   - u = 0.015  (press phase, log frames)
#   - u = 0.020  (open phase, log frames)
#
# For every logged frame (IMMEDIATE save):
#   - Corrected MODIFIED end_effector pose (T_be_corr = T_be_nom @ DeltaT)
#   - 4 gripper corner positions in BASE frame (from fixed offsets)
#   - Geometric contact vs boundary left edge x(z)
#   - GelSight RGB
#   - RealSense RGB (if enabled), paired by timestamp (closest RS to GS)
#   - Timestamps: gs_epoch_s, rs_epoch_s, utc string
#
# For every logged frame (ASYNC save by depth workers):
#   - GelSight depth_raw (npy)
#   - GelSight depth_color (png)
#   - depth-specific metadata in frame_XXXXXX_depth_meta.json
#     (depth_ready, depth stats, sensor contact area)

import os, sys, time, json, math, threading, collections, queue
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import cv2

# ---- gsrobotics ----
from gsrobotics.config import ConfigModel, GSConfig
from gsrobotics.utilities.image_processing import (
    apply_cmap, color_map_from_txt, normalize_array, trim_outliers
)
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
#   p_end_nom = p_ee + R_ee @ [ -Lx, (Ly0 + u), Lz ]
#   Then corrected:
#     T_be_corr = T_be_nom @ DeltaT
#
# Calibrated offsets (update if hardware changes):
Lx  = 0.06950 - 0.083     # [m] along -X_ee from STOCK EE origin to modified EE line
Ly0 = 0.02300 - 0.0199    # [m] baseline Y_ee offset when u=0
Lz  = 0.0                 # [m] baseline Z_ee offset

# Gripper contact patch dimensions (meters, in modified EE local frame):
# Local frame (center of contact patch):
#   left  = x - GRIPPER_W_X/2
#   right = x + GRIPPER_W_X/2
#   top   = z + GRIPPER_H_Z/2
#   bottom= z - GRIPPER_H_Z/2
GRIPPER_W_X = 0.02525     # 25.25 mm along local X
GRIPPER_H_Z = 0.02075     # 20.75 mm along local Z
HALF_W_X    = GRIPPER_W_X / 2.0
HALF_H_Z    = GRIPPER_H_Z / 2.0

# DeltaT from camera-based end correction (update if you recalibrate).
DeltaT = np.array([
    [ 0.999582, -0.028879, -0.001583,  0.002955],
    [ 0.028909,  0.999303,  0.023615,  0.00007 ],
    [ 0.0009,   -0.023651,  0.99972,  -0.002194],
    [ 0.,        0.,        0.,        1.      ],
], dtype=float)

# Boundary rectangle in BASE frame (meters), updated version.
# Use the LEFT EDGE (positive x side), rows 0 and 3.
# BND_BASE = np.array([
#     [ 0.01897, -0.43298,  0.18719],  # top left
#     [-0.01945, -0.43052,  0.18701],  # top right
#     [-0.01755, -0.41153,  0.03899],  # bottom right
#     [ 0.02087, -0.41399,  0.03916],  # bottom left
# ], dtype=np.float64)

BND_BASE = np.array([
    [ 0.02038, -0.43042,  0.18149],
    [-0.01811, -0.42951,  0.18129],
    [-0.01699, -0.41525,  0.03272],
    [ 0.0215,  -0.41615,  0.03293],
], dtype=np.float64)

# ------------------- basic rot/quat helpers -------------------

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
    z = cr2*cp2*sy2 - sr2*sp2*sy2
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


# ------------------- modified EE pose helpers -------------------

def modified_end_effector_from_pose6_and_u(pose6, u):
    """
    pose6: [x,y,z, rx,ry,rz] in BASE frame (m, rad) for STOCK EE origin.
    u    : gripper opening [m].
    returns: (p_end_nom[3], q_nom[4], R_ee[3x3]) for the NOMINAL modified EE center
             BEFORE applying DeltaT.
    """
    x, y, z, rx, ry, rz = [float(v) for v in pose6]
    p_ee = np.array([x, y, z], dtype=float)
    R_ee = rpy_to_rotmat(rx, ry, rz)
    q_nom = rpy_to_quat(rx, ry, rz)
    v_end_ee = np.array([-Lx, (Ly0 + float(u)), Lz], dtype=float)
    p_end_nom = p_ee + R_ee @ v_end_ee
    return p_end_nom, q_nom, R_ee


def T_be_from_end_effector(pose6, u):
    """Return T_be_nom (4x4) where 'e' is the NOMINAL MODIFIED end_effector center (before DeltaT)."""
    p_end_nom, _, R_ee = modified_end_effector_from_pose6_and_u(pose6, u)
    T = np.eye(4, dtype=float)
    T[0:3, 0:3] = R_ee
    T[0:3, 3]   = p_end_nom
    return T


# ------------------- boundary model x(z) from left edge -------------------

def _fit_boundary_line_x_of_z():
    """
    Use left edge: bottom-left (index 3) and top-left (index 0) boundary points.
    Define x(z) = a*z + b in BASE frame.
    """
    p_bl = BND_BASE[3]  # bottom-left
    p_tl = BND_BASE[0]  # top-left
    x1, z1 = float(p_bl[0]), float(p_bl[2])
    x2, z2 = float(p_tl[0]), float(p_tl[2])
    if abs(z2 - z1) < 1e-9:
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
    relative to the boundary left edge x(z).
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


# ------------------- 4 gripper corners (local offset only) -------------------

def compute_gripper_corners_from_T(T_be_corr):
    """
    Compute the 4 gripper corner positions in BASE frame from corrected T_be.
    Offsets are defined in the modified EE local frame (center):
      top_left:     (-HALF_W_X, 0, +HALF_H_Z)
      top_right:    (+HALF_W_X, 0, +HALF_H_Z)
      bottom_right: (+HALF_W_X, 0, -HALF_H_Z)
      bottom_left:  (-HALF_W_X, 0, -HALF_H_Z)

    The orientation of all corners is the same as the EE center
    (we only apply translation via R @ offset).
    """
    R = T_be_corr[0:3, 0:3]
    p = T_be_corr[0:3, 3]
    corners_local = {
        "top_left":     np.array([-HALF_W_X, 0.0, +HALF_H_Z], dtype=float),
        "top_right":    np.array([+HALF_W_X, 0.0, +HALF_H_Z], dtype=float),
        "bottom_right": np.array([+HALF_W_X, 0.0, -HALF_H_Z], dtype=float),
        "bottom_left":  np.array([-HALF_W_X, 0.0, -HALF_H_Z], dtype=float),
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


def _tolist4x4(T):
    return [[float(T[i, j]) for j in range(4)] for i in range(4)]


# ===================== GelSight pipeline =====================

class GelSightPipeline:
    """
    Manages the GelSight camera and an internal Reconstruction3D for readiness checks.
    For logging, we use capture_rgb() only; depth is done async by workers.
    """
    def __init__(self, cfg: ConfigModel):
        self.cfg = _ensure_paths_in_config(cfg)
        # This recon is used for readiness checks only.
        self.recon = Reconstruction3D(self.cfg.camera_width, self.cfg.camera_height, use_gpu=self.cfg.use_gpu)
        if self.recon.load_nn(self.cfg.nn_model_path) is None:
            raise RuntimeError(f"Failed to load model at: {self.cfg.nn_model_path}")
        self.cmap = color_map_from_txt(self.cfg.cmap_txt_path, is_bgr=self.cfg.cmap_in_BGR_format)
        self.cam = GelSightMini(target_width=self.cfg.camera_width, target_height=self.cfg.camera_height)
        devices = self.cam.get_device_list()
        log_message(f"Available camera devices: {devices}")
        self.cam.select_device(self.cfg.default_camera_index)
        self.cam.start()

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

    def capture_rgb(self):
        """
        Capture a single GelSight RGB frame (no depth).
        Returns dict with:
          - rgb: uint8 RGB
          - gs_epoch_s: float timestamp (time.time())
        """
        t_gs = time.time()
        frm = self.cam.update(dt=0)
        if frm is None:
            return None
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        # Fix orientation: vertical flip to match physical sensor
        rgb = cv2.flip(rgb, 0)
        return {
            "rgb": rgb.astype(np.uint8),
            "gs_epoch_s": float(t_gs),
        }

    def _process_once(self):
        """
        OLD synchronous pipeline: used only for readiness checks.
        Capture RGB and run depthmap to verify reconstruction stability.
        """
        t_gs = time.time()
        frm = self.cam.update(dt=0)
        if frm is None:
            return None
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        rgb = cv2.flip(rgb, 0)

        depth_map, contact_mask, gx, gy = self.recon.get_depthmap(
            image=rgb, markers_threshold=(self.cfg.marker_mask_min, self.cfg.marker_mask_max)
        )
        if depth_map is None:
            return None
        if not np.isfinite(depth_map).any():
            return None

        return {
            "rgb": rgb.astype(np.uint8),
            "depth_raw": depth_map.astype(np.float32),
            "mask": contact_mask,
            "gs_epoch_s": float(t_gs),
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
        """
        Strict readiness gate using synchronous RGB+depth to ensure the sensor & reconstruction
        are stable before motion.
        """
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


def block_until_reconstruction_ready(gs: GelSightPipeline, post_ready_grace_s=2.0, timeout_s=90.0):
    """
    Extra guard: wait until reconstruction produces stable finite depth for a short window.
    """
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


# ===================== RealSense helpers (optional, COLOR ONLY) =====================

class RealSenseManager:
    def __init__(self, width=640, height=480, fps=30, buffer_size=30, enable_depth=False):
        if not _RS_AVAILABLE:
            raise RuntimeError("pyrealsense2 not available. Install librealsense and pyrealsense2.")
        self.width = width; self.height = height; self.fps = fps
        self.enable_depth = enable_depth
        self.buffer = collections.deque(maxlen=buffer_size)  # (ts, rgb)
        self.pipe = None; self.profile = None; self.serial = None
        self._stop = threading.Event(); self._thread = None
        self._intrinsics = None
        self._depth_intrinsics = None
        self._depth_scale = None

    def start(self, warmup_frames=30, lock_auto_exposure=False):
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        # enable_depth is False by design (color only) per your request
        self.pipe = rs.pipeline()
        self.profile = self.pipe.start(cfg)
        dev = self.profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)
        cprof = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self._intrinsics = cprof.get_intrinsics()
        if lock_auto_exposure:
            try:
                color_sensor = dev.query_sensors()[1] if len(dev.query_sensors()) > 1 else dev.query_sensors()[0]
                if color_sensor.supports(rs.option.enable_auto_exposure):
                    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
            except Exception as e:
                log_message(f"RealSense exposure lock not applied: {e}")
        # burn warmup frames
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
                ts = time.time()
                frm = np.asanyarray(color.get_data())  # BGR
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                self.buffer.append((ts, rgb))

    def get_closest(self, t_target, max_dt=None):
        """
        Return (ts, rgb) from buffer whose timestamp is closest to t_target.
        If max_dt is not None, only return if |ts - t_target| <= max_dt, else (None, None).
        """
        if not self.buffer:
            return None, None
        best_ts = None
        best_rgb = None
        best_diff = float("inf")
        for ts, rgb in self.buffer:
            diff = abs(ts - t_target)
            if diff < best_diff:
                best_diff = diff
                best_ts = ts
                best_rgb = rgb
        if max_dt is not None and best_diff > max_dt:
            return None, None
        return best_ts, best_rgb

    def color_intrinsics_dict(self):
        if self._intrinsics is None:
            return None
        i = self._intrinsics
        return {
            "width": i.width, "height": i.height,
            "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "distortion_model": str(i.model), "coeffs": list(i.coeffs)
        }

    def ensure_one_frame(self, timeout_s=5.0):
        """Block until at least one frame is available or timeout."""
        t0 = time.time()
        while True:
            if self.buffer:
                return True
            if time.time() - t0 > timeout_s:
                return False
            try:
                frames = self.pipe.wait_for_frames(500)
                color = frames.get_color_frame()
                if color:
                    ts = time.time()
                    frm = np.asanyarray(color.get_data())
                    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                    self.buffer.append((ts, rgb))
            except Exception:
                pass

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


# ===================== session + per-frame saving =====================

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
        "async_depth": True,
        "depth_meta_split": True  # depth has its own frame_XXXXXX_depth_meta.json
    }
    with open(out_dir / "session_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def save_rgb_and_meta(out_dir: Path, frame_idx: int,
                      rgb: np.ndarray,
                      pose6: list, u: float,
                      cfg: ConfigModel,
                      phase: str,
                      color_intrinsics: dict | None = None,
                      rs_rgb: np.ndarray | None = None,
                      gs_epoch_s: float | None = None,
                      rs_epoch_s: float | None = None):
    """
    Save GelSight RGB + RealSense RGB (optional) and base metadata.
    No depth is saved here; depth will be saved later in a separate file.
    """
    if gs_epoch_s is None:
        gs_epoch_s = time.time()
    iso_utc = datetime.fromtimestamp(gs_epoch_s, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")

    # Nominal and corrected transforms
    T_be_nom = T_be_from_end_effector(pose6, u)
    T_be_corr = T_be_nom @ DeltaT
    p_end_corr = T_be_corr[0:3, 3]
    R_end_corr = T_be_corr[0:3, 0:3]
    q_end_corr = rotmat_to_quat(R_end_corr)
    corners = compute_gripper_corners_from_T(T_be_corr)
    geom_contact = compute_geom_contact(p_end_corr)

    h, w = rgb.shape[:2]
    s = f"{frame_idx:06d}"

    # Save GelSight RGB image
    cv2.imwrite(str(out_dir / f"frame_{s}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Save RealSense image if provided
    rs_meta = None
    if rs_rgb is not None:
        cv2.imwrite(str(out_dir / f"frame_{s}_rs_rgb.png"), cv2.cvtColor(rs_rgb, cv2.COLOR_RGB2BGR))
        rs_meta = {
            "image_size": [int(rs_rgb.shape[1]), int(rs_rgb.shape[0])],
            "color_intrinsics": color_intrinsics,
            "rs_epoch_s": round(float(rs_epoch_s), 6) if rs_epoch_s is not None else None
        }

    # Base meta (no depth yet)
    meta = {
        "frame_idx": frame_idx,
        "phase": phase,
        "image_size": [int(w), int(h)],
        "timestamp": {
            "utc": iso_utc,
            "gs_epoch_s": round(float(gs_epoch_s), 6),
            "rs_epoch_s": round(float(rs_epoch_s), 6) if rs_epoch_s is not None else None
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
        # Depth is not yet ready at this stage; will be in depth_meta
        "depth_ready": False
    }
    if rs_meta is not None:
        meta["realsense"] = rs_meta

    with open(out_dir / f"frame_{s}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def save_depth_and_meta(out_dir: Path, frame_idx: int,
                        depth_raw: np.ndarray,
                        depth_color: np.ndarray,
                        mask: np.ndarray | None):
    """
    Save depth_raw.npy, depth_color.png, and a separate depth_meta JSON.
    """
    s = f"{frame_idx:06d}"
    depth_path = out_dir / f"frame_{s}_depth_raw.npy"
    depth_color_path = out_dir / f"frame_{s}_depth_color.png"
    np.save(str(depth_path), depth_raw.astype(np.float32))
    cv2.imwrite(str(depth_color_path), depth_color.astype(np.uint8))

    # Depth stats
    finite_mask = np.isfinite(depth_raw)
    finite_frac = float(finite_mask.mean()) if depth_raw.size > 0 else 0.0
    if finite_mask.any():
        d_min = float(depth_raw[finite_mask].min())
        d_max = float(depth_raw[finite_mask].max())
    else:
        d_min, d_max = float("nan"), float("nan")

    contact_area = None
    if mask is not None:
        # assume mask in [0,1]; threshold at 0.5
        contact_area = int((mask > 0.5).sum())

    depth_meta = {
        "frame_idx": frame_idx,
        "depth_ready": True,
        "depth_files": {
            "depth_raw": f"frame_{s}_depth_raw.npy",
            "depth_color": f"frame_{s}_depth_color.png"
        },
        "depth_stats": {
            "finite_fraction": finite_frac,
            "min": d_min,
            "max": d_max
        },
        "sensor_contact": {
            "contact_area_px": contact_area
        }
    }

    # Write depth meta separately
    with open(out_dir / f"frame_{s}_depth_meta.json", "w") as f:
        json.dump(depth_meta, f, indent=2)


# ===================== ASYNC DEPTH WORKERS =====================

class DepthWorker(threading.Thread):
    """
    Asynchronous depth estimation worker.

    Each worker:
      - Has its own Reconstruction3D and colormap.
      - Consumes items of the form:
          {
            "frame_idx": int,
            "rgb": np.ndarray,
            "gs_epoch_s": float,
          }
      - Saves depth_raw.npy, depth_color.png, frame_XXXXXX_depth_meta.json
    """
    def __init__(self, worker_id: int, cfg: ConfigModel,
                 depth_queue: "queue.Queue", out_dir: Path):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.cfg = _ensure_paths_in_config(cfg)
        self.depth_queue = depth_queue
        self.out_dir = out_dir

        # Separate Reconstruction3D per worker (GPU contention possible if many workers).
        self.recon = Reconstruction3D(self.cfg.camera_width, self.cfg.camera_height, use_gpu=self.cfg.use_gpu)
        if self.recon.load_nn(self.cfg.nn_model_path) is None:
            raise RuntimeError(f"[DepthWorker {self.worker_id}] Failed to load model at: {self.cfg.nn_model_path}")
        self.cmap = color_map_from_txt(self.cfg.cmap_txt_path, is_bgr=self.cfg.cmap_in_BGR_format)

    def run(self):
        log_message(f"[DepthWorker {self.worker_id}] started.")
        while True:
            item = self.depth_queue.get()
            if item is None:
                # Sentinel: terminate this worker
                self.depth_queue.task_done()
                log_message(f"[DepthWorker {self.worker_id}] received sentinel, exiting.")
                break
            try:
                frame_idx = item["frame_idx"]
                rgb = item["rgb"]  # RGB uint8
                # gs_epoch_s = item["gs_epoch_s"]  # available if needed for future use

                depth_map, contact_mask, gx, gy = self.recon.get_depthmap(
                    image=rgb,
                    markers_threshold=(self.cfg.marker_mask_min, self.cfg.marker_mask_max)
                )
                if depth_map is None or not np.isfinite(depth_map).any():
                    # Still write a minimal meta indicating failure
                    log_message(f"[DepthWorker {self.worker_id}] depth failed for frame {frame_idx}.")
                    save_depth_and_meta(self.out_dir, frame_idx,
                                        depth_raw=np.full_like(rgb[...,0], np.nan, dtype=np.float32),
                                        depth_color=np.zeros((rgb.shape[0], rgb.shape[1], 3), dtype=np.uint8),
                                        mask=None)
                else:
                    depth_trim = trim_outliers(depth_map, 1, 99)
                    depth_norm = normalize_array(depth_trim, min_divider=10)
                    depth_rgb  = apply_cmap(depth_norm, self.cmap)
                    save_depth_and_meta(self.out_dir, frame_idx,
                                        depth_raw=depth_map.astype(np.float32),
                                        depth_color=depth_rgb.astype(np.uint8),
                                        mask=contact_mask)
            except Exception as e:
                log_message(f"[DepthWorker {self.worker_id}] ERROR: {e}")
            finally:
                self.depth_queue.task_done()


# ===================== main =====================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Continuous GelSight + WidowX capture (modified EE pose + corners + boundary contact) "
                    "with async depth estimation."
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
    parser.add_argument("--steps", type=int, default=2)
    # depth workers
    parser.add_argument("--depth-workers", type=int, default=2,
                        help="Number of async depth worker threads.")
    # RealSense options (COLOR ONLY)
    parser.add_argument("--rs-enable", action="store_true")
    parser.add_argument("--rs-width", type=int, default=640)
    parser.add_argument("--rs-height", type=int, default=480)
    parser.add_argument("--rs-fps", type=int, default=30)
    parser.add_argument("--rs-lock-exposure", action="store_true")
    parser.add_argument("--rs-max-dt", type=float, default=None,
                        help="Max allowed |rs_epoch_s - gs_epoch_s| (s) for pairing. None = no limit.")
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

    # RealSense (optional, color only)
    rs_mgr = None
    rs_color_intr = None
    if args.rs_enable:
        if not _RS_AVAILABLE:
            log_message("WARNING: --rs-enable set but pyrealsense2 not found; skipping RealSense.")
        else:
            try:
                rs_mgr = RealSenseManager(width=args.rs_width, height=args.rs_height, fps=args.rs_fps,
                                          buffer_size=30, enable_depth=False)
                rs_mgr.start(warmup_frames=30, lock_auto_exposure=args.rs_lock_exposure)
                rs_color_intr = rs_mgr.color_intrinsics_dict()
                ok = rs_mgr.ensure_one_frame(timeout_s=5.0)
                if not ok:
                    log_message("WARNING: RealSense did not produce frames in time; RS images may be missing.")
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

    # depth workers + queue
    depth_queue = queue.Queue(maxsize=500)
    depth_workers = []
    num_workers = max(1, int(args.depth_workers))
    for wid in range(num_workers):
        worker = DepthWorker(wid, cfg, depth_queue, out_dir)
        worker.start()
        depth_workers.append(worker)

    # robot init
    log_message("Connecting to the arm...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(trossen_arm.Model.wxai_v0,
                     trossen_arm.StandardEndEffector.wxai_v0_follower,
                     args.ip, False)
    ee = driver.get_end_effector()
    # ensure ee offset is zeroed on X
    ee.t_flange_tool[0] = 0.0
    driver.set_end_effector(ee)
    driver.set_arm_modes(trossen_arm.Mode.position)
    cart = driver.get_cartesian_positions()

    # move to initial, open, approach
    driver.set_arm_positions(np.array([-np.pi/2, 0, 0, 0, 0, 0]), 3.0, True)
    cart = driver.get_cartesian_positions()
    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)
    cart = move_by(driver, cart, [0.0, -0.17, 0.022, 0.0, 0.0, 0.0], goal_time=2.0)

    TOTAL_STEPS = max(1, int(args.steps))
    frame_idx = 0

    def log_phase(phase_name: str, target_u: float):
        nonlocal frame_idx, cart
        # Move gripper to target opening (blocking)
        driver.set_gripper_position(target_u, goal_time=2.0, blocking=True)
        log_message(f"Logging phase '{phase_name}' at u={target_u:.3f} for {args.phase_duration:.2f} s ...")
        t_start = time.time()
        while time.time() - t_start < args.phase_duration:
            # Capture GelSight RGB (fast)
            gs_out = gs.capture_rgb()
            if gs_out is None:
                continue
            rgb = gs_out["rgb"]
            gs_t = float(gs_out["gs_epoch_s"])

            # Robot state
            pose6 = driver.get_cartesian_positions()
            u = driver.get_gripper_position()

            # RealSense pairing (optional)
            rs_t, rs_rgb = None, None
            if rs_mgr is not None:
                rs_t, rs_rgb = rs_mgr.get_closest(gs_t, max_dt=args.rs_max_dt)

            # Increment frame index
            frame_idx += 1

            # Immediate RGB + meta save (no depth)
            save_rgb_and_meta(
                out_dir=out_dir,
                frame_idx=frame_idx,
                rgb=rgb,
                pose6=pose6,
                u=u,
                cfg=cfg,
                phase=phase_name,
                color_intrinsics=rs_color_intr,
                rs_rgb=rs_rgb,
                gs_epoch_s=gs_t,
                rs_epoch_s=rs_t
            )

            # Enqueue depth job
            try:
                depth_queue.put_nowait({
                    "frame_idx": frame_idx,
                    "rgb": rgb,
                    "gs_epoch_s": gs_t
                })
            except queue.Full:
                # If queue is full, drop oldest behavior (or simply skip).
                log_message("WARNING: depth_queue is full; dropping depth job for frame "
                            f"{frame_idx:06d}.")

    # main sequence of steps
    for i in range(TOTAL_STEPS):
        step = i + 1
        log_message(f"Step {step}/{TOTAL_STEPS}: sequence (0.016 initial_touch -> 0.015 press -> 0.020 open).")

        # Phase 1: initial_touch at u=0.016
        log_phase("initial_touch", 0.017)

        # Phase 2: press at u=0.015
        log_phase("press", 0.016)

        # Phase 3: open at u=0.020
        log_phase("open", 0.020)

        # Move down for next step
        if i < TOTAL_STEPS - 1:
            cart = move_by(driver, cart, [0.0, 0.0, -0.002, 0.0, 0.0, 0.0], goal_time=2.0)

    # retreat and finish
    log_message("Retreating...")
    cart = move_by(driver, cart, [0.0, 0.16, 0.080, 0.0, 0.0, 0.0], goal_time=2.0)
    cart = move_by(driver, cart, [0.0, 0.0, -0.02, 0.0, 0.0, 0.0], goal_time=2.0)
    log_message("Returning joints to zero...")
    driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float), 3.0, True)

    # Stop RealSense
    if rs_mgr is not None:
        rs_mgr.stop()

    # Signal depth workers to stop (sentinels)
    log_message("Waiting for depth workers to finish outstanding jobs...")
    for _ in depth_workers:
        depth_queue.put(None)
    depth_queue.join()
    for w in depth_workers:
        w.join(timeout=2.0)
    log_message("All depth workers joined.")

    # Shutdown GelSight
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
