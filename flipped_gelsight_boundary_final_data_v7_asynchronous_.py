#!/usr/bin/env python3
# flipped_gelsight_boundary_final_data_v7_asynchronous_calibrated.py
#
# Two-phase pipeline:
#   (A) Calibration phase (no robot motion):
#       - Use GelSightMini + Reconstruction3D synchronously.
#       - Capture calibration RGB frames (no contact) -> save to calib/ folder.
#       - Feed them into recon.get_depthmap(...) until depth is stable
#         (similar logic to previous wait_until_ready).
#       - Returns a *calibrated* Reconstruction3D instance.
#
#   (B) Experiment phase (robot motion, async depth):
#       - Start GelSightGrabber (continuous RGB).
#       - Start ONE DepthWorker that reuses the calibrated Reconstruction3D.
#       - Optional RealSenseGrabber for color frames.
#       - Connect to WidowX arm and run steps:
#           * initial_touch: u = 0.016
#           * press:        u = 0.015
#           * open:         u = 0.020
#       - For each snapshot:
#           * Save GelSight RGB + optional RealSense RGB [+ meta JSON].
#           * Enqueue a depth job for that RGB (async).
#
# Result per frame_idx:
#   frame_XXXXXX_rgb.png         (GelSight)
#   frame_XXXXXX_rs_rgb.png      (optional RealSense)
#   frame_XXXXXX_meta.json       (pose, T_be_corr, corners, boundary contact)
#   frame_XXXXXX_depth_raw.npy   (depth map, async)
#   frame_XXXXXX_depth_color.png (colored depth, async)
#   frame_XXXXXX_depth_meta.json (depth stats, async)

import os, sys, time, json, math, threading, queue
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

Lx  = 0.06950 - 0.083     # [m] along -X_ee from STOCK EE origin to modified EE line
Ly0 = 0.02300 - 0.0199    # [m] baseline Y_ee offset when u=0
Lz  = 0.0                 # [m] baseline Z_ee offset

GRIPPER_W_X = 0.02525     # 25.25 mm along local X
GRIPPER_H_Z = 0.02075     # 20.75 mm along local Z
HALF_W_X    = GRIPPER_W_X / 2.0
HALF_H_Z    = GRIPPER_H_Z / 2.0

DeltaT = np.array([
    [ 0.999582, -0.028879, -0.001583,  0.002955],
    [ 0.028909,  0.999303,  0.023615,  0.00007 ],
    [ 0.0009,   -0.023651,  0.99972,  -0.002194],
    [ 0.,        0.,        0.,        1.      ],
], dtype=float)

# Boundary rectangle (BASE frame)
BND_BASE = np.array([
    [ 0.01897, -0.43298,  0.18719],  # top left
    [-0.01945, -0.43052,  0.18701],  # top right
    [-0.01755, -0.41153,  0.03899],  # bottom right
    [ 0.02087, -0.41399,  0.03916],  # bottom left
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

    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm > 0.0:
        x /= norm; y /= norm; z /= norm; w /= norm
    return (x, y, z, w)


# ------------------- modified EE pose helpers -------------------

def modified_end_effector_from_pose6_and_u(pose6, u):
    """
    pose6: [x,y,z, rx,ry,rz] in BASE frame (m, rad) for STOCK EE origin.
    u    : gripper opening [m].
    returns: (p_end_nom[3], q_nom[4], R_ee[3x3]) for the NOMINAL modified EE center (before DeltaT).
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


# ------------------- 4 gripper corners -------------------

def compute_gripper_corners_from_T(T_be_corr):
    """
    Compute the 4 gripper corner positions in BASE frame from corrected T_be.
    Offsets in modified EE local frame:
      top_left:     (-HALF_W_X, 0, +HALF_H_Z)
      top_right:    (+HALF_W_X, 0, +HALF_H_Z)
      bottom_right: (+HALF_W_X, 0, -HALF_H_Z)
      bottom_left:  (-HALF_W_X, 0, -HALF_H_Z)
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


# ===================== calibration phase (synchronous) =====================

def run_gelsight_calibration(
    cfg: ConfigModel,
    out_dir: Path,
    min_calib_frames: int = 30,
    stable_window: int = 8,
    finite_frac_thresh: float = 0.95,
    eps_mean: float = 0.001,
    max_wait_s: float = 60.0
) -> Reconstruction3D:
    """
    Use a temporary GelSightMini + Reconstruction3D to:
      - Capture calibration RGB frames with NO contact.
      - Feed them through get_depthmap(...) until depth is stable.
      - Save calibration RGB to out_dir / 'calib'.
      - Return the calibrated Reconstruction3D instance (for later async use).

    Robot must NOT move during this phase.
    """
    cfg = _ensure_paths_in_config(cfg)
    calib_dir = out_dir / "calib"
    calib_dir.mkdir(exist_ok=True, parents=True)

    log_message("Calibration: initializing GelSightMini (synchronous)...")
    cam = GelSightMini(
        target_width=cfg.camera_width,
        target_height=cfg.camera_height
    )
    devices = cam.get_device_list()
    log_message(f"Calibration: GelSight devices: {devices}")
    cam.select_device(cfg.default_camera_index)
    cam.start()

    log_message("Calibration: initializing Reconstruction3D...")
    recon = Reconstruction3D(cfg.camera_width, cfg.camera_height, use_gpu=cfg.use_gpu)
    if recon.load_nn(cfg.nn_model_path) is None:
        raise RuntimeError(f"Calibration: failed to load model at: {cfg.nn_model_path}")
    cmap = color_map_from_txt(cfg.cmap_txt_path, is_bgr=cfg.cmap_in_BGR_format)

    t0 = time.time()
    depths = []
    depth_times = []
    calib_count = 0
    ready = False

    log_message("Calibration: starting; DO NOT TOUCH the sensor...")
    while True:
        now = time.time()
        if now - t0 > max_wait_s:
            log_message("Calibration: TIMED OUT; depth may not be fully stabilized.")
            break

        frm = cam.update(dt=0)
        if frm is None:
            continue
        rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
        rgb = cv2.flip(rgb, 0)

        calib_count += 1
        # save calibration RGB
        s = f"{calib_count:04d}"
        cv2.imwrite(str(calib_dir / f"calib_{s}_rgb.png"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        try:
            depth_map, contact_mask, gx, gy = recon.get_depthmap(
                image=rgb,
                markers_threshold=(cfg.marker_mask_min, cfg.marker_mask_max)
            )
        except Exception as e:
            log_message(f"Calibration: get_depthmap ERROR: {e}")
            depths.clear()
            depth_times.clear()
            continue

        if depth_map is None or not np.isfinite(depth_map).any():
            depths.clear()
            depth_times.clear()
            continue

        finite_frac = float(np.isfinite(depth_map).mean())
        if finite_frac < finite_frac_thresh:
            depths.clear()
            depth_times.clear()
            continue

        depths.append(depth_map.copy())
        depth_times.append(now)
        if len(depths) > stable_window:
            depths.pop(0)
            depth_times.pop(0)

        if len(depths) >= stable_window and calib_count >= min_calib_frames:
            diffs = [
                float(np.nanmean(np.abs(depths[k] - depths[k - 1])))
                for k in range(1, len(depths))
            ]
            mean_diff = float(np.nanmean(diffs))
            log_message(f"Calibration: finite={finite_frac:.2f}, win={len(depths)}/{stable_window}, meanΔ={mean_diff:.5f} m")
            if mean_diff < eps_mean:
                ready = True
                log_message("Calibration: depth stable window satisfied; sensor ready.")
                break

    # Grace period, optional
    time.sleep(1.0)

    # Save calibration meta
    calib_meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),
        "min_calib_frames": int(min_calib_frames),
        "stable_window": int(stable_window),
        "finite_frac_thresh": float(finite_frac_thresh),
        "eps_mean": float(eps_mean),
        "max_wait_s": float(max_wait_s),
        "calib_frames_captured": int(calib_count),
        "ready": bool(ready)
    }
    with open(calib_dir / "calibration_meta.json", "w") as f:
        json.dump(calib_meta, f, indent=2)

    # Clean up calibration camera
    try:
        if cam.camera is not None:
            cam.camera.release()
    except Exception:
        pass
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    if not ready:
        log_message("Calibration: WARNING – depth not fully stabilized; proceeding anyway (depth may be less reliable).")

    # Return calibrated recon (to be used by the async DepthWorker)
    return recon


# ===================== GelSight Grabber (continuous RGB) =====================

class GelSightGrabber(threading.Thread):
    """
    Continuous GelSight RGB grabber.
    - Uses GelSightMini to continuously grab frames.
    - Keeps the latest (timestamp, RGB) in memory.
    """

    def __init__(self, cfg: ConfigModel):
        super().__init__(daemon=True)
        self.cfg = _ensure_paths_in_config(cfg)
        self.cam = GelSightMini(
            target_width=self.cfg.camera_width,
            target_height=self.cfg.camera_height
        )
        devices = self.cam.get_device_list()
        log_message(f"GelSightGrabber: devices: {devices}")
        self.cam.select_device(self.cfg.default_camera_index)
        self.cam.start()

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_ts = None
        self._latest_rgb = None

    def run(self):
        log_message("GelSightGrabber: started.")
        while not self._stop.is_set():
            frm = self.cam.update(dt=0)
            if frm is None:
                continue
            t = time.time()
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            rgb = cv2.flip(rgb, 0)
            with self._lock:
                self._latest_ts = float(t)
                self._latest_rgb = rgb
        log_message("GelSightGrabber: stopped.")

    def get_latest(self):
        with self._lock:
            if self._latest_ts is None or self._latest_rgb is None:
                return None, None
            return self._latest_ts, self._latest_rgb.copy()

    def stop(self):
        self._stop.set()
        try:
            self.join(timeout=2.0)
        except Exception:
            pass
        try:
            if self.cam.camera is not None:
                self.cam.camera.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


# ===================== RealSense Grabber (optional, continuous RGB) =====================

class RealSenseGrabber(threading.Thread):
    def __init__(self, width=640, height=480, fps=30, lock_auto_exposure=False):
        super().__init__(daemon=True)
        if not _RS_AVAILABLE:
            raise RuntimeError("pyrealsense2 not available.")
        self.width = width
        self.height = height
        self.fps = fps
        self.lock_auto_exposure = lock_auto_exposure

        self.pipe = rs.pipeline()
        self.profile = None
        self.serial = None
        self._intrinsics = None

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_ts = None
        self._latest_rgb = None

    def start_pipeline(self, warmup_frames=30):
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.profile = self.pipe.start(cfg)
        dev = self.profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)
        cprof = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self._intrinsics = cprof.get_intrinsics()

        if self.lock_auto_exposure:
            try:
                color_sensor = dev.query_sensors()[1] if len(dev.query_sensors()) > 1 else dev.query_sensors()[0]
                if color_sensor.supports(rs.option.enable_auto_exposure):
                    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
            except Exception as e:
                log_message(f"RealSenseGrabber: exposure lock not applied: {e}")

        # burn warmup frames
        for _ in range(max(0, warmup_frames)):
            try:
                frames = self.pipe.wait_for_frames(500)
                _ = frames.get_color_frame()
            except Exception:
                pass

    def run(self):
        log_message("RealSenseGrabber: started.")
        while not self._stop.is_set():
            try:
                frames = self.pipe.wait_for_frames(200)
            except Exception:
                continue
            color = frames.get_color_frame()
            if not color:
                continue
            t = time.time()
            frm = np.asanyarray(color.get_data())
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            with self._lock:
                self._latest_ts = float(t)
                self._latest_rgb = rgb
        log_message("RealSenseGrabber: stopped.")

    def get_latest(self):
        with self._lock:
            if self._latest_ts is None or self._latest_rgb is None:
                return None, None
            return self._latest_ts, self._latest_rgb.copy()

    def color_intrinsics_dict(self):
        if self._intrinsics is None:
            return None
        i = self._intrinsics
        return {
            "width": i.width, "height": i.height,
            "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "distortion_model": str(i.model), "coeffs": list(i.coeffs)
        }

    def stop(self):
        self._stop.set()
        try:
            self.join(timeout=2.0)
        except Exception:
            pass
        try:
            self.pipe.stop()
        except Exception:
            pass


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
        "camera_width": int(cfg.camera_width),
        "camera_height": int(cfg.camera_height),
        "default_camera_index": int(cfg.default_camera_index),
        "nn_model": str(cfg.nn_model_path),
        "cmap": str(cfg.cmap_txt_path),
        "use_gpu": bool(cfg.use_gpu),
        "async_depth": True
    }
    with open(out_dir / "session_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def save_frame_rgb_and_meta(
    out_dir: Path,
    frame_idx: int,
    phase: str,
    gs_tuple: tuple,
    rs_tuple: tuple,
    pose6: list,
    u: float,
    cfg: ConfigModel,
    rs_color_intr: dict | None = None
):
    """
    Save GelSight RGB (+ optional RealSense RGB) and metadata for one frame_idx.
    Filenames:
      frame_XXXXXX_rgb.png
      frame_XXXXXX_rs_rgb.png (optional)
      frame_XXXXXX_meta.json
    """
    t_gs, rgb_gs = gs_tuple
    t_rs, rgb_rs = rs_tuple

    if t_gs is None or rgb_gs is None:
        log_message(f"WARNING: Skipping frame {frame_idx:06d} (no GelSight RGB).")
        return False

    # Times
    t_capture = time.time()  # approximate robot sampling time
    s = f"{frame_idx:06d}"

    # Pose and transforms
    pose6 = [float(v) for v in pose6]
    u = float(u)
    T_be_nom = T_be_from_end_effector(pose6, u)
    T_be_corr = T_be_nom @ DeltaT
    p_end_corr = T_be_corr[0:3, 3]
    R_end_corr = T_be_corr[0:3, 0:3]
    q_end_corr = rotmat_to_quat(R_end_corr)
    corners = compute_gripper_corners_from_T(T_be_corr)
    geom_contact = compute_geom_contact(p_end_corr)

    # Save GelSight RGB
    h, w = rgb_gs.shape[:2]
    cv2.imwrite(str(out_dir / f"frame_{s}_rgb.png"),
                cv2.cvtColor(rgb_gs, cv2.COLOR_RGB2BGR))

    rs_meta = None
    if t_rs is not None and rgb_rs is not None:
        cv2.imwrite(str(out_dir / f"frame_{s}_rs_rgb.png"),
                    cv2.cvtColor(rgb_rs, cv2.COLOR_RGB2BGR))
        rs_meta = {
            "image_size": [int(rgb_rs.shape[1]), int(rgb_rs.shape[0])],
            "rs_epoch_s": round(float(t_rs), 6),
            "color_intrinsics": rs_color_intr
        }

    meta = {
        "frame_idx": frame_idx,
        "phase": phase,
        "image_size": [int(w), int(h)],
        "timestamp": {
            "utc": datetime.fromtimestamp(t_gs, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ).replace("+00:00","Z"),
            "gs_epoch_s": round(float(t_gs), 6),
            "rs_epoch_s": round(float(t_rs), 6) if t_rs is not None else None
        },
        "nn_model": str(cfg.nn_model_path),
        "cmap": str(cfg.cmap_txt_path),
        "use_gpu": bool(cfg.use_gpu),
        "gripper_opening_m": round(u, 5),
        "end_effector": {
            "xyz_m": [
                round(float(p_end_corr[0]), 5),
                round(float(p_end_corr[1]), 5),
                round(float(p_end_corr[2]), 5)
            ],
            "quat_xyzw": [
                round(float(q_end_corr[0]), 6),
                round(float(q_end_corr[1]), 6),
                round(float(q_end_corr[2]), 6),
                round(float(q_end_corr[3]), 6)
            ],
            "T_be_corr": _tolist4x4(T_be_corr),
            "T_be_nominal": _tolist4x4(T_be_nom),
            "corners": corners,
            "geom_contact": geom_contact
        },
        "sensor_contact": {
            "contact_area_px": 0  # updated later in depth_meta if needed
        }
    }
    if rs_meta is not None:
        meta["realsense"] = rs_meta

    with open(out_dir / f"frame_{s}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return True


def save_depth_and_meta(
    out_dir: Path,
    frame_idx: int,
    depth_map: np.ndarray,
    depth_color: np.ndarray,
    contact_mask: np.ndarray | None
):
    s = f"{frame_idx:06d}"
    depth_raw_path = out_dir / f"frame_{s}_depth_raw.npy"
    depth_color_path = out_dir / f"frame_{s}_depth_color.png"

    np.save(str(depth_raw_path), depth_map.astype(np.float32))
    cv2.imwrite(str(depth_color_path), depth_color.astype(np.uint8))

    finite_mask = np.isfinite(depth_map)
    finite_frac = float(finite_mask.mean()) if depth_map.size > 0 else 0.0
    if finite_mask.any():
        d_min = float(depth_map[finite_mask].min())
        d_max = float(depth_map[finite_mask].max())
    else:
        d_min, d_max = float("nan"), float("nan")

    contact_area_px = None
    if contact_mask is not None:
        contact_area_px = int((contact_mask > 0.5).sum())

    # depth-side meta (separate file)
    depth_meta = {
        "frame_idx": frame_idx,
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
            "contact_area_px": contact_area_px
        }
    }

    with open(out_dir / f"frame_{s}_depth_meta.json", "w") as f:
        json.dump(depth_meta, f, indent=2)


# ===================== DepthWorker (async, using calibrated recon) =====================

class DepthWorker(threading.Thread):
    """
    Single DepthWorker that reuses the *calibrated* Reconstruction3D instance.
    Jobs:
      {"frame_idx": idx, "rgb": rgb_gs}
    """

    def __init__(self, cfg: ConfigModel, recon: Reconstruction3D,
                 depth_queue: "queue.Queue", out_dir: Path):
        super().__init__(daemon=True)
        self.cfg = _ensure_paths_in_config(cfg)
        self.recon = recon          # already calibrated by run_gelsight_calibration
        self.depth_queue = depth_queue
        self.out_dir = out_dir
        self.cmap = color_map_from_txt(self.cfg.cmap_txt_path,
                                       is_bgr=self.cfg.cmap_in_BGR_format)

    def run(self):
        log_message("DepthWorker: started.")
        while True:
            job = self.depth_queue.get()
            if job is None:
                self.depth_queue.task_done()
                log_message("DepthWorker: stopping (sentinel).")
                break
            try:
                frame_idx = job["frame_idx"]
                rgb = job["rgb"]
                try:
                    depth_map, contact_mask, gx, gy = self.recon.get_depthmap(
                        image=rgb,
                        markers_threshold=(self.cfg.marker_mask_min,
                                           self.cfg.marker_mask_max)
                    )
                except Exception as e:
                    log_message(f"DepthWorker: get_depthmap ERROR for frame {frame_idx:06d}: {e}")
                    depth_map = None
                    contact_mask = None

                if depth_map is None or not np.isfinite(depth_map).any():
                    log_message(f"DepthWorker: invalid depth for frame {frame_idx:06d}; writing NaNs.")
                    dummy = np.full(rgb.shape[:2], np.nan, dtype=np.float32)
                    zero_color = np.zeros((rgb.shape[0], rgb.shape[1], 3),
                                          dtype=np.uint8)
                    save_depth_and_meta(self.out_dir, frame_idx, dummy, zero_color, None)
                else:
                    depth_trim = trim_outliers(depth_map, 1, 99)
                    depth_norm = normalize_array(depth_trim, min_divider=10)
                    depth_rgb = apply_cmap(depth_norm, self.cmap)
                    save_depth_and_meta(
                        self.out_dir,
                        frame_idx,
                        depth_map.astype(np.float32),
                        depth_rgb.astype(np.uint8),
                        contact_mask
                    )
            finally:
                self.depth_queue.task_done()


# ===================== main =====================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="GelSight + WidowX capture with explicit calibration and async depth."
    )
    parser.add_argument("--gs-config", type=str, default=None,
                        help="Path to gsrobotics JSON config. Defaults to package default_config.json.")
    parser.add_argument("--ip", type=str, default="192.168.1.99")
    parser.add_argument("--root-out", type=str, default="scans",
                        help="Root output folder. Relative paths are resolved next to this script.")

    # calibration parameters
    parser.add_argument("--calib-min-frames", type=int, default=30)
    parser.add_argument("--calib-stable-win", type=int, default=8)
    parser.add_argument("--calib-finite-frac", type=float, default=0.95)
    parser.add_argument("--calib-eps-mean", type=float, default=0.001)
    parser.add_argument("--calib-max-wait", type=float, default=60.0)

    # phase timing
    parser.add_argument("--phase-duration", type=float, default=1.0,
                        help="Duration (s) to log snapshots in each phase.")
    parser.add_argument("--settle-delay", type=float, default=0.05,
                        help="Settle delay (s) after gripper move before snapshots.")
    parser.add_argument("--snapshot-interval", type=float, default=1/30.0,
                        help="Minimum time between snapshots (s).")

    # steps
    parser.add_argument("--steps", type=int, default=2)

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

    # outputs
    script_dir = Path(__file__).resolve().parent
    root_out = Path(args.root_out)
    if not root_out.is_absolute():
        root_out = script_dir / root_out
    out_dir = make_session_dir(root_out)
    write_session_meta(out_dir, cfg)
    log_message(f"Output session directory: {out_dir}")

    # ---------- PHASE 0: Calibration (NO robot motion) ----------
    recon = run_gelsight_calibration(
        cfg=cfg,
        out_dir=out_dir,
        min_calib_frames=args.calib_min_frames,
        stable_window=args.calib_stable_win,
        finite_frac_thresh=args.calib_finite_frac,
        eps_mean=args.calib_eps_mean,
        max_wait_s=args.calib_max_wait
    )

    # ---------- PHASE 1: Async capture with calibrated recon ----------

    # start GelSight grabber
    gs_grabber = GelSightGrabber(cfg)
    gs_grabber.start()

    # RealSense (optional)
    rs_grabber = None
    rs_color_intr = None
    if args.rs_enable:
        if not _RS_AVAILABLE:
            log_message("WARNING: --rs-enable set but pyrealsense2 not available; skipping RealSense.")
        else:
            try:
                rs_grabber = RealSenseGrabber(
                    width=args.rs_width,
                    height=args.rs_height,
                    fps=args.rs_fps,
                    lock_auto_exposure=args.rs_lock_exposure
                )
                rs_grabber.start_pipeline(warmup_frames=30)
                rs_grabber.start()
                rs_color_intr = rs_grabber.color_intrinsics_dict()
                with open(out_dir / "realsense_session_meta.json", "w") as f:
                    json.dump({
                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z"),
                        "realsense_serial": rs_grabber.serial,
                        "color_mode": {
                            "width": args.rs_width,
                            "height": args.rs_height,
                            "fps": args.rs_fps,
                            "format": "RGB8"
                        },
                        "exposure_locked": bool(args.rs_lock_exposure),
                        "color_intrinsics": rs_color_intr
                    }, f, indent=2)
            except Exception as e:
                log_message(f"WARNING: RealSense failed to initialize: {e}")
                rs_grabber = None

    # depth queue + one worker (reuse calibrated recon)
    depth_queue = queue.Queue(maxsize=500)
    depth_worker = DepthWorker(cfg=cfg, recon=recon,
                               depth_queue=depth_queue, out_dir=out_dir)
    depth_worker.start()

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
    driver.set_arm_positions(np.array([-math.pi/2, 0, 0, 0, 0, 0], dtype=float),
                             3.0, True)
    cart = driver.get_cartesian_positions()
    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)
    cart = move_by(driver, cart, [0.0, -0.17, 0.022, 0.0, 0.0, 0.0], goal_time=2.0)

    TOTAL_STEPS = max(1, int(args.steps))
    frame_idx = 0

    def log_phase(phase_name: str, target_u: float):
        nonlocal frame_idx
        driver.set_gripper_position(target_u, goal_time=2.0, blocking=True)
        if args.settle_delay > 0:
            time.sleep(args.settle_delay)

        log_message(f"Phase '{phase_name}' at u={target_u:.3f}: logging for {args.phase_duration:.2f} s.")
        t_phase_start = time.time()
        t_last_snapshot = 0.0

        while time.time() - t_phase_start < args.phase_duration:
            now = time.time()
            if now - t_last_snapshot < args.snapshot_interval:
                time.sleep(0.001)
                continue

            # Get latest GelSight
            t_gs, rgb_gs = gs_grabber.get_latest()
            # Get latest RealSense
            if rs_grabber is not None:
                t_rs, rgb_rs = rs_grabber.get_latest()
            else:
                t_rs, rgb_rs = None, None

            pose6 = driver.get_cartesian_positions()
            u = driver.get_gripper_position()

            frame_idx += 1
            ok = save_frame_rgb_and_meta(
                out_dir=out_dir,
                frame_idx=frame_idx,
                phase=phase_name,
                gs_tuple=(t_gs, rgb_gs),
                rs_tuple=(t_rs, rgb_rs),
                pose6=pose6,
                u=u,
                cfg=cfg,
                rs_color_intr=rs_color_intr
            )
            if ok:
                try:
                    depth_queue.put_nowait({
                        "frame_idx": frame_idx,
                        "rgb": rgb_gs
                    })
                except queue.Full:
                    log_message(f"WARNING: depth_queue full; dropping depth job for frame {frame_idx:06d}.")
                t_last_snapshot = now
            else:
                time.sleep(0.01)

    try:
        for i in range(TOTAL_STEPS):
            step = i + 1
            log_message(f"Step {step}/{TOTAL_STEPS}: initial_touch -> press -> open")

            log_phase("initial_touch", 0.017)
            log_phase("press", 0.016)
            log_phase("open", 0.020)

            if i < TOTAL_STEPS - 1:
                cart = move_by(driver, cart,
                               [0.0, 0.0, -0.002, 0.0, 0.0, 0.0],
                               goal_time=2.0)

        # retreat
        log_message("Retreating...")
        cart = move_by(driver, cart, [0.0, 0.16, 0.080, 0.0, 0.0, 0.0],
                       goal_time=2.0)
        cart = move_by(driver, cart, [0.0, 0.0, -0.02, 0.0, 0.0, 0.0],
                       goal_time=2.0)
        log_message("Returning joints to zero...")
        driver.set_arm_positions(np.array([0,0,0,0,0,0], dtype=float),
                                 3.0, True)

    finally:
        if rs_grabber is not None:
            rs_grabber.stop()
        gs_grabber.stop()

        log_message("Waiting for depth worker to finish outstanding jobs...")
        depth_queue.put(None)
        depth_queue.join()
        try:
            depth_worker.join(timeout=2.0)
        except Exception:
            pass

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
