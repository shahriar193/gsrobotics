#!/usr/bin/env python3
# capture_grips_demo_match.py
# (strict-ready + longer settle) + optional RealSense RGB capture
# - Ensures GelSight reconstruction is READY before any motion
# - Captures on each gripper close with settle + burst
# - Saves to a local ./scans/session_YYYYMMDD_HHMMSS/ next to this script

import os, sys, time, json, math, threading, collections
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2

# ---- gsrobotics (exact pipeline pieces) ----
from gsrobotics.config import ConfigModel, GSConfig
from gsrobotics.utilities.image_processing import apply_cmap, color_map_from_txt, normalize_array, trim_outliers
from gsrobotics.utilities.reconstruction import Reconstruction3D
from gsrobotics.utilities.gelsightmini import GelSightMini
from gsrobotics.utilities.logger import log_message

# ---- robot ----
import trossen_arm

# ---- importlib resources: keep for package file paths (models/cmap) ----
from importlib.resources import files

# ---- RealSense (optional) ----
try:
    import pyrealsense2 as rs
    _RS_AVAILABLE = True
except Exception:
    _RS_AVAILABLE = False
    rs = None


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
    # mirror demo_view3D defaults
    cfg.camera_width  = getattr(cfg, "camera_width", 320) or 320
    cfg.camera_height = getattr(cfg, "camera_height", 240) or 240
    cfg.default_camera_index = getattr(cfg, "default_camera_index", 0)
    cfg.cmap_in_BGR_format   = getattr(cfg, "cmap_in_BGR_format", True)
    cfg.cv_image_stack_scale = getattr(cfg, "cv_image_stack_scale", 1.0)
    cfg.use_gpu              = getattr(cfg, "use_gpu", False)
    # marker mask defaults if missing
    if not hasattr(cfg, "marker_mask_min"): cfg.marker_mask_min = 0.0
    if not hasattr(cfg, "marker_mask_max"): cfg.marker_mask_max = 1.0
    return cfg

def move_by(driver, cartesian_positions, delta, goal_time):
    cartesian_positions = cartesian_positions + np.array(delta, dtype=float)
    driver.set_cartesian_positions(
        cartesian_positions, trossen_arm.InterpolationSpace.cartesian, goal_time=goal_time
    )
    return cartesian_positions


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
        depth_map, contact_mask, gx, gy = self.recon.get_depthmap(
            image=rgb, markers_threshold=(self.cfg.marker_mask_min, self.cfg.marker_mask_max)
        )
        if depth_map is None: return None
        if not np.isfinite(depth_map).any(): return None

        # viewer-identical post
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
        """
        Strict-enough readiness:
          - honor a warmup period to get past 'zeroing',
          - require a rolling window of valid frames,
          - check finite-pixel fraction and mean depth change between frames,
          - fall back to 'good-enough' once warm and consistently valid.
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

            # Debug print once a second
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

            # Gate 1: after warmup, if we have a full stable window and small meanΔ → READY
            if (now - t0) >= min_warmup_s and len(depths) == stable_window:
                diffs = [np.nanmean(np.abs(depths[k] - depths[k-1])) for k in range(1, len(depths))]
                mean_diff = float(np.nanmean(diffs))
                if mean_diff < eps_mean:
                    log_message("GelSight READY: stable window satisfied.")
                    return True

            # Gate 2 (fallback): after warmup, many consecutive valid frames → accept
            if (now - t0) >= min_warmup_s and consec_valid >= max(2 * stable_window, 10):
                log_message("GelSight READY: warm & consistently valid (fallback).")
                return True

            if (now - t0) > max_wait_s:
                return False


    def capture_burst_best(self, n=8, max_duration_s=1.2):
        """Capture burst while closed; pick frame with largest contact area & no-NaN preference."""
        t0 = time.time()
        best = None; best_score = (-1, 10**12)  # (contact_area, nan_count)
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
    """
    Create a session_* folder in the chosen root. If root is None, use <script_dir>/scans.
    If root is relative, resolve it against the script directory.
    """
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
        "created": datetime.now().isoformat(timespec="seconds"),
        "camera_width": int(cfg.camera_width), "camera_height": int(cfg.camera_height),
        "default_camera_index": int(cfg.default_camera_index),
        "nn_model": str(cfg.nn_model_path), "cmap": str(cfg.cmap_txt_path),
        "use_gpu": bool(cfg.use_gpu),
    }
    with open(out_dir / "session_meta.json", "w") as f: json.dump(meta, f, indent=2)

def save_step(out_dir: Path, idx: int, frame: dict, pose_xyz: list, cfg: ConfigModel):
    s = f"{idx:02d}"
    rgb = frame["rgb"]; depth_raw = frame["depth_raw"]; depth_color = frame["depth_color"]
    # Save RGB (convert back to BGR for imwrite)
    cv2.imwrite(str(out_dir / f"step_{s}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    # Save depth raw as .npy (no OpenCV warnings)
    np.save(str(out_dir / f"step_{s}_depth_raw.npy"), depth_raw)
    # Save colorized depth preview (uint8)
    cv2.imwrite(str(out_dir / f"step_{s}_depth_color.png"), depth_color)
    with open(out_dir / f"step_{s}_meta.json", "w") as f:
        json.dump({
            "idx": idx,
            "pose_xyz_m": [round(float(v), 5) for v in pose_xyz],  # mm-level readability
            "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "nn_model": str(cfg.nn_model_path), "cmap": str(cfg.cmap_txt_path),
            "use_gpu": bool(cfg.use_gpu), "timestamp": datetime.now().isoformat(timespec="seconds"),
            "notes": "Captured during closed grip after settle; demo_view3D pipeline",
        }, f, indent=2)


# ===================== readiness block (pre-motion) =====================

def block_until_reconstruction_ready(gs, post_ready_grace_s=2.0, timeout_s=90.0):
    """
    Keep invoking the same pipeline as demo_view3D until Reconstruction finishes zeroing
    and the depth stabilizes to non-garbage. Also naturally triggers library's own log.
    """
    t0 = time.time()
    ok_since = None  # initialize to avoid UnboundLocal in some branches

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
            if time.time() - ok_since >= 2.0:   # 2 seconds of good frames
                time.sleep(post_ready_grace_s)  # small grace
                return
        else:
            ok_since = None


# ===================== RealSense helpers (optional) =====================

class RealSenseManager:
    """
    Lightweight background RealSense color capture.
    Keeps a small buffer of recent frames (RGB, np.uint8).
    """
    def __init__(self, width=640, height=480, fps=30, buffer_size=30, enable_depth=False):
        if not _RS_AVAILABLE:
            raise RuntimeError("pyrealsense2 not available. Install librealsense and pyrealsense2.")
        self.width = width
        self.height = height
        self.fps = fps
        self.enable_depth = enable_depth
        self.buffer = collections.deque(maxlen=buffer_size)
        self.pipe = None
        self.profile = None
        self.serial = None
        self._stop = threading.Event()
        self._thread = None
        self._intrinsics = None
        self._depth_intrinsics = None
        self._depth_scale = None

    def start(self, warmup_frames=30, lock_auto_exposure=False):
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        if self.enable_depth:
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.pipe = rs.pipeline()
        self.profile = self.pipe.start(cfg)

        # Grab device info
        dev = self.profile.get_device()
        self.serial = dev.get_info(rs.camera_info.serial_number)

        # Intrinsics
        cprof = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self._intrinsics = cprof.get_intrinsics()

        if self.enable_depth:
            dprof = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
            self._depth_intrinsics = dprof.get_intrinsics()
            dsensor = self.profile.get_device().first_depth_sensor()
            self._depth_scale = dsensor.get_depth_scale()

        # Optional exposure lock (keeps dataset consistent)
        if lock_auto_exposure:
            try:
                color_sensor = dev.query_sensors()[1] if len(dev.query_sensors()) > 1 else dev.query_sensors()[0]
                if color_sensor.supports(rs.option.enable_auto_exposure):
                    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
                # You can set fixed exposure/gain here if desired:
                # color_sensor.set_option(rs.option.exposure, 200)
                # color_sensor.set_option(rs.option.gain, 64)
            except Exception as e:
                log_message(f"RealSense exposure lock not applied: {e}")

        # Warmup
        for _ in range(max(0, warmup_frames)):
            try:
                frames = self.pipe.wait_for_frames(500)
                _ = frames.get_color_frame()
            except Exception:
                pass

        # Start thread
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
                # convert to RGB for consistency with GelSight saved RGB
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                self.buffer.append((ts, rgb))

    def get_latest(self):
        """Return (timestamp, rgb) or (None, None) if none yet."""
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

def save_rs_step(out_dir: Path, idx: int, rs_rgb: np.ndarray, pose_xyz: list,
                 color_intrinsics: dict, depth_info: dict = None):
    """Save RealSense per-step outputs. Keeps original save_step() intact."""
    s = f"{idx:02d}"
    if rs_rgb is None:
        # write placeholder to keep indexing consistent (fallback size)
        rs_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    # Save RGB PNG (already RGB)
    cv2.imwrite(str(out_dir / f"step_{s}_rs_rgb.png"), cv2.cvtColor(rs_rgb, cv2.COLOR_RGB2BGR))
    meta = {
        "idx": idx,
        "pose_xyz_m": [round(float(v), 5) for v in pose_xyz],
        "image_size": [int(rs_rgb.shape[1]), int(rs_rgb.shape[0])],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sensor": "RealSense color",
        "color_intrinsics": color_intrinsics
    }
    if depth_info is not None:
        meta["depth_info"] = depth_info
    with open(out_dir / f"step_{s}_rs_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

def write_realsense_session_meta(out_dir: Path, rs_serial: str, width: int, height: int, fps: int,
                                 exposure_locked: bool = False):
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "realsense_serial": rs_serial,
        "color_mode": {"width": width, "height": height, "fps": fps, "format": "RGB8 (saved as PNG)"},
        "exposure_locked": bool(exposure_locked)
    }
    with open(out_dir / "realsense_session_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


# ===================== main =====================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Strict-ready GelSight + WidowX capture on closed grips + optional RealSense RGB.")
    parser.add_argument("--gs-config", type=str, default=None,
                        help="Path to gsrobotics JSON config. Defaults to package default_config.json.")
    parser.add_argument("--ip", type=str, default="192.168.1.99")
    parser.add_argument("--root-out", type=str, default="scans",
                        help="Root output folder. Relative paths are resolved next to this script.")
    # readiness / timing
    parser.add_argument("--min-warmup", type=float, default=4.0, help="Minimum seconds before ready check can pass")
    parser.add_argument("--stable-win", type=int, default=8, help="Consecutive frames required for stability")
    parser.add_argument("--eps-mean", type=float, default=0.002, help="Mean abs depth diff (m) threshold for stability")
    parser.add_argument("--finite-frac", type=float, default=0.95, help="Min finite fraction per frame")
    parser.add_argument("--max-ready-wait", type=float, default=45.0, help="Max seconds to wait for readiness")
    # per-close capture timing
    parser.add_argument("--settle", type=float, default=0.1, help="Extra settle time after closing (s)")
    parser.add_argument("--burst-n", type=int, default=8, help="Frames per burst while closed")
    parser.add_argument("--burst-dur", type=float, default=1.2, help="Max seconds for burst")
    # steps
    parser.add_argument("--steps", type=int, default=50, help="Number of grip steps")
    # RealSense options
    parser.add_argument("--rs-enable", action="store_true", help="Enable RealSense RGB capture")
    parser.add_argument("--rs-width", type=int, default=640)
    parser.add_argument("--rs-height", type=int, default=480)
    parser.add_argument("--rs-fps", type=int, default=30)
    parser.add_argument("--rs-lock-exposure", action="store_true", help="Disable auto-exposure on color sensor")
    args = parser.parse_args()

    # config path
    if args.gs_config:
        cfg_path = args.gs_config; log_message(f"Provided config path: {cfg_path}")
    else:
        cfg_path = _pkg_path("default_config.json"); log_message(f"Using default config at: {cfg_path}")

    gs_config = GSConfig(cfg_path); cfg = _ensure_paths_in_config(gs_config.config)

    # init GelSight pipeline
    log_message("Initializing GelSight pipeline...")
    gs = GelSightPipeline(cfg)

    log_message("Blocking until Reconstruction reports ready (watch your logs) ...")
    block_until_reconstruction_ready(gs, post_ready_grace_s=2.0, timeout_s=args.max_ready_wait)

    # STRICT readiness gate (blocks until stable OR times out)
    ready = gs.wait_until_ready(
        min_warmup_s=args.min_warmup,
        stable_window=args.stable_win,
        eps_mean=args.eps_mean,
        finite_frac=args.finite_frac,
        max_wait_s=args.max_ready_wait,
    )
    if not ready:
        gs.shutdown()
        raise RuntimeError("GelSight did not become READY (timed out). No motion executed.")

    # outputs (resolve relative paths against the script directory)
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
                rs_depth_info = rs_mgr.depth_info_dict()  # None when enable_depth=False
                write_realsense_session_meta(out_dir, rs_mgr.serial, args.rs_width, args.rs_height, args.rs_fps,
                                             exposure_locked=args.rs_lock_exposure)
            except Exception as e:
                log_message(f"WARNING: RealSense failed to initialize: {e}")
                rs_mgr = None

    # robot init
    log_message("Connecting to the arm...")
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(trossen_arm.Model.wxai_v0, trossen_arm.StandardEndEffector.wxai_v0_follower, args.ip, False)

    ee = driver.get_end_effector(); ee.t_flange_tool[0] = 0.0; driver.set_end_effector(ee)
    driver.set_arm_modes(trossen_arm.Mode.position)
    cart = driver.get_cartesian_positions(); print("Initial Cartesian pose:", cart)

    log_message("Moving to initial joint pose...")
    driver.set_arm_positions(np.array([-np.pi/2, 0, 0, 0, 0, 0]), 3.0, True)
    cart = driver.get_cartesian_positions()

    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(0.020, goal_time=2.0, blocking=True)

    log_message("Approaching...")
    cart = move_by(driver, cart, [0.0, -0.16, 0.060, 0.0, 0.0, 0.0], goal_time=2.0)

    # N steps: close → settle → (RS capture) → burst capture → open → descend
    TOTAL_STEPS = max(1, int(args.steps))
    for i in range(TOTAL_STEPS):
        step = i + 1
        log_message(f"Step {step}/{TOTAL_STEPS}: closing gripper, settling {args.settle:.2f}s, capturing burst...")
        driver.set_gripper_position(0.016, goal_time=0.5, blocking=True)
        time.sleep(args.settle)

        # RealSense capture at the same pose (if enabled)
        rs_rgb = None
        if rs_mgr is not None:
            ts, rs_rgb = rs_mgr.get_latest()
            if rs_rgb is None:
                log_message("WARNING: RealSense returned no frame at this step; saving placeholder.")

        # GelSight burst
        best = gs.capture_burst_best(n=args.burst_n, max_duration_s=args.burst_dur)
        if best is None:
            log_message("WARNING: No valid GelSight frame; attempting single retry frame.")
            best = gs._process_once()

        cart_now = driver.get_cartesian_positions()
        pose_xyz = cart_now[:3].tolist() if cart_now is not None else [float("nan")]*3

        if best is not None:
            save_step(out_dir, step, best, pose_xyz, cfg)
        else:
            # write placeholder to keep indexing consistent
            placeholder = {
                "rgb": np.zeros((cfg.camera_height, cfg.camera_width, 3), np.uint8),
                "depth_raw": np.full((cfg.camera_height, cfg.camera_width), np.nan, np.float32),
                "depth_color": np.zeros((cfg.camera_height, cfg.camera_width, 3), np.uint8),
            }
            save_step(out_dir, step, placeholder, pose_xyz, cfg)

        # Save RealSense outputs (independent file set)
        if rs_mgr is not None:
            try:
                save_rs_step(out_dir, step, rs_rgb, pose_xyz, color_intrinsics=rs_color_intr, depth_info=rs_depth_info)
            except Exception as e:
                log_message(f"WARNING: Failed to save RealSense step {step}: {e}")

        # reopen and descend (skip descend on last step)
        driver.set_gripper_position(0.020, goal_time=0.5, blocking=True)
        if i < TOTAL_STEPS - 1:
            cart = move_by(driver, cart, [0.0, 0.0, -0.002, 0.0, 0.0, 0.0], goal_time=0.5)

    log_message("Retreating...")
    cart = move_by(driver, cart, [0.0, 0.16, 0.083, 0.0, 0.0, 0.0], goal_time=2.0)
    cart = move_by(driver, cart, [0.0, 0.0, -0.02, 0.0, 0.0, 0.0], goal_time=2.0)

    log_message("Returning joints to zero...")
    driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float), 3.0, True)

    # shutdown
    if rs_mgr is not None:
        rs_mgr.stop()
    gs.shutdown(); log_message(f"Done. Captures saved in: {out_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_message("Interrupted by user.")
        try: cv2.destroyAllWindows()
        except: pass
        sys.exit(1)
