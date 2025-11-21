#!/usr/bin/env python3
# capture_grips_with_gelsight.py
# Close → settle → capture (RGB+Depth) → save → open, repeated N times,
# while following your Cartesian motion plan.

# ---------- bootstrap so imports work from this folder ----------
import os, sys, time
from pathlib import Path

# Ensure this script's directory is on sys.path (so _wgs_bootstrap can be found)
# _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# if _SCRIPT_DIR not in sys.path:
#     sys.path.insert(0, _SCRIPT_DIR)

# import _wgs_bootstrap  # sets paths for gsrobotics & widowx

# ------------------ std libs & third-party ----------------------
import numpy as np
import cv2

# ------------------ gsrobotics (GelSight stack) -----------------
from importlib.resources import files
from gsrobotics.config import ConfigModel, GSConfig
from gsrobotics.utilities.reconstruction import Reconstruction3D
from gsrobotics.utilities.gelsightmini import GelSightMini
from gsrobotics.utilities.image_processing import (
    color_map_from_txt,
    normalize_array,
    trim_outliers,
)
from gsrobotics.utilities.logger import log_message

# ------------------ arm driver ---------------------------------
import trossen_arm


# ------------------ helpers: package assets & paths -------------
def _pkg_path(rel=""):
    """Absolute path helper for files shipped inside gsrobotics."""
    return str(files("gsrobotics").joinpath(rel))


def _ensure_paths_in_config(cfg: ConfigModel):
    """Ensure config carries absolute, valid paths & sensible defaults."""
    # model file
    nn_default = _pkg_path("models/nnmini.pt")
    if not getattr(cfg, "nn_model_path", None) or not os.path.isfile(cfg.nn_model_path):
        cfg.nn_model_path = nn_default

    # colormap file
    cmap_default = _pkg_path("cmap.txt")
    if not getattr(cfg, "cmap_txt_path", None) or not os.path.isfile(cfg.cmap_txt_path):
        cfg.cmap_txt_path = cmap_default

    # camera defaults (fallbacks)
    cfg.camera_width = getattr(cfg, "camera_width", 320) or 320
    cfg.camera_height = getattr(cfg, "camera_height", 240) or 240
    cfg.default_camera_index = getattr(cfg, "default_camera_index", 0) or 0
    cfg.cmap_in_BGR_format = getattr(cfg, "cmap_in_BGR_format", True)
    cfg.use_gpu = getattr(cfg, "use_gpu", False)

    # marker thresholds (fallbacks)
    cfg.marker_mask_min = getattr(cfg, "marker_mask_min", 0.25)
    cfg.marker_mask_max = getattr(cfg, "marker_mask_max", 0.85)

    return cfg


def _project_root_from_here() -> Path:
    """
    We are at demos/python/.
    parents:
      0: .../python
      1: .../demos
      2: .../trossen_arm
      3: .../widowx
      4: .../src
      5: .../widowx_gelsight   <-- root
    """
    return Path(__file__).resolve().parents[5]


# ------------------ motion helpers ------------------------------
def move_by(driver, cartesian_positions, delta, goal_time):
    """Add a 6D delta to the current pose and command a Cartesian move."""
    cartesian_positions = cartesian_positions + np.array(delta, dtype=float)
    driver.set_cartesian_positions(
        cartesian_positions,
        trossen_arm.InterpolationSpace.cartesian,
        goal_time=goal_time,
    )
    return cartesian_positions


# ------------------ capture pipeline ----------------------------
def _compute_depth(recon: Reconstruction3D, cfg: ConfigModel, rgb_frame_bgr: np.ndarray) -> np.ndarray:
    """
    Compute depth map from a single GelSight RGB (BGR input).
    Returns a float32 depth array (NaNs possible where invalid).
    """
    # convert to RGB for reconstruction if needed by your pipeline
    rgb = cv2.cvtColor(rgb_frame_bgr, cv2.COLOR_BGR2RGB)
    depth_map, contact_mask, grad_x, grad_y = recon.get_depthmap(
        image=rgb,
        markers_threshold=(cfg.marker_mask_min, cfg.marker_mask_max),
    )
    return depth_map


def _save_sample(scans_dir: Path, idx: int, rgb_bgr: np.ndarray, depth_f32: np.ndarray):
    """
    Save one sample: RGB as PNG, Depth as 16-bit PNG (millimeters).
    File names: grip_XX_rgb.png, grip_XX_depth.png
    """
    scans_dir.mkdir(parents=True, exist_ok=True)
    stem = f"grip_{idx:02d}"

    # Save RGB (convert to BGR for OpenCV PNG writer if image is RGB)
    # Our incoming frame is already BGR from GelSightMini.update(), so save directly.
    rgb_path = scans_dir / f"{stem}_rgb.png"
    cv2.imwrite(str(rgb_path), rgb_bgr)

    # Prepare 16-bit depth (mm); NaNs/negatives → 0
    depth = np.nan_to_num(depth_f32, nan=0.0, posinf=0.0, neginf=0.0)
    depth_mm = (depth * 1000.0).astype(np.float32)
    depth_mm[depth_mm < 0] = 0
    depth_mm = np.clip(depth_mm, 0, 65535).astype(np.uint16)

    depth_path = scans_dir / f"{stem}_depth.png"
    cv2.imwrite(str(depth_path), depth_mm)

    log_message(f"Saved sample {idx:02d}: {rgb_path.name}, {depth_path.name}")


# ------------------ main routine --------------------------------
def main():
    # ------------ parameters you can tweak ------------
    ARM_IP = "192.168.1.99"
    NUM_SAMPLES = 10
    CLOSE_POS = 0.007   # meters
    OPEN_POS  = 0.013   # meters
    GRIP_TIME = 0.5     # seconds for close/open
    SETTLE_DELAY = 0.5 # seconds after closing before capture
    # --------------------------------------------------

    # Resolve project root and scans directory
    root = _project_root_from_here()
    scans_dir = root / "scans"

    # ----------- load GelSight config & init -----------
    # Use default gsrobotics config unless overridden via --gs-config
    cfg_path = _pkg_path("default_config.json")
    log_message(f"[GelSight] Using config: {cfg_path}")
    gs_config = GSConfig(cfg_path).config
    gs_config = _ensure_paths_in_config(gs_config)

    # Reconstruction
    reconstruction = Reconstruction3D(
        image_width=gs_config.camera_width,
        image_height=gs_config.camera_height,
        use_gpu=gs_config.use_gpu,
    )
    if reconstruction.load_nn(gs_config.nn_model_path) is None:
        raise RuntimeError(f"Failed to load NN model: {gs_config.nn_model_path}")

    # Camera
    cam = GelSightMini(
        target_width=gs_config.camera_width,
        target_height=gs_config.camera_height,
    )
    devices = cam.get_device_list()
    log_message(f"[GelSight] Devices: {devices}")
    cam.select_device(gs_config.default_camera_index)
    cam.start()

    # ----------- arm init & motion plan ---------------
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(
        trossen_arm.Model.wxai_v0,
        trossen_arm.StandardEndEffector.wxai_v0_follower,
        ARM_IP,
        False,
    )

    # Tool pose (same as your original)
    end_effector = driver.get_end_effector()
    end_effector.t_flange_tool[0] = 0.0
    driver.set_end_effector(end_effector)

    # Modes
    driver.set_arm_modes(trossen_arm.Mode.position)

    # Read current pose (for logging only)
    cartesian_positions = driver.get_cartesian_positions()
    print(cartesian_positions)

    # Move to initial joint pose
    print("Moving the arm...")
    driver.set_arm_modes(trossen_arm.Mode.position)
    driver.set_arm_positions(
        np.array([-np.pi / 2, 0.0, 0.0, 0.0, 0.0, 0.0]),
        3.0,
        True,
    )
    cartesian_positions = driver.get_cartesian_positions()

    # Gripper mode & initial open
    driver.set_gripper_mode(trossen_arm.Mode.position)
    driver.set_gripper_position(OPEN_POS, goal_time=2.0, blocking=True)

    # Offset to approach pose (y-, z+)
    cartesian_positions = move_by(
        driver, cartesian_positions, [0.0, -0.16, 0.043, 0.0, 0.0, 0.0], goal_time=2.0
    )

    # ------------- main capture loop -------------------
    try:
        for i in range(1, NUM_SAMPLES + 2):
            # 1) CLOSE (blocking) → settle
            driver.set_gripper_position(CLOSE_POS, goal_time=GRIP_TIME, blocking=True)
            time.sleep(SETTLE_DELAY)

            # 2) CAPTURE one RGB + one Depth
            #    (GelSightMini.update returns BGR)
            frame_bgr = cam.update(dt=0)
            if frame_bgr is None:
                log_message(f"[GelSight] WARNING: no frame captured at sample {i}; retrying once...")
                time.sleep(0.05)
                frame_bgr = cam.update(dt=0)
            if frame_bgr is None:
                log_message(f"[GelSight] ERROR: failed to capture frame at sample {i}; skipping capture.")
            else:
                depth_map = _compute_depth(reconstruction, gs_config, frame_bgr)
                # Optional clean-up for stability before saving: trim & normalize not needed for 16-bit depth
                _save_sample(scans_dir, i, frame_bgr, depth_map)

            time.sleep(SETTLE_DELAY/2)

            # 3) OPEN (blocking)
            driver.set_gripper_position(OPEN_POS, goal_time=GRIP_TIME, blocking=True)

            if(i > NUM_SAMPLES):
                break

            # 4) DESCEND 1 cm in z
            cartesian_positions = move_by(
                driver, cartesian_positions, [0.0, 0.0, -0.01, 0.0, 0.0, 0.0], goal_time=0.5
            )

        # (Optional) final extra open/close could go here if needed

        # Retreat: y+, z+ then small z-
        cartesian_positions = move_by(
            driver, cartesian_positions, [0.0, 0.16, 0.083, 0.0, 0.0, 0.0], goal_time=2.0
        )
        cartesian_positions = move_by(
            driver, cartesian_positions, [0.0, 0.0, -0.02, 0.0, 0.0, 0.0], goal_time=1.0
        )

        # Return joints (original)
        driver.set_arm_positions(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 3.0, True)

    except KeyboardInterrupt:
        log_message("Interrupted by user.")

    finally:
        # Clean up camera
        try:
            if cam.camera is not None:
                cam.camera.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        log_message("Done.")


if __name__ == "__main__":
    main()
