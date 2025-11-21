#!/usr/bin/env python3
# offline_depth_v2.py
#
# Offline depth mapping for previously recorded GelSight RGB images.
#
# Flow:
#   1) Load GS config (same style as demo_view3D.py).
#   2) Initialize Reconstruction3D and load nnmini.pt.
#   3) Optional live "zeroing" / warm-up using GelSightMini while sensor is untouched.
#   4) Iterate over saved RGB frames (e.g. frame_XXXXXX_rgb.png) in a folder:
#        - Load PNG (BGR -> RGB, NO flip).
#        - Compute depth_map via recon.get_depthmap(...).
#        - Produce depth_color with same pipeline as DepthWorker:
#              trim_outliers -> normalize_array -> apply_cmap(cmap.txt)
#        - Save:
#              frame_XXXXXX_depth_raw.npy
#              frame_XXXXXX_depth_color.png
#
# NOTE:
#   - This script assumes your images were saved by a pipeline that already did
#     the vertical flip once (like flipped_gelsight_boundary_final_data_v7_*).
#     So we DO NOT flip again here.

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import cv2

# ---- gsrobotics-style imports (same as demo_view3D.py) ----
from config import ConfigModel, GSConfig
from utilities.image_processing import (
    apply_cmap,
    color_map_from_txt,
    normalize_array,
    trim_outliers,
)
from utilities.reconstruction import Reconstruction3D
from utilities.gelsightmini import GelSightMini
from utilities.logger import log_message


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def ensure_config(cfg: ConfigModel) -> ConfigModel:
    """Make sure key fields exist / have defaults."""
    if not getattr(cfg, "camera_width", None):
        cfg.camera_width = 320
    if not getattr(cfg, "camera_height", None):
        cfg.camera_height = 240
    if not getattr(cfg, "default_camera_index", None):
        cfg.default_camera_index = 1
    if not hasattr(cfg, "use_gpu"):
        cfg.use_gpu = False
    if not hasattr(cfg, "cmap_in_BGR_format"):
        cfg.cmap_in_BGR_format = True
    if not hasattr(cfg, "marker_mask_min"):
        cfg.marker_mask_min = 0.0
    if not hasattr(cfg, "marker_mask_max"):
        cfg.marker_mask_max = 1.0
    return cfg


def run_live_zeroing(
    recon: Reconstruction3D,
    cfg: ConfigModel,
    n_baseline: int = 60,
    finite_frac_thresh: float = 0.9,
    max_wait_s: float = 60.0,
):
    """
    Live warm-up / zeroing using GelSightMini.

    - Sensor must be UNTOUCHED during this.
    - We simply feed a chunk of untouched frames through get_depthmap.
      Reconstruction3D handles its internal baseline logic; we just help it
      stabilize.

    This does NOT save any images, it just primes the model.
    """
    log_message(
        f"Zeroing: starting with n_baseline={n_baseline}, "
        f"finite_frac_thresh={finite_frac_thresh}, max_wait_s={max_wait_s}"
    )

    cam = GelSightMini(
        target_width=cfg.camera_width,
        target_height=cfg.camera_height,
    )
    devices = cam.get_device_list()
    log_message(f"Zeroing: GelSight devices: {devices}")
    cam.select_device(cfg.default_camera_index)
    cam.start()

    marker_min = cfg.marker_mask_min
    marker_max = cfg.marker_mask_max

    count = 0
    t0 = time.time()

    try:
        while count < n_baseline:
            if time.time() - t0 > max_wait_s:
                log_message("Zeroing: TIMEOUT reached, continuing with partial warm-up.")
                break

            frm = cam.update(dt=0)
            if frm is None:
                continue

            # Match the online / viewer pipeline:
            #   BGR from camera -> RGB -> vertical flip
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            rgb = cv2.flip(rgb, 0)

            try:
                depth_map, contact_mask, gx, gy = recon.get_depthmap(
                    image=rgb,
                    markers_threshold=(marker_min, marker_max),
                )
            except Exception as e:
                log_message(f"Zeroing: get_depthmap ERROR (ignored): {e}")
                continue

            if depth_map is None:
                continue

            finite_frac = float(np.isfinite(depth_map).mean())
            log_message(
                f"Zeroing: frame {count + 1}/{n_baseline}, finite_fraction={finite_frac:.3f}"
            )

            if finite_frac < finite_frac_thresh:
                # Not enough valid depth yet, but still counts as a warm-up frame.
                pass

            count += 1

    finally:
        # Clean up camera
        try:
            if cam.camera is not None:
                cam.camera.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    log_message("Zeroing: done.")


def process_folder(
    recon: Reconstruction3D,
    cfg: ConfigModel,
    root_dir: Path,
    pattern: str,
    overwrite: bool = False,
):
    """
    Process all PNGs matching pattern in root_dir and write depth outputs.

    For an input file:
        frame_000123_rgb.png

    we write:
        frame_000123_depth_raw.npy
        frame_000123_depth_color.png
    """
    root_dir = root_dir.resolve()
    if not root_dir.is_dir():
        raise RuntimeError(f"Input folder does not exist: {root_dir}")

    files = sorted(root_dir.glob(pattern))
    if not files:
        log_message(f"No files found in {root_dir} with pattern '{pattern}'.")
        return

    log_message(f"Found {len(files)} files in {root_dir} with pattern '{pattern}'.")

    # Build colormap once (same as DepthWorker)
    cmap = color_map_from_txt(cfg.cmap_txt_path, is_bgr=cfg.cmap_in_BGR_format)

    marker_min = cfg.marker_mask_min
    marker_max = cfg.marker_mask_max

    for idx, path in enumerate(files, start=1):
        stem = path.stem  # e.g. "frame_000123_rgb"
        # Strip trailing "_rgb" if present
        if stem.endswith("_rgb"):
            base = stem[:-4]
        else:
            base = stem

        depth_raw_path = root_dir / f"{base}_depth_raw.npy"
        depth_color_path = root_dir / f"{base}_depth_color.png"

        if (not overwrite) and depth_raw_path.exists() and depth_color_path.exists():
            log_message(f"[{idx}/{len(files)}] Skipping {path.name} (depth files already exist).")
            continue

        log_message(f"[{idx}/{len(files)}] Processing {path.name} -> {base}_depth_*")

        # ------------------------------------------------------
        # Load RGB PNG: BGR -> RGB, NO FLIP
        # (PNG already includes the vertical flip from capture.)
        # ------------------------------------------------------
        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            log_message(f"WARNING: Could not read image {path}, skipping.")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Sanity check on size vs recon
        h, w = img_rgb.shape[:2]

        # Use the camera size from config instead of recon.image_width/height
        target_w = cfg.camera_width
        target_h = cfg.camera_height

        if (w != target_w) or (h != target_h):
            log_message(
                f"WARNING: Image size {w}x{h} does not match expected "
                f"{target_w}x{target_h}. Attempting to resize (this is not ideal)."
            )
            img_rgb = cv2.resize(
                img_rgb,
                (target_w, target_h),
                interpolation=cv2.INTER_LINEAR,
            )
            h, w = img_rgb.shape[:2]


        # ------------------------------------------------------
        # Depth estimation
        # ------------------------------------------------------
        try:
            depth_map, contact_mask, grad_x, grad_y = recon.get_depthmap(
                image=img_rgb,
                markers_threshold=(marker_min, marker_max),
            )
        except Exception as e:
            log_message(f"ERROR: get_depthmap failed for {path.name}: {e}")
            # Write dummy NaN depth so that the frame is not "invisible" in logs.
            dummy = np.full((h, w), np.nan, dtype=np.float32)
            np.save(str(depth_raw_path), dummy)
            zero_color = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(depth_color_path), zero_color)
            continue

        if depth_map is None or not np.isfinite(depth_map).any():
            log_message(
                f"WARNING: Invalid or all-NaN depth for {path.name}, "
                f"writing NaN raw + black depth_color."
            )
            dummy = np.full((h, w), np.nan, dtype=np.float32)
            np.save(str(depth_raw_path), dummy)
            zero_color = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(depth_color_path), zero_color)
            continue

        # ------------------------------------------------------
        # Depth -> depth_color (same as DepthWorker)
        # ------------------------------------------------------
        depth_trim = trim_outliers(depth_map, 1, 99)
        depth_norm = normalize_array(depth_trim, min_divider=10)
        depth_rgb = apply_cmap(depth_norm, cmap)

        # Save outputs
        np.save(str(depth_raw_path), depth_map.astype(np.float32))
        cv2.imwrite(str(depth_color_path), depth_rgb.astype(np.uint8))

    log_message("Offline processing finished.")


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Offline depth mapping for saved GelSight RGB images."
    )

    # Config
    parser.add_argument(
        "--gs-config",
        type=str,
        default=None,
        help=(
            "Path to GelSight JSON config. If not provided, "
            "default_config.json is used."
        ),
    )

    # Input data
    parser.add_argument(
        "--root-dir",
        type=str,
        default="scans/succesful_asynchronous_offline_depth_v2",
        help=(
            "Folder containing saved GelSight RGB images "
            "(default: scans/succesful_asynchronous_offline_depth_v2)."
        ),
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="frame_*gs_rgb.png",
        help="Glob pattern for RGB files (default: frame_*_rgb.png).",
    )

    # Zeroing / warm-up
    parser.add_argument(
        "--no-zeroing",
        action="store_true",
        help="Disable live zeroing / warm-up with GelSightMini.",
    )
    parser.add_argument(
        "--n-baseline",
        type=int,
        default=60,
        help="Number of untouched frames for live zeroing (default: 60).",
    )
    parser.add_argument(
        "--zeroing-finite-frac",
        type=float,
        default=0.9,
        help="Finite fraction threshold used while logging zeroing progress.",
    )
    parser.add_argument(
        "--zeroing-max-wait",
        type=float,
        default=60.0,
        help="Max seconds allowed for zeroing (default: 60).",
    )

    # Overwrite behavior
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *_depth_raw.npy and *_depth_color.png files.",
    )

    args = parser.parse_args()

    # ----------------- Load config -----------------
    if args.gs_config is not None:
        cfg_path = args.gs_config
    else:
        cfg_path = "default_config.json"

    log_message(f"Using config: {cfg_path}")
    gs_config = GSConfig(cfg_path)
    cfg = ensure_config(gs_config.config)

    # ----------------- Init Reconstruction3D -----------------
    log_message("Initializing Reconstruction3D...")
    recon = Reconstruction3D(
        image_width=cfg.camera_width,
        image_height=cfg.camera_height,
        use_gpu=cfg.use_gpu,
    )
    if recon.load_nn(cfg.nn_model_path) is None:
        raise RuntimeError(f"Failed to load model from: {cfg.nn_model_path}")
    log_message(f"Model loaded from: {cfg.nn_model_path}")

    # ----------------- Optional live zeroing -----------------
    if not args.no_zeroing:
        log_message("Starting live zeroing phase (sensor must be untouched)...")
        run_live_zeroing(
            recon=recon,
            cfg=cfg,
            n_baseline=args.n_baseline,
            finite_frac_thresh=args.zeroing_finite_frac,
            max_wait_s=args.zeroing_max_wait,
        )
    else:
        log_message("Live zeroing DISABLED (--no-zeroing).")

    # ----------------- Offline folder processing -----------------
    root_dir = Path(args.root_dir)
    process_folder(
        recon=recon,
        cfg=cfg,
        root_dir=root_dir,
        pattern=args.pattern,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        sys.exit(1)
