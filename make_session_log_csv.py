#!/usr/bin/env python3
"""
make_session_log_csv.py

Scan a session directory for frame_XXXXXX_meta.json files and write a CSV log with:
- exact timestamp (UTC string + numeric epochs)
- end-effector coordinates and orientation
- gripper situation (open / initial_touch / closed)
- gripper opening (meters)
- 4 corner points (x,y,z for each)
- boundary x position and related contact info
- filenames for rgb, depth_color, and rs_rgb images
"""

import os
import json
import csv
import argparse
from pathlib import Path


def infer_gripper_state(phase: str) -> str:
    """
    Map phase string to a simpler gripper situation label.
    - "open"          -> "open"
    - "initial_touch" -> "initial_touch"
    - everything else -> "closed"  (e.g. "press")
    """
    phase_l = (phase or "").lower()
    if phase_l == "open":
        return "open"
    if phase_l == "initial_touch":
        return "initial_touch"
    # treat "press" and any other phase as closed
    return "closed"


def collect_meta_files(session_dir: Path):
    """Return a sorted list of all frame_*_meta.json paths in the session directory."""
    metas = sorted(session_dir.glob("frame_*_meta.json"))
    return metas


def process_session(session_dir: Path, out_csv: Path):
    meta_files = collect_meta_files(session_dir)
    if not meta_files:
        print(f"No frame_*_meta.json files found in {session_dir}")
        return

    # Define CSV columns
    fieldnames = [
        "frame_idx",
        "phase",
        "gripper_state",
        "timestamp_utc",
        "gs_epoch_s",
        "rs_epoch_s",

        "gripper_opening_m",

        "ee_x",
        "ee_y",
        "ee_z",
        "ee_qx",
        "ee_qy",
        "ee_qz",
        "ee_qw",

        "corner_tl_x",
        "corner_tl_y",
        "corner_tl_z",
        "corner_tr_x",
        "corner_tr_y",
        "corner_tr_z",
        "corner_br_x",
        "corner_br_y",
        "corner_br_z",
        "corner_bl_x",
        "corner_bl_y",
        "corner_bl_z",

        "x_robot",
        "z_robot",
        "x_boundary",
        "dx",
        # "touch_geom",
        # "contact_area_px",

        "rgb_name",
        "depth_color_name",
        "rs_rgb_name",
    ]

    with out_csv.open("w", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()

        for meta_path in meta_files:
            with meta_path.open("r") as f:
                meta = json.load(f)

            row = {k: "" for k in fieldnames}

            # Basic identifiers
            frame_idx = meta.get("frame_idx", None)
            phase = meta.get("phase", "")
            gripper_state = infer_gripper_state(phase)

            ts = meta.get("timestamp", {}) or {}
            utc = ts.get("utc", "")
            gs_epoch = ts.get("gs_epoch_s", "")
            rs_epoch = ts.get("rs_epoch_s", "")

            gripper_opening = meta.get("gripper_opening_m", "")

            ee = meta.get("end_effector", {}) or {}
            xyz = ee.get("xyz_m", [None, None, None])
            quat = ee.get("quat_xyzw", [None, None, None, None])
            corners = ee.get("corners", {}) or {}
            geom = ee.get("geom_contact", {}) or {}

            # Corner points
            tl = corners.get("top_left",     [None, None, None])
            tr = corners.get("top_right",    [None, None, None])
            br = corners.get("bottom_right", [None, None, None])
            bl = corners.get("bottom_left",  [None, None, None])

            # Contact info
            x_robot = geom.get("x_robot", "")
            z_robot = geom.get("z_robot", "")
            x_boundary = geom.get("x_boundary", "")
            dx = geom.get("dx", "")
            touch_geom = geom.get("touch_geom", "")

            sensor_contact = meta.get("sensor_contact", {}) or {}
            contact_area_px = sensor_contact.get("contact_area_px", "")

            # Image file names (relative to session dir)
            # From meta file name: frame_000001_meta.json -> frame_000001_*.*
            stem = meta_path.stem  # e.g. "frame_000001_meta"
            # extract "frame_000001"
            if stem.endswith("_meta"):
                base = stem[:-5]
            else:
                base = stem

            rgb_name = f"{base}_rgb.png"
            depth_color_name = f"{base}_depth_color.png"

            rs = meta.get("realsense", {}) or {}
            rs_rgb_name = f"{base}_rs_rgb.png" if rs else ""

            # Fill row
            row["frame_idx"] = frame_idx
            row["phase"] = phase
            row["gripper_state"] = gripper_state
            row["timestamp_utc"] = utc
            row["gs_epoch_s"] = gs_epoch
            row["rs_epoch_s"] = rs_epoch

            row["gripper_opening_m"] = gripper_opening

            row["ee_x"] = xyz[0]
            row["ee_y"] = xyz[1]
            row["ee_z"] = xyz[2]
            row["ee_qx"] = quat[0]
            row["ee_qy"] = quat[1]
            row["ee_qz"] = quat[2]
            row["ee_qw"] = quat[3]

            row["corner_tl_x"] = tl[0]
            row["corner_tl_y"] = tl[1]
            row["corner_tl_z"] = tl[2]
            row["corner_tr_x"] = tr[0]
            row["corner_tr_y"] = tr[1]
            row["corner_tr_z"] = tr[2]
            row["corner_br_x"] = br[0]
            row["corner_br_y"] = br[1]
            row["corner_br_z"] = br[2]
            row["corner_bl_x"] = bl[0]
            row["corner_bl_y"] = bl[1]
            row["corner_bl_z"] = bl[2]

            row["x_robot"] = x_robot
            row["z_robot"] = z_robot
            row["x_boundary"] = x_boundary
            row["dx"] = dx
            # row["touch_geom"] = touch_geom
            # row["contact_area_px"] = contact_area_px

            row["rgb_name"] = rgb_name
            row["depth_color_name"] = depth_color_name
            row["rs_rgb_name"] = rs_rgb_name

            writer.writerow(row)

    print(f"Wrote CSV log with {len(meta_files)} frames to: {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Create a CSV log from frame_XXXXXX_meta.json files in a session directory."
    )
    parser.add_argument(
        "session_dir",
        type=str,
        help="Path to the session directory (containing frame_XXXXXX_meta.json files).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="session_log.csv",
        help="Output CSV filename (default: session_log.csv in the session dir).",
    )
    args = parser.parse_args()

    session_dir = Path(args.session_dir).resolve()
    if not session_dir.is_dir():
        print(f"ERROR: {session_dir} is not a directory.")
        return

    out_csv = Path(args.out)
    if not out_csv.is_absolute():
        out_csv = session_dir / out_csv

    

    process_session(session_dir, out_csv)


if __name__ == "__main__":
    main()
