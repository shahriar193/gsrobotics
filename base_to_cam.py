#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate RealSense camera to ROBOT BASE using 5 clicked correspondences.

You will:
 1) Define 5 known 3D points in the ROBOT BASE frame (meters) that are visible in the image.
 2) Click the same 5 points in the SAME ORDER in the RealSense color frame.
This solves solvePnP(P_BASE -> uv), which yields T_cam_base (base pose in camera frame).
We invert to get T_base_cam.

No robot driver calls are needed (EE pose not used).

Outputs:
 - T_cam_base (camera <- base)
 - T_base_cam (base <- camera)  [this is typically what you want]
 - Reprojection error
 - JSON + annotated PNG saved to disk
"""

import os, json, time
from pathlib import Path
import numpy as np
import cv2
import pyrealsense2 as rs

# =========================
# %% USER CONFIG (EDIT THIS)
# =========================
OUT_DIR = Path.home() / "gelsight" / "gsrobotics" / "cam_calib" / "transformation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# RealSense color stream config
COLOR_W, COLOR_H, COLOR_FPS = 640, 480, 30

# 3D points expressed in the ROBOT BASE frame (meters), in the EXACT order you will click.
# These must be the coordinates of the same physical features you’ll click in the image.
# Replace with your measured/base-frame coordinates.
P_BASE = np.array([
    [ 0.26725,  0.04316,  0.16329],   # P0: EE origin
    [ 0.26725 - 0.0126,  0.04316,  0.16329 + 0.01038],   # P1: example (30 mm +X from origin)
    [ 0.26725 - 0.0126,  0.04316,  0.16329 - 0.01038],   # P2: example (40 mm +Y)
    [ 0.26725 + 0.0126,  0.04316,  0.16329 - 0.01038],   # P3: example (25 mm +Z)
    [ 0.26725 + 0.0126,  0.04316,  0.16329 + 0.01038],   # P4: example (corner)
], dtype=np.float64)

# =========================
# %% HELPERS
# =========================
def invert_T(T):
    R = T[:3,:3]; t = T[:3,3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3,:3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def fmt_T(name, T):
    np.set_printoptions(precision=5, suppress=True)
    print(f"\n{name}:")
    print(T)

def project_error(P_obj, uv_obs, K, dist, rvec, tvec):
    proj, _ = cv2.projectPoints(P_obj, rvec, tvec, K, dist)
    proj = proj.reshape(-1,2)
    err = np.linalg.norm(proj - uv_obs, axis=1)
    return err.mean(), err

def get_intrinsics_and_frame():
    pipe = rs.pipeline()
    cfg  = rs.config()
    cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, COLOR_FPS)
    prof = pipe.start(cfg)
    # let exposure settle a bit
    for _ in range(15):
        frames = pipe.wait_for_frames()
    frames = pipe.wait_for_frames()
    color  = frames.get_color_frame()
    if not color:
        pipe.stop()
        raise RuntimeError("No color frame received from RealSense.")
    img = np.asanyarray(color.get_data())
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx,   0.0, intr.ppx],
                  [  0.0 , intr.fy, intr.ppy],
                  [  0.0 ,   0.0,    1.0 ]], dtype=np.float64)
    dist = np.array(intr.coeffs, dtype=np.float64)
    pipe.stop()
    return K, dist, img

class ClickCollector:
    def __init__(self, image, N=5):
        self.image = image.copy()
        self.points = []
        self.N = N
        cv2.namedWindow("Click 5 points in order (P0..P4)")
        cv2.setMouseCallback("Click 5 points in order (P0..P4)", self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < self.N:
            self.points.append((x,y))
            cv2.circle(self.image, (x,y), 4, (0,255,0), -1)
            cv2.putText(self.image, f"P{len(self.points)-1}", (x+6, y-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

    def run(self):
        while True:
            cv2.imshow("Click 5 points in order (P0..P4)", self.image)
            key = cv2.waitKey(10) & 0xFF
            if key == 27:  # ESC -> abort
                self.points = []
                break
            if len(self.points) >= self.N:
                break
        cv2.destroyAllWindows()
        return np.array(self.points, dtype=np.float64)

# =========================
# %% MAIN
# =========================
def main():
    print(">> Reading RealSense intrinsics and capturing a color frame ...")
    K, dist, img = get_intrinsics_and_frame()
    print("   K =\n", K)
    print("   dist =", dist.tolist())

    # Click the 5 points in order
    print("\n>> Click 5 pixels in the following order: P0, P1, P2, P3, P4")
    print("   Make sure they match the same 3D points you defined in P_BASE (base frame).")
    clicker = ClickCollector(img, N=5)
    uv = clicker.run()
    if uv.shape[0] != 5:
        raise RuntimeError("You must click exactly 5 points, in order. Aborting.")

    # Solve PnP with BASE-frame points -> returns rvec,tvec such that:
    # X_cam = R * X_base + t  ==>  this is T_cam_base
    print("\n>> Running solvePnP (BASE-frame points) ...")
    ok, rvec, tvec = cv2.solvePnP(P_BASE, uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed.")

    R_cam_base, _ = cv2.Rodrigues(rvec)
    T_cam_base = np.eye(4, dtype=np.float64)
    T_cam_base[:3,:3] = R_cam_base
    T_cam_base[:3, 3] = tvec[:,0]

    # Invert to get BASE<-CAM
    T_base_cam = invert_T(T_cam_base)

    # Reprojection sanity check
    mean_px, per_pt = project_error(P_BASE, uv, K, dist, rvec, tvec)
    print(f"   Reprojection mean error: {mean_px:.3f} px")
    for i,e in enumerate(per_pt):
        print(f"   P{i} error: {e:.3f} px")

    # Pretty print (5 decimals)
    fmt_T("T_cam_base (camera <- base)", T_cam_base)
    fmt_T("T_base_cam (base <- camera)", T_base_cam)

    # Save JSON + annotated image
    ts = time.strftime("%Y%m%d_%H%M%S")
    rec = {
        "timestamp": ts,
        "image_size": [int(img.shape[1]), int(img.shape[0])],
        "K": K.tolist(),
        "dist": dist.tolist(),
        "clicked_uv": uv.tolist(),
        "P_BASE_m": P_BASE.tolist(),
        "T_cam_base": T_cam_base.tolist(),
        "T_base_cam": T_base_cam.tolist(),
        "reproj_mean_px": float(mean_px),
        "reproj_per_point_px": [float(x) for x in per_pt],
    }
    out_json = OUT_DIR / f"cam_to_base_click_{ts}.json"
    with open(out_json, "w") as f:
        json.dump(rec, f, indent=2)

    annotated = img.copy()
    for i,(u,v) in enumerate(uv.astype(int)):
        cv2.circle(annotated, (u,v), 4, (0,255,0), -1)
        cv2.putText(annotated, f"P{i}", (u+6, v-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    out_png = OUT_DIR / f"clicked_{ts}.png"
    cv2.imwrite(str(out_png), annotated)

    print(f"\n>> Saved:\n   {out_json}\n   {out_png}\nDone.")

if __name__ == "__main__":
    main()
