#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibrate RealSense camera to End-Effector (EE) by clicking 5 points.

Workflow:
 1) Define 3D points in the EE frame (meters): first point = EE origin; next 4 are known gripper features.
 2) Script captures a RealSense color frame and shows it.
 3) Click the 5 corresponding pixels in the SAME ORDER.
 4) We run solvePnP -> T_cam_ee (OpenCV convention). Invert to get T_ee_cam.
 5) Read T_base_ee from robot driver -> compose T_base_cam, T_cam_base.
 6) Print matrices, reprojection error, and save JSON to disk.

Notes:
 - Coordinate consistency is critical. Ensure your 3D points are expressed in the EE/tool frame that your robot driver reports.
 - All lengths in meters. Results printed with 5 decimals.
"""

import os, json, time
from pathlib import Path
import numpy as np
import cv2

# ---- RealSense ----
import pyrealsense2 as rs

# ---- Robot driver (WidowX AI Follower) ----
import trossen_arm
from trossen_arm import Mode

# =========================
# %% USER CONFIG (EDIT THIS)
# =========================
OUT_DIR = Path.home() / "gelsight" / "gsrobotics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROBOT_IP = "192.168.1.99"
MODEL    = trossen_arm.Model.wxai_v0
TOOL     = trossen_arm.StandardEndEffector.wxai_v0_follower

# RealSense color stream config
COLOR_W, COLOR_H, COLOR_FPS = 640, 480, 30

# 3D model points in the EE frame (meters), in the EXACT order you will click:
# P0 = EE origin (tool frame origin) — if your tool frame origin is not physically on the gripper,
#       you MUST put its coordinates in the EE frame anyway (often it's [0,0,0] by definition).
# P1..P4 = distinctive features you can click with known EE-frame coordinates.
# !!! REPLACE THESE WITH YOUR MEASURED/CAD COORDS !!!
P_EE = np.array([
    [ 0.26725,  0.04316,  0.16329],   # P0: EE origin
    [ 0.26725 - 0.0126,  0.04316,  0.16329 + 0.01038],   # P1: example (30 mm +X from origin)
    [ 0.26725 - 0.0126,  0.04316,  0.16329 - 0.01038],   # P2: example (40 mm +Y)
    [ 0.26725 + 0.0126,  0.04316,  0.16329 - 0.01038],   # P3: example (25 mm +Z)
    [ 0.26725 + 0.0126,  0.04316,  0.16329 + 0.01038],   # P4: example (corner)
], dtype=np.float64)

# =========================
# %% HELPERS
# =========================
def rodrigues_to_T(rx, ry, rz, tx, ty, tz):
    """Build 4x4 from Rodrigues (angle-axis) vector [rx,ry,rz] and translation [t*]."""
    rvec = np.array([[rx],[ry],[rz]], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)
    return T

def invert_T(T):
    """Invert 4x4 SE3."""
    R = T[:3,:3]; t = T[:3,3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3,:3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def fmt_T(name, T):
    """Pretty print a transform with 5 decimals."""
    np.set_printoptions(precision=5, suppress=True)
    print(f"\n{name}:")
    print(T)

def project_error(P_obj_ee, uv_obs, K, dist, rvec, tvec):
    proj, _ = cv2.projectPoints(P_obj_ee, rvec, tvec, K, dist)
    proj = proj.reshape(-1,2)
    err = np.linalg.norm(proj - uv_obs, axis=1)
    return err.mean(), err

# =========================
# %% CONNECT REALSENSE
# =========================
def get_intrinsics_and_frame():
    pipe = rs.pipeline()
    cfg  = rs.config()
    cfg.enable_stream(rs.stream.color, COLOR_W, COLOR_H, rs.format.bgr8, COLOR_FPS)
    prof = pipe.start(cfg)
    time.sleep(0.3)  # let auto-exposure settle a bit

    # Grab one frame
    for _ in range(20):
        frames = pipe.wait_for_frames()
        color  = frames.get_color_frame()
        if color:
            img = np.asanyarray(color.get_data())
            break
    else:
        pipe.stop()
        raise RuntimeError("No color frame received from RealSense.")

    # Camera intrinsics
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx,   0.0, intr.ppx],
                  [  0.0 , intr.fy, intr.ppy],
                  [  0.0 ,   0.0,    1.0 ]], dtype=np.float64)
    dist = np.array(intr.coeffs, dtype=np.float64)  # [k1,k2,p1,p2,k3] (others may be zero)

    pipe.stop()
    return K, dist, img

# =========================
# %% CLICK UI
# =========================
class ClickCollector:
    def __init__(self, image, N=5):
        self.image = image.copy()
        self.clone = image.copy()
        self.points = []
        self.N = N
        cv2.namedWindow("Click 5 points in order (P0=EE origin, then P1..P4)")
        cv2.setMouseCallback("Click 5 points in order (P0=EE origin, then P1..P4)", self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < self.N:
            self.points.append((x,y))
            cv2.circle(self.image, (x,y), 4, (0,255,0), -1)
            cv2.putText(self.image, f"P{len(self.points)-1}", (x+6, y-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)

    def run(self):
        while True:
            disp = self.image.copy()
            cv2.imshow("Click 5 points in order (P0=EE origin, then P1..P4)", disp)
            key = cv2.waitKey(10) & 0xFF
            if key == 27:  # ESC
                self.points = []
                break
            if len(self.points) >= self.N:
                break
        cv2.destroyAllWindows()
        return np.array(self.points, dtype=np.float64)

# =========================
# %% ROBOT POSE
# =========================
def connect_robot_and_get_T_base_ee():
    driver = trossen_arm.TrossenArmDriver()
    driver.configure(MODEL, TOOL, ROBOT_IP, False)
    driver.set_all_modes(Mode.position)
    time.sleep(0.1)

    # pose6 = [x,y,z, rx,ry,rz] (meters + Rodrigues angle-axis in radians)
    # If your driver instead returns quaternion, adapt this block accordingly.
    pose6 = driver.get_cartesian_positions()
    x,y,z, rx,ry,rz = [float(v) for v in pose6]
    T_base_ee = rodrigues_to_T(rx, ry, rz, x, y, z)
    return T_base_ee

# =========================
# %% MAIN
# =========================
def main():
    print(">> Reading RealSense intrinsics and capturing a color frame ...")
    K, dist, img = get_intrinsics_and_frame()
    print("   K =\n", K)
    print("   dist =", dist.tolist())

    # Click the 5 points in order
    print("\n>> Click 5 pixels in the following order:")
    print("   P0: EE origin (tool frame origin)")
    for i in range(1,5):
        print(f"   P{i}: known gripper feature with known EE coords (P_EE[{i}])")
    clicker = ClickCollector(img, N=5)
    uv = clicker.run()
    if uv.shape[0] != 5:
        raise RuntimeError("You must click exactly 5 points, in order. Aborting.")

    # Solve PnP: OpenCV returns rvec/tvec that map object(EE) -> camera
    print("\n>> Running solvePnP ...")
    # If you know your points are well-conditioned, ITERATIVE is fine. You can also try P3P/EPNP + refine.
    ok, rvec, tvec = cv2.solvePnP(P_EE, uv, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed.")

    R_cam_ee, _ = cv2.Rodrigues(rvec)
    T_cam_ee = np.eye(4, dtype=np.float64)
    T_cam_ee[:3,:3] = R_cam_ee
    T_cam_ee[:3, 3] = tvec[:,0]

    # Invert to get EE->Cam
    T_ee_cam = invert_T(T_cam_ee)

    # Reprojection sanity check
    mean_px, per_pt = project_error(P_EE, uv, K, dist, rvec, tvec)
    print(f"   Reprojection mean error: {mean_px:.3f} px")
    for i,e in enumerate(per_pt):
        print(f"   P{i} error: {e:.3f} px")

    # Get robot base->ee at this capture
    print("\n>> Reading robot T_base_ee ...")
    T_base_ee = connect_robot_and_get_T_base_ee()

    # Compose base<->cam
    # T_base_cam = T_base_ee @ T_ee_cam
    T_base_cam = T_base_ee @ T_ee_cam
    T_cam_base = invert_T(T_base_cam)

    # Pretty print (5 decimals)
    fmt_T("T_cam_ee  (camera -> ee)", T_cam_ee)
    fmt_T("T_ee_cam  (ee -> camera)", T_ee_cam)
    fmt_T("T_base_ee (base -> ee)  ", T_base_ee)
    fmt_T("T_base_cam(base -> cam)", T_base_cam)
    fmt_T("T_cam_base(cam -> base)", T_cam_base)

    # Save JSON
    ts = time.strftime("%Y%m%d_%H%M%S")
    rec = {
        "timestamp": ts,
        "image_size": [int(img.shape[1]), int(img.shape[0])],
        "K": K.tolist(),
        "dist": dist.tolist(),
        "clicked_uv": uv.tolist(),
        "P_EE_m": P_EE.tolist(),
        "T_cam_ee": T_cam_ee.tolist(),
        "T_ee_cam": T_ee_cam.tolist(),
        "T_base_ee": T_base_ee.tolist(),
        "T_base_cam": T_base_cam.tolist(),
        "T_cam_base": T_cam_base.tolist(),
        "reproj_mean_px": float(mean_px),
        "reproj_per_point_px": [float(x) for x in per_pt],
    }
    out_json = OUT_DIR / f"cam_to_ee_click_{ts}.json"
    with open(out_json, "w") as f:
        json.dump(rec, f, indent=2)

    # Save annotated image
    annotated = img.copy()
    for i,(u,v) in enumerate(uv.astype(int)):
        cv2.circle(annotated, (u,v), 4, (0,255,0), -1)
        cv2.putText(annotated, f"P{i}", (u+6, v-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    out_png = OUT_DIR / f"clicked_{ts}.png"
    cv2.imwrite(str(out_png), annotated)

    # Summary
    print(f"\n>> Saved:\n   {out_json}\n   {out_png}")
    print("\nDone.")

if __name__ == "__main__":
    main()
