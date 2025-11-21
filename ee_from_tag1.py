#!/usr/bin/env python3
# ee_from_tag1_live.py — Two-tag EE pose (36h11, 20 mm) with live RealSense
# - Tag 0 (ID0) at EE origin (center == EE position, axes aligned if possible)
# - Tag 1 (ID1) rigid to EE but always visible
# No files / JSON needed. Intrinsics are pasted; calibration is done live.

import sys, time
import numpy as np
import cv2
import pyrealsense2 as rs

# =========================
# USER CONFIG (edit here)
# =========================
# Factory intrinsics you printed earlier:
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# AprilTag family & IDs
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
ID0  = 0  # at EE origin
ID1  = 1  # always visible
TAG_SIZE_M = 0.02  # 20 mm

# Optional: if you already know base<-camera, paste here to also print base<-ee
T_BASE_CAM = None
# T_BASE_CAM = np.array([  # example
#     [-0.01312,  0.32037, -0.94720, 0.38470],
#     [ 0.99949, -0.02335, -0.02175, 0.08240],
#     [-0.02909, -0.94701, -0.31990, 0.21788],
#     [ 0.     ,  0.     ,  0.     , 1.     ]], dtype=np.float64)

# If you want to run `--run` without calibrating each time, paste your known T_ee_tag1 here:
T_EE_TAG1_INIT = None  # set to a 4x4 if you already know it

# RealSense stream
W, H, FPS = 640, 480, 30
RS_SERIAL  = None  # optionally pin camera by serial string

# =========================
# Helpers
# =========================
def invert_T(T):
    R, t = T[:3,:3], T[:3,3]
    Ti = np.eye(4); Ti[:3,:3] = R.T; Ti[:3,3] = -R.T @ t
    return Ti

def rvec_tvec_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4); T[:3,:3] = R; T[:3,3] = tvec.reshape(3)
    return T

def fmt_T(name, T):
    np.set_printoptions(precision=5, suppress=True)
    print(f"\n{name}:\n{T}")

def ypr_from_R(R):
    # OpenCV RQDecomp3x3 returns degrees
    angles, *_ = cv2.RQDecomp3x3(R)
    pitch, yaw, roll = angles
    return float(yaw), float(pitch), float(roll)

def get_pipe():
    pipe = rs.pipeline()
    cfg  = rs.config()
    if RS_SERIAL:
        cfg.enable_device(RS_SERIAL)
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    prof = pipe.start(cfg)
    return pipe

def get_frame(pipe, settle=10, timeout_s=5.0):
    # warmup
    for _ in range(settle):
        pipe.wait_for_frames()
    # get one
    t0 = time.time()
    while True:
        if time.time() - t0 > timeout_s:
            raise RuntimeError("Timed out waiting for color frame.")
        fs = pipe.wait_for_frames()
        c  = fs.get_color_frame()
        if c: return np.asanyarray(c.get_data())

def detect(img, want_ids):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, DICT)
    out = {}
    if ids is None: return out
    ids = ids.flatten()
    for c, mid in zip(corners, ids):
        if mid not in want_ids: continue
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            np.array([c]), TAG_SIZE_M, K, dist
        )
        rvec, tvec = rvecs[0].reshape(3,1), tvecs[0].reshape(3,1)
        T = rvec_tvec_to_T(rvec, tvec)
        area = float(cv2.contourArea(c.reshape(-1,2).astype(np.float32)))
        out[int(mid)] = (T, area, rvec, tvec, c)
    return out

def draw_axes(img, entries):
    for _, (T, _, rvec, tvec, c) in entries.items():
        cv2.aruco.drawDetectedMarkers(img, [c])
        cv2.drawFrameAxes(img, K, dist, rvec, tvec, TAG_SIZE_M*0.5)

# =========================
# Modes
# =========================
def calibrate_once():
    """
    Waits until both ID0 and ID1 are visible.
    Computes T_ee_tag1 = inv(T_cam_tag0) @ T_cam_tag1
    (Assuming Tag0 frame == EE frame.)
    """
    print("Calibration: show both Tag 0 (EE origin) and Tag 1 in view...")
    pipe = get_pipe()
    try:
        while True:
            img = get_frame(pipe)
            poses = detect(img, {ID0, ID1})
            if ID0 in poses and ID1 in poses:
                T_cam_tag0, _, r0, t0, c0 = poses[ID0]
                T_cam_tag1, _, r1, t1, c1 = poses[ID1]
                T_ee_tag1 = invert_T(T_cam_tag0) @ T_cam_tag1

                fmt_T("T_cam_tag0 (camera <- tag0)", T_cam_tag0)
                fmt_T("T_cam_tag1 (camera <- tag1)", T_cam_tag1)
                fmt_T("T_ee_tag1  (EE <- tag1)",     T_ee_tag1)

                # quick pose readout
                y,p,r = ypr_from_R(T_ee_tag1[:3,:3])
                t = T_ee_tag1[:3,3]
                print(f"\nEE<-Tag1 | pos (m): [{t[0]:.5f}, {t[1]:.5f}, {t[2]:.5f}]")
                print(f"EE<-Tag1 | yaw/pitch/roll (deg): {y:.3f}, {p:.3f}, {r:.3f}")

                draw_axes(img, {ID0:poses[ID0], ID1:poses[ID1]})
                cv2.imshow("calibrate (press any key to accept)", img)
                cv2.waitKey(0); cv2.destroyAllWindows()
                return T_ee_tag1
            # show passthrough while waiting
            cv2.imshow("calibrate: need both tags", img)
            if cv2.waitKey(1) & 0xFF == 27:
                cv2.destroyAllWindows()
                raise KeyboardInterrupt("Cancelled.")
    finally:
        pipe.stop()

def run_with_tag1(T_ee_tag1):
    """
    Uses Tag 1 only to compute:
      T_cam_ee = T_cam_tag1 @ inv(T_ee_tag1)
      (optional) T_base_ee = T_base_cam @ T_cam_ee
    Prints pose every time Tag 1 is seen; shows axes overlay.
    """
    print("Runtime: using Tag 1 only. Press Esc to quit.")
    pipe = get_pipe()
    try:
        while True:
            img = get_frame(pipe, settle=1)
            poses = detect(img, {ID1})
            if ID1 in poses:
                T_cam_tag1, area, r1, t1, c1 = poses[ID1]
                T_tag1_ee = invert_T(T_ee_tag1)
                T_cam_ee  = T_cam_tag1 @ T_tag1_ee
                T_ee_cam  = invert_T(T_cam_ee)

                fmt_T("T_cam_ee (camera <- EE)", T_cam_ee)
                t = T_cam_ee[:3,3]
                y,p,r = ypr_from_R(T_cam_ee[:3,:3])
                print(f"EE wrt CAMERA | pos (m): [{t[0]:.5f}, {t[1]:.5f}, {t[2]:.5f}]")
                print(f"EE wrt CAMERA | yaw/pitch/roll (deg): {y:.3f}, {p:.3f}, {r:.3f}")
                if T_BASE_CAM is not None:
                    T_base_ee = T_BASE_CAM @ T_cam_ee
                    fmt_T("T_base_ee (base <- EE) [via camera]", T_base_ee)

                draw_axes(img, {ID1:poses[ID1]})
            cv2.imshow("tag1 runtime", img)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()

# =========================
# Entry
# =========================
def main():
    mode = "--live" if len(sys.argv)==1 else sys.argv[1]
    if mode == "--calibrate":
        T_ee_tag1 = calibrate_once()
        print("\n=== COPY THIS IF YOU WANT TO HARD-CODE IT LATER ===")
        print(repr(T_ee_tag1.tolist()))
    elif mode == "--run":
        if T_EE_TAG1_INIT is None:
            print("Set T_EE_TAG1_INIT at the top (4x4) or run --live/--calibrate first.")
            sys.exit(1)
        run_with_tag1(np.array(T_EE_TAG1_INIT, dtype=np.float64))
    elif mode == "--live":
        T_ee_tag1 = calibrate_once()
        run_with_tag1(T_ee_tag1)
    else:
        print("Usage:")
        print("  python3 ee_from_tag1_live.py --calibrate   # compute T_ee_tag1 once (both tags visible)")
        print("  python3 ee_from_tag1_live.py --run         # use Tag1 only (requires T_EE_TAG1_INIT)")
        print("  python3 ee_from_tag1_live.py --live        # calibrate then run (default)")
        sys.exit(1)

if __name__ == "__main__":
    main()
