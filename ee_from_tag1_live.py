#!/usr/bin/env python3
# Real-time AprilTag EE pose from Tag 1 with one-shot T_1_0 calibration.
import sys, time, json
from pathlib import Path
import numpy as np
import cv2

# ---------- RealSense ----------
try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 not found. pip install pyrealsense2")

# ---------- Camera intrinsics (your 640x480) ----------
K = np.array([[385.4389953613281, 0.0,                316.2204895019531],
              [0.0,               384.87786865234375, 240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)
dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)
IMG_W, IMG_H, FPS = 640, 480, 15
RS_SERIAL = None  # set serial string if multiple cameras

# ---------- AprilTag setup (36h11, 20mm) ----------
aruco = cv2.aruco
DICT = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
PARAMS = aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
PARAMS.cornerRefinementWinSize = 5
DETECTOR = aruco.ArucoDetector(DICT, PARAMS)
TAG_SIZE_M = 0.020  # 20 mm

# ---------- SE(3) helpers ----------
def rvec_tvec_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.reshape(3)
    return T

def invert_T(T):
    R = T[:3, :3]; t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3,  3] = -R.T @ t
    return Ti

def T_to_rpy_xyz(T):
    R = T[:3, :3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy >= 1e-6:
        roll  = np.arctan2(R[2,1], R[2,2])
        pitch = np.arctan2(-R[2,0], sy)
        yaw   = np.arctan2(R[1,0], R[0,0])
    else:
        roll  = np.arctan2(-R[1,2], R[1,1])
        pitch = np.arctan2(-R[2,0], sy)
        yaw   = 0.0
    return np.array([roll, pitch, yaw]), T[:3, 3].copy()

def draw_pose_axes(img, K, dist, rvec, tvec, length=0.02):
    try: cv2.drawFrameAxes(img, K, dist, rvec, tvec, length)
    except Exception: pass

def project_tag_corners(T_cam_tag, K, dist, tag_size=TAG_SIZE_M):
    s = tag_size / 2.0
    objp = np.array([[-s, -s, 0],
                     [ s, -s, 0],
                     [ s,  s, 0],
                     [-s,  s, 0]], dtype=np.float32)
    R = T_cam_tag[:3, :3]; t = T_cam_tag[:3,  3].reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)
    imgpts, _ = cv2.projectPoints(objp, rvec, t, K, dist)
    return imgpts.reshape(-1, 2).astype(int)

# ---------- Pose from corners via solvePnP ----------
# Corner order from OpenCV aruco is: top-left, top-right, bottom-right, bottom-left (CCW)
def pose_from_corners(corner, tag_size=TAG_SIZE_M):
    # corner shape: (1,4,2) or (4,1,2) or (4,2)
    c = np.squeeze(corner)  # -> (4,2)
    if c.shape != (4,2):
        c = c.reshape(4,2)
    # 3D model points centered at tag center (z=0 plane)
    s = tag_size / 2.0
    objp = np.array([[-s,  s, 0],  # NOTE: align with top-left, top-right, bottom-right, bottom-left
                     [ s,  s, 0],
                     [ s, -s, 0],
                     [-s, -s, 0]], dtype=np.float32)
    imgp = c.astype(np.float32)

    # Prefer IPPE square if available (more stable for planar squares)
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=flag)
    if not ok:
        # Fallback to iterative
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError("solvePnP failed")
    return rvec.reshape(3), tvec.reshape(3)

# ---------- Calibration state ----------
T_1_0 = None
CALIB_JSON = Path("ee_from_tag1_T10.json")

def save_T10():
    if T_1_0 is None:
        print("[WARN] T_1_0 is None; not saving."); return
    CALIB_JSON.write_text(json.dumps({"T_1_0": T_1_0.tolist()}, indent=2))
    print(f"[INFO] Saved T_1_0 to {CALIB_JSON}")

def load_T10():
    global T_1_0
    if not CALIB_JSON.exists():
        print(f"[WARN] {CALIB_JSON} not found."); return
    data = json.loads(CALIB_JSON.read_text())
    T_1_0 = np.array(data["T_1_0"], dtype=np.float64)
    print(f"[INFO] Loaded T_1_0 from {CALIB_JSON}")

# ---------- RealSense (robust) ----------
def list_devices():
    ctx = rs.context()
    devs = []
    for d in ctx.query_devices():
        info = {
            "name": d.get_info(rs.camera_info.name) if d.supports(rs.camera_info.name) else "Unknown",
            "serial": d.get_info(rs.camera_info.serial_number) if d.supports(rs.camera_info.serial_number) else "Unknown",
            "line": d.get_info(rs.camera_info.product_line) if d.supports(rs.camera_info.product_line) else "Unknown",
            "usb": d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else "Unknown",
        }
        devs.append(info)
    return devs

def start_pipeline(width=IMG_W, height=IMG_H, fps=FPS, serial=RS_SERIAL, retries=3):
    devs = list_devices()
    if not devs:
        print("[ERROR] No RealSense devices detected. Check USB3 cable/port/power.", file=sys.stderr)
    else:
        print("[INFO] Found RealSense devices:")
        for d in devs:
            print(f"  - {d['name']} | serial={d['serial']} | line={d['line']} | usb={d['usb']}")
    cfg = rs.config()
    if serial:
        cfg.enable_device(serial); print(f"[INFO] Binding to serial: {serial}")
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    last_err = None
    for i in range(1, retries+1):
        try:
            pipe = rs.pipeline(); pipe.start(cfg)
            print(f"[INFO] Pipeline started (attempt {i}/{retries}) at {width}x{height}@{fps}.")
            return pipe, cfg
        except Exception as e:
            last_err = e; print(f"[WARN] start failed ({i}/{retries}): {e}"); time.sleep(0.5)
    raise RuntimeError(f"Failed to start pipeline after {retries} attempts: {last_err}")

def wait_color(pipe, cfg, timeout_ms=2000, max_restarts=2):
    restarts = 0
    while True:
        try:
            fs = pipe.wait_for_frames(timeout_ms)
            color = fs.get_color_frame()
            if color and color.get_data():
                return color
            raise RuntimeError("Color frame missing")
        except Exception as e:
            print(f"[WARN] {e}; restarting ({restarts+1}/{max_restarts})")
            try: pipe.stop()
            except Exception: pass
            time.sleep(0.2)
            try: pipe.start(cfg)
            except Exception as e2: print(f"[WARN] restart failed: {e2}")
            restarts += 1
            if restarts > max_restarts:
                raise RuntimeError("Repeated timeouts; giving up.") from e

# ---------- Main ----------
def main():
    global T_1_0
    np.set_printoptions(precision=6, suppress=True)

    pipe, cfg = start_pipeline()
    for _ in range(8):
        try: wait_color(pipe, cfg, 2000)
        except Exception as e: print(f"[WARN] settle: {e}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    fps_t0, fps_n, fps_val = time.time(), 0, 0.0
    print("[INFO] Keys: c = calibrate (needs IDs 1 and 0), s = save, l = load, q = quit")

    while True:
        try:
            color = wait_color(pipe, cfg, 2000)
        except Exception as e:
            print(f"[ERROR] {e}"); break

        frame = np.asanyarray(color.get_data())

        # Detect tags
        corners, ids, _ = DETECTOR.detectMarkers(frame)
        tag_pose = {}
        if ids is not None and len(ids) > 0:
            aruco.drawDetectedMarkers(frame, corners, ids)
            for c, tid in zip(corners, ids.flatten()):
                try:
                    rvec, tvec = pose_from_corners(c, TAG_SIZE_M)
                except Exception as e:
                    # if a single tag pose fails, skip it
                    continue
                T_cam_tag = rvec_tvec_to_T(rvec, tvec)
                tag_pose[int(tid)] = (rvec, tvec, T_cam_tag)
                draw_pose_axes(frame, K, dist, rvec, tvec, 0.02)

        # Inference of Tag 0 (EE) from Tag 1
        inferred_T_cam_0 = None
        if T_1_0 is not None and 1 in tag_pose:
            T_cam_1 = tag_pose[1][2]
            inferred_T_cam_0 = T_cam_1 @ T_1_0
            pts = project_tag_corners(inferred_T_cam_0, K, dist, TAG_SIZE_M)
            cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
            R0 = inferred_T_cam_0[:3, :3]; t0 = inferred_T_cam_0[:3, 3]
            rvec0, _ = cv2.Rodrigues(R0)
            draw_pose_axes(frame, K, dist, rvec0, t0, 0.02)
            cv2.putText(frame, "Inferred Tag 0 (EE)", pts[0], font, 0.6, (0,255,255), 2, cv2.LINE_AA)

        # If both visible, mark measured Tag 0
        if ids is not None and 0 in [int(i) for i in ids.flatten().tolist()]:
            try:
                idx0 = [int(i) for i in ids.flatten().tolist()].index(0)
                c0 = tuple(np.mean(corners[idx0][0], axis=0).astype(int))
                cv2.putText(frame, "Measured Tag 0", c0, font, 0.6, (0,200,0), 2, cv2.LINE_AA)
            except Exception:
                pass

        # HUD + pose readout (prefer inferred)
        y0 = 24
        cv2.putText(frame,
            f"APRILTAG 36h11 | size=20mm | {'CALIBRATED' if T_1_0 is not None else 'NOT CALIBRATED'}",
            (10, y0), font, 0.6, (0,255,0) if T_1_0 is not None else (0,0,255), 2, cv2.LINE_AA)

        T_cam_ee, source = None, ""
        if inferred_T_cam_0 is not None:
            T_cam_ee, source = inferred_T_cam_0, "EE (from Tag 1 + T_1_0)"
        elif 0 in tag_pose:
            T_cam_ee, source = tag_pose[0][2], "EE (direct Tag 0)"
        if T_cam_ee is not None:
            rpy, xyz = T_to_rpy_xyz(T_cam_ee)
            x,y,z = xyz; roll,pitch,yaw = rpy
            lines = [
                source,
                f"x={x:+.5f} m  y={y:+.5f} m  z={z:+.5f} m",
                f"roll={roll:+.5f} rad  pitch={pitch:+.5f} rad  yaw={yaw:+.5f} rad",
            ]
            for i, t in enumerate(lines, start=1):
                cv2.putText(frame, t, (10, y0 + 22*i), font, 0.6, (255,255,255), 2, cv2.LINE_AA)

        # FPS
        fps_n += 1
        t1 = time.time()
        if t1 - fps_t0 >= 0.5:
            fps_val = fps_n / (t1 - fps_t0); fps_t0, fps_n = t1, 0
        cv2.putText(frame, f"{fps_val:4.1f} FPS", (IMG_W - 120, 30), font, 0.7, (255,255,255), 2, cv2.LINE_AA)

        cv2.imshow("EE from Tag1 (live)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            if 1 in tag_pose and 0 in tag_pose:
                T_cam_1 = tag_pose[1][2]; T_cam_0 = tag_pose[0][2]
                T_1_0 = invert_T(T_cam_1) @ T_cam_0
                print("\n[CALIB] Updated T_1_0 (Tag1 -> Tag0):")
                print(T_1_0)
            else:
                print("[CALIB] Need BOTH tags visible (IDs 1 and 0).")
        elif key == ord('s'):
            save_T10()
        elif key == ord('l'):
            load_T10()

    try: pipe.stop()
    except Exception: pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
