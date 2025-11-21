#!/usr/bin/env python3
# ee_from_tag_live_cam_to_ee.py
# Live T_c_e = T_c_tag_live @ T_tag_to_e using AprilTag 36h11 id=2
# - Uses OpenCV ArUco just for detection; pose from solvePnP (IPPE if available)
# - Press 'q' to quit

import sys, time, numpy as np, cv2

# ==== CAMERA INTRINSICS (RealSense color @ 640x480) ====
K = np.array([[385.4389953613281,   0.0,               316.2204895019531],
              [0.0,                 384.87786865234375,240.33718872070312],
              [0.0,                 0.0,                1.0]], dtype=np.float64)

dist = np.array([-0.05274650454521179,  0.05903208255767822,
                 -0.00027341238455846906, 0.0007520649232901633,
                 -0.018650885671377182], dtype=np.float64)

# ==== APRILTAG ====
TAG_ID      = 0
TAG_SIZE_M  = 0.025  # 20 mm
USE_RS      = True   # try RealSense first

# ==== YOUR FIXED CALIBRATION (tag -> EE) ====
T_tag_to_e = np.array([
    [0.03432, 0.99925, -0.01791, -0.01202],
    [-0.99803, 0.03333, -0.05309, -0.03194],
    [-0.05245, 0.01970, 0.99843, -0.02019],
    [0.00000, 0.00000, 0.00000, 1.00000],
], dtype=np.float64)

# ==== helpers ====
def rodrigues_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3, 3] = tvec.reshape(3)
    return T

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def build_detector():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not available. Install OpenCV-contrib.")
    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError("OpenCV build lacks DICT_APRILTAG_36h11.")
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    # permissive for small/blurred tags
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate   = 0.02
    params.maxMarkerPerimeterRate   = 4.0
    params.cornerRefinementMethod   = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dic, params)

_DET = None
def detect_tag_corners(gray, tag_id):
    global _DET
    if _DET is None:
        _DET = build_detector()
    corners, ids, _ = _DET.detectMarkers(gray)
    if ids is None:
        return None, "No tags"
    ids = ids.flatten()
    if tag_id not in ids:
        return None, f"Seen {ids.tolist()}, not {tag_id}"
    idx = int(np.where(ids == tag_id)[0][0])
    c = corners[idx].reshape(4,2)  # TL, TR, BR, BL (OpenCV order)
    return c, "OK"

def pose_from_square_pnp(corners_2d, K, dist, size_m):
    s = float(size_m)
    obj = np.array([[-s/2,  s/2, 0.0],   # TL
                    [ s/2,  s/2, 0.0],   # TR
                    [ s/2, -s/2, 0.0],   # BR
                    [-s/2, -s/2, 0.0]],  # BL
                   dtype=np.float64).reshape(-1,1,3)
    img = corners_2d.astype(np.float64).reshape(-1,1,2)
    flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("solvePnP failed for tag pose.")
    return rvec, tvec, rodrigues_to_T(rvec, tvec)

def init_capture():
    if USE_RS:
        try:
            import pyrealsense2 as rs
        except Exception as e:
            print("[WARN] pyrealsense2 not available; using webcam.", e)
            cap = cv2.VideoCapture(0)
            if not cap.isOpened(): raise RuntimeError("No camera.")
            return cap, None
        pipe = rs.pipeline()
        cfg  = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipe.start(cfg)
        return None, (rs, pipe)
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened(): raise RuntimeError("No camera.")
        return cap, None

def read_frame(cap, rs_pair):
    if rs_pair is None:
        ok, frame = cap.read()
        if not ok: raise RuntimeError("Failed to read frame.")
        return frame
    else:
        rs, pipe = rs_pair
        f = pipe.wait_for_frames()
        c = f.get_color_frame()
        if not c: raise RuntimeError("No RS color frame.")
        return np.asanyarray(c.get_data())

def main():
    print(f"[INFO] OpenCV: {cv2.__version__}")
    cap, rs_pair = init_capture()
    cv2.namedWindow("live", cv2.WINDOW_NORMAL)

    last_print_t = 0.0
    while True:
        img  = read_frame(cap, rs_pair)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        disp = img.copy()

        # --- detect tag + pose ---
        c, why = detect_tag_corners(gray, TAG_ID)
        if c is not None:
            try:
                rvec_tag, tvec_tag, T_c_tag = pose_from_square_pnp(c, K, dist, TAG_SIZE_M)

                # camera -> EE
                T_c_e = T_c_tag @ T_tag_to_e

                # draw
                cv2.polylines(disp, [c.astype(int)], True, (0,255,255), 2, cv2.LINE_AA)
                try:
                    cv2.drawFrameAxes(disp, K, dist, rvec_tag, tvec_tag, TAG_SIZE_M*0.5)
                except Exception:
                    pass
                cv2.putText(disp, f"Tag id={TAG_ID} OK", (12,28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2, cv2.LINE_AA)
                cv2.putText(disp, "T_c_e = T_c_tag @ T_tag_to_e", (12,56),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2, cv2.LINE_AA)

                # print once per second
                now = time.time()
                if now - last_print_t >= 1.0:
                    print("\nT_c_tag (camera -> tag):")
                    print(fmt_T(T_c_tag, 5))
                    print("\nT_c_e   (camera -> EE):")
                    print(fmt_T(T_c_e, 5))
                    last_print_t = now

            except Exception as e:
                cv2.putText(disp, f"PnP fail: {e}", (12,28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
        else:
            cv2.putText(disp, f"Tag not found: {why}", (12,28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)

        cv2.imshow("live", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break

    if rs_pair is None:
        cap.release()
    else:
        rs_pair[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
