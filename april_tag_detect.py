#!/usr/bin/env python3
# detect_apriltag36h11_rs.py
# Minimal viewer to detect AprilTag 36h11 id=2 and estimate pose.
# Uses OpenCV's aruco APRILTAG_36h11 if available; otherwise falls back to 'apriltag' package.

import sys, time, numpy as np, cv2

# ==== CAMERA INTRINSICS (edit) ====
K = np.array([[610.0, 0.0, 320.0],
              [0.0, 610.0, 240.0],
              [0.0,   0.0,   1.0]], dtype=np.float64)
dist = np.zeros(5, dtype=np.float64)  # put your distortion here

TAG_ID      = 2
TAG_SIZE_M  = 0.020  # 20 mm
USE_RS      = True   # RealSense color stream

# ==== helpers ====
def rodrigues_to_T(rvec, tvec):
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = tvec.reshape(3)
    return T

def fmt_T(T, n=5):
    return "\n".join("[" + ", ".join(f"{T[i,j]:.{n}f}" for j in range(4)) + "]" for i in range(4))

def try_opencv_apriltag(gray, K, dist):
    """Return (ok, corners(4,2), rvec(3,1), tvec(3,1), why) using OpenCV APRILTAG_36h11 if present."""
    why = ""
    if not hasattr(cv2.aruco, "getPredefinedDictionary"):
        return False, None, None, None, "cv2.aruco missing getPredefinedDictionary (no contrib build?)"
    if not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        return False, None, None, None, "OpenCV build lacks DICT_APRILTAG_36h11"

    dict36 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    # make detection a bit more permissive for small/blurred tags
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    detector = cv2.aruco.ArucoDetector(dict36, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return False, None, None, None, "No tags detected"
    ids = ids.flatten()
    if TAG_ID not in ids:
        return False, None, None, None, f"Tags seen {ids.tolist()} but not id={TAG_ID}"
    idx = int(np.where(ids == TAG_ID)[0][0])
    c = corners[idx].reshape(4,2)

    if not hasattr(cv2.aruco, "estimatePoseSingleMarkers"):
        return False, None, None, None, "estimatePoseSingleMarkers missing (OpenCV built without pose for aruco)"
    rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers([c], TAG_SIZE_M, K, dist)
    rvec = rvec[0,0,:].reshape(3,1)
    tvec = tvec[0,0,:].reshape(3,1)
    return True, c, rvec, tvec, "OK"

def try_fallback_apriltag(gray, K, dist):
    """Fallback via 'apriltag' Python package (pip install apriltag)."""
    try:
        import apriltag
    except Exception as e:
        return False, None, None, None, f"Fallback needs 'apriltag' pip pkg: {e}"

    detector = apriltag.Detector(apriltag.DetectorOptions(families="tag36h11"))
    dets = detector.detect(gray)
    if not dets:
        return False, None, None, None, "No tags detected (fallback)"
    det = None
    for d in dets:
        if d.tag_id == TAG_ID:
            det = d; break
    if det is None:
        return False, None, None, None, f"Tags seen {[d.tag_id for d in dets]} but not id={TAG_ID}"

    # Pose w.r.t. camera
    # NOTE: apriltag uses fx, fy, cx, cy directly
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    try:
        pose, e0, e1 = detector.detection_pose(det, (fx, fy, cx, cy), TAG_SIZE_M)
    except TypeError:
        # older API
        pose, e0, e1 = detector.detection_pose(det, (fx, fy, cx, cy), TAG_SIZE_M, z_sign=1)

    T = np.eye(4)
    T[:3, :3] = pose[0]
    T[:3,  3] = pose[1].reshape(3)
    # convert to rvec/tvec for drawing axes
    rvec, _ = cv2.Rodrigues(T[:3,:3])
    tvec = T[:3,3].reshape(3,1)
    return True, det.corners.astype(np.float32), rvec, tvec, "OK (fallback)"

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
        cfg = rs.config()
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
    cap, rs_pair = init_capture()
    cv2.namedWindow("tag", cv2.WINDOW_NORMAL)
    last_why = ""
    while True:
        img = read_frame(cap, rs_pair)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ok, corners, rvec, tvec, why = try_opencv_apriltag(gray, K, dist)
        if not ok:
            # fallback
            ok, corners, rvec, tvec, why = try_fallback_apriltag(gray, K, dist)

        disp = img.copy()
        if ok:
            cv2.polylines(disp, [corners.astype(int)], True, (0,255,255), 2, cv2.LINE_AA)
            try:
                cv2.drawFrameAxes(disp, K, dist, rvec, tvec, TAG_SIZE_M*0.5)
            except Exception:
                pass
            T = rodrigues_to_T(rvec, tvec)
            cv2.putText(disp, f"Tag {TAG_ID} OK", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            # print once per sec
            now = time.time()
            if int(now) % 1 == 0 and last_why != "PRINTED":
                print("\nT_c_tag (camera->tag):")
                print(fmt_T(T))
                last_why = "PRINTED"
        else:
            cv2.putText(disp, f"NO TAG ({why})", (12,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            last_why = why

        cv2.imshow("tag", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27): break

    if rs_pair is None:
        cap.release()
    else:
        rs_pair[1].stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
