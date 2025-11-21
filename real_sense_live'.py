#!/usr/bin/env python3
# Simple RealSense color viewer with robust startup/restarts
import sys, time
import numpy as np
import cv2

try:
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 not found. Install it first: pip install pyrealsense2")

# ==== Settings (adjust if needed) ====
WIDTH, HEIGHT, FPS = 640, 480, 15
RS_SERIAL = None  # e.g. "f1234567" to bind to a specific camera, else None

def list_devices():
    ctx = rs.context()
    devs = []
    for d in ctx.query_devices():
        info = {
            "name": d.get_info(rs.camera_info.name) if d.supports(rs.camera_info.name) else "Unknown",
            "serial": d.get_info(rs.camera_info.serial_number) if d.supports(rs.camera_info.serial_number) else "Unknown",
            "product_line": d.get_info(rs.camera_info.product_line) if d.supports(rs.camera_info.product_line) else "Unknown",
            "usb_type": d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else "Unknown",
        }
        devs.append(info)
    return devs

def start_pipeline(width=WIDTH, height=HEIGHT, fps=FPS, serial=RS_SERIAL, retries=3):
    devs = list_devices()
    if not devs:
        print("[ERROR] No RealSense devices detected. Check USB3 cable/port/power.", file=sys.stderr)
    else:
        print("[INFO] Found RealSense devices:")
        for d in devs:
            print(f"  - {d['name']} | serial={d['serial']} | line={d['product_line']} | usb={d['usb_type']}")

    cfg = rs.config()
    if serial:
        cfg.enable_device(serial)
        print(f"[INFO] Binding to serial: {serial}")
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    last_err = None
    for i in range(1, retries+1):
        try:
            pipe = rs.pipeline()
            pipe.start(cfg)
            print(f"[INFO] Pipeline started (attempt {i}/{retries}).")
            return pipe, cfg
        except Exception as e:
            last_err = e
            print(f"[WARN] start failed (attempt {i}/{retries}): {e}")
            time.sleep(0.5)
    raise RuntimeError(f"Failed to start pipeline after {retries} attempts: {last_err}")

def wait_color(pipe, cfg, timeout_ms=2000, max_restarts=2):
    restarts = 0
    while True:
        try:
            frames = pipe.wait_for_frames(timeout_ms)
            color = frames.get_color_frame()
            if color and color.get_data():
                return color
            raise RuntimeError("Color frame missing in frameset")
        except Exception as e:
            print(f"[WARN] {e}; restarting pipeline ({restarts+1}/{max_restarts})")
            try:
                pipe.stop()
            except Exception:
                pass
            time.sleep(0.2)
            try:
                pipe.start(cfg)
            except Exception as e2:
                print(f"[WARN] Restart failed: {e2}")
            restarts += 1
            if restarts > max_restarts:
                raise RuntimeError("Repeated timeouts; giving up.") from e

def main():
    pipe, cfg = start_pipeline()
    # settle AE a bit
    for _ in range(10):
        try:
            wait_color(pipe, cfg, 2000)
        except Exception as e:
            print(f"[WARN] settle: {e}")

    fps_t0, fps_n = time.time(), 0
    fps_val = 0.0
    font = cv2.FONT_HERSHEY_SIMPLEX

    print("[INFO] Showing color stream. Press q to quit.")
    while True:
        try:
            color = wait_color(pipe, cfg, 2000)
        except Exception as e:
            print(f"[ERROR] {e}")
            break

        frame = np.asanyarray(color.get_data())

        # FPS overlay
        fps_n += 1
        t1 = time.time()
        if t1 - fps_t0 >= 0.5:
            fps_val = fps_n / (t1 - fps_t0)
            fps_t0, fps_n = t1, 0
        cv2.putText(frame, f"{fps_val:4.1f} FPS", (10, 30), font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("RealSense Color", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    try:
        pipe.stop()
    except Exception:
        pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
