#!/usr/bin/env python3
# measure_two_distances.py
# Click 4 points: (p1, p2) and (p3, p4)
# Computes distances between p1–p2 and p3–p4 (in pixels) and their ratio.

import cv2
import numpy as np

# ---- Load image ----
img_path = "Gelsight.png"   # <-- change to your image path
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Could not open {img_path}")

points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(img, f"{len(points)}", (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Image", img)

cv2.imshow("Image", img)
cv2.setMouseCallback("Image", click_event)

print("Click 4 points: (1-2) first distance, (3-4) second distance. Press any key when done.")
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(points) != 4:
    raise ValueError(f"Expected 4 points, got {len(points)}")

# ---- Compute distances ----
def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

d1 = dist(points[0], points[1])
d2 = dist(points[2], points[3])
ratio = d1 / d2 if d2 != 0 else np.nan

print(f"Points: {points}")
print(f"Distance 1 (p1–p2): {d1:.2f} pixels")
print(f"Distance 2 (p3–p4): {d2:.2f} pixels")
print(f"Ratio (d1/d2): {ratio:.4f}")
