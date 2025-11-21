import cv2
import numpy as np

# Load your specific image
image_path = 'frame_000073_gs_rgb.png'
img = cv2.imread(image_path)

if img is None:
    print(f"Error: Could not load image from {image_path}")
    exit()

# 1. Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. Threshold to isolate the black dots
# GelSight dots are dark; we invert so they become white blobs for detection
# Adjust threshold (60) if needed based on lighting
_, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)

# 3. Find contours of the dots
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 4. Collect centroids of all valid dots
dot_points = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    # Filter: Ignore tiny noise and huge blobs that aren't dots
    if 10 < area < 500:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            dot_points.append([cx, cy])

if dot_points:
    dot_points = np.array(dot_points)
    
    # 5. Find the center of the dot pattern (Bounding Box Center)
    x_min, y_min = np.min(dot_points, axis=0)
    x_max, y_max = np.max(dot_points, axis=0)
    
    physical_center_x = int((x_min + x_max) / 2)
    physical_center_y = int((y_min + y_max) / 2)
    
    # 6. Compare to Image Geometric Center
    h, w = img.shape[:2]
    geo_center_x = w // 2
    geo_center_y = h // 2
    
    offset_x = physical_center_x - geo_center_x
    offset_y = physical_center_y - geo_center_y

    print("-" * 30)
    print(f"Image Size:           {w} x {h}")
    print(f"Geometric Center:     ({geo_center_x}, {geo_center_y})")
    print(f"True Physical Center: ({physical_center_x}, {physical_center_y})")
    print("-" * 30)
    print(f"CORRECTION NEEDED:")
    print(f"Shift X: {offset_x} pixels")
    print(f"Shift Y: {offset_y} pixels")
    print("-" * 30)

    # Visualization
    # Draw bounding box of dots
    cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    # Draw Centers
    cv2.circle(img, (geo_center_x, geo_center_y), 5, (255, 0, 0), -1)       # BLUE = Image Center
    cv2.circle(img, (physical_center_x, physical_center_y), 5, (0, 0, 255), -1) # RED = Physical Center
    cv2.arrowedLine(img, (geo_center_x, geo_center_y), (physical_center_x, physical_center_y), (0,255,255), 2)
    
    cv2.imshow("Calibration", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No dots detected. Try adjusting the threshold value.")