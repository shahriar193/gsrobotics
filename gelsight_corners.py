import cv2
import numpy as np

# CONSTANTS FOR GELSIGHT MINI
DOT_PITCH_MM = 1.17  # Standard spacing between dots

def get_physical_coordinates(image_path, physical_center_x, physical_center_y):
    img = cv2.imread(image_path)
    if img is None: return

    # 1. DETECT DOTS TO CALCULATE SCALE
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    dot_centers = []
    for cnt in contours:
        if 10 < cv2.contourArea(cnt) < 500:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                dot_centers.append([int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])])
    
    dot_centers = np.array(dot_centers)
    
    # 2. CALCULATE SCALE (MM PER PIXEL)
    # We find the average distance between adjacent dots
    # A simple robust way is to take the range of X and divide by estimated columns
    x_min, y_min = np.min(dot_centers, axis=0)
    x_max, y_max = np.max(dot_centers, axis=0)
    
    # Estimate number of gaps between dots (rough count based on typical density)
    # GelSight mini usually has about 13-14 dots across the whole sensor width
    # But let's calculate nearest neighbors for precision
    distances = []
    for p1 in dot_centers:
        dists = np.sqrt(np.sum((dot_centers - p1)**2, axis=1))
        dists = dists[dists > 0] # remove self
        if len(dists) > 0:
            distances.append(np.min(dists)) # distance to closest neighbor
            
    avg_px_dist = np.median(distances)
    mm_per_pixel = DOT_PITCH_MM / avg_px_dist
    
    print(f"Calculated Scale: {mm_per_pixel:.5f} mm/pixel")

    # 3. CALCULATE RAW IMAGE CORNERS IN MM
    # Image dimensions
    h, w = img.shape[:2] # 240, 320
    
    # Corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    corners_px = [(0, 0), (w, 0), (w, h), (0, h)]
    corner_names = ["Top-Left (0,0)", "Top-Right (320,0)", "Bottom-Right (320,240)", "Bottom-Left (0,240)"]

    print(f"\n--- Physical Coordinates relative to Center Dot ({physical_center_x}, {physical_center_y}) ---")
    print(f"Convention: +X is Right, +Y is Up (Physical Frame)")
    
    for i, (px, py) in enumerate(corners_px):
        # Transform logic
        phys_x = (px - physical_center_x) * mm_per_pixel
        phys_y = (physical_center_y - py) * mm_per_pixel # Invert Y for physical up
        
        print(f"{corner_names[i]:<25} : X= {phys_x:.3f} mm,  Y= {phys_y:.3f} mm")

# RUN THE FUNCTION
# Use the center you found earlier: (146, 126)
get_physical_coordinates('frame_000073_gs_rgb.png', 146, 126)