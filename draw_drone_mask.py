import numpy as np
import cv2

# Load the captured images.
rgb = np.load("comparison_rgb.npy")
depth = np.load("comparison_depth.npy")

rgb_h, rgb_w = rgb.shape[:2]
depth_h, depth_w = depth.shape[:2]

# Display dimensions.
VIEW_W = 960
VIEW_H = 720

# Zoom and pan settings.
zoom = 1.0
center_x = rgb_w / 2
center_y = rgb_h / 2

points = []


def get_view():
    """Create the currently visible, zoomed section of the RGB image."""
    crop_w = rgb_w / zoom
    crop_h = rgb_h / zoom

    x1 = int(center_x - crop_w / 2)
    y1 = int(center_y - crop_h / 2)

    x1 = max(0, min(x1, rgb_w - int(crop_w)))
    y1 = max(0, min(y1, rgb_h - int(crop_h)))

    x2 = min(rgb_w, x1 + int(crop_w))
    y2 = min(rgb_h, y1 + int(crop_h))

    crop = rgb[y1:y2, x1:x2]

    display = cv2.resize(
        crop,
        (VIEW_W, VIEW_H),
        interpolation=cv2.INTER_LINEAR
    )

    return display, x1, y1, x2 - x1, y2 - y1


def redraw():
    display, x1, y1, crop_w, crop_h = get_view()

    for i, point in enumerate(points):
        px = int((point[0] - x1) * VIEW_W / crop_w)
        py = int((point[1] - y1) * VIEW_H / crop_h)

        cv2.circle(display, (px, py), 5, (0, 255, 0), -1)

        if i > 0:
            previous = points[i - 1]

            prev_x = int((previous[0] - x1) * VIEW_W / crop_w)
            prev_y = int((previous[1] - y1) * VIEW_H / crop_h)

            cv2.line(
                display,
                (prev_x, prev_y),
                (px, py),
                (0, 255, 0),
                2
            )

    instructions = (
        f"Zoom: {zoom:.1f}x | "
        "Click: add point | ENTER: finish | "
        "BACKSPACE: undo | +/-: zoom | "
        "Arrows: pan | C: clear | ESC: cancel"
    )

    cv2.putText(
        display,
        instructions,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 255, 255),
        1
    )

    return display


def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        _, x1, y1, crop_w, crop_h = get_view()

        original_x = x1 + x * crop_w / VIEW_W
        original_y = y1 + y * crop_h / VIEW_H

        points.append((
            int(original_x),
            int(original_y)
        ))


cv2.namedWindow("Draw Drone Mask", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Draw Drone Mask", VIEW_W, VIEW_H)
cv2.setMouseCallback("Draw Drone Mask", mouse_callback)

print("Outline the drone structure.")
print("Press ENTER when finished.")
print("Use + and - to zoom; arrow keys to pan.")
print("Press BACKSPACE to undo the last point.")

while True:
    cv2.imshow("Draw Drone Mask", redraw())

    key = cv2.waitKey(30) & 0xFF

    if key in (13, 10) and len(points) >= 3:
        break

    elif key == 27:
        cv2.destroyAllWindows()
        raise SystemExit("Mask cancelled.")

    elif key in (8, 127) and points:
        points.pop()

    elif key == ord("c"):
        points.clear()

    elif key in (ord("+"), ord("=")):
        zoom = min(zoom * 1.25, 4.0)

    elif key in (ord("-"), ord("_")):
        zoom = max(zoom / 1.25, 1.0)

    elif key == 81:  # Left arrow
        center_x -= 40 / zoom

    elif key == 83:  # Right arrow
        center_x += 40 / zoom

    elif key == 82:  # Up arrow
        center_y -= 40 / zoom

    elif key == 84:  # Down arrow
        center_y += 40 / zoom

cv2.destroyAllWindows()

# Convert polygon coordinates from RGB dimensions to depth dimensions.
depth_points = []

for x, y in points:
    depth_x = int(x * depth_w / rgb_w)
    depth_y = int(y * depth_h / rgb_h)

    depth_points.append((depth_x, depth_y))

# Create the depth mask.
mask = np.zeros((depth_h, depth_w), dtype=np.uint8)

polygon = np.array(depth_points, dtype=np.int32)

cv2.fillPoly(mask, [polygon], 1)

# Replace masked pixels with the median unmasked depth.
replacement = np.median(depth[mask == 0])

masked_depth = depth.copy()
masked_depth[mask == 1] = replacement

# Save results.
np.save("comparison_depth_masked.npy", masked_depth)
np.save("drone_mask.npy", mask)

print("\nMask saved.")
print("Replacement depth:", replacement)
print("Original minimum:", np.min(depth))
print("Masked minimum:", np.min(masked_depth))
print("Masked pixels:", np.sum(mask))

# Show the resulting mask over the RGB image.
rgb_preview = cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)

overlay = rgb_preview.copy()

rgb_mask = cv2.resize(
    mask,
    (rgb_w, rgb_h),
    interpolation=cv2.INTER_NEAREST
).astype(bool)

overlay[rgb_mask] = (0, 255, 0)

preview = cv2.addWeighted(
    rgb_preview,
    0.65,
    overlay,
    0.35,
    0
)

cv2.imshow("RGB Mask Preview - Press Any Key", preview)
cv2.waitKey(0)
cv2.destroyAllWindows()