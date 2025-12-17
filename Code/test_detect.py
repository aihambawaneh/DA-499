import cv2
import numpy as np
from PIL import Image


def detect_sign_region(pil_img: Image.Image) -> Image.Image:
    """
    Detect a traffic sign region using blue + red + yellow color in HSV.
    If no convincing contour is found → return the original image.
    """

    # Convert PIL → OpenCV
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # ---- Blue mask ----
    lower_blue = np.array([90, 60, 40])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # ---- Red mask (two ranges) ----
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # ---- Yellow mask ----
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Combine 3 colors
    mask = cv2.bitwise_or(mask_blue, mask_red)
    mask = cv2.bitwise_or(mask, mask_yellow)

    # Morphology cleaning
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_area = 0
    h, w = rgb.shape[:2]
    img_area = h * w

    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        aspect_ratio = ww / float(hh + 1e-6)

        # size filters
        if area < img_area * 0.003:
            continue
        if area > img_area * 0.4:
            continue

        # shape filter
        if not (0.6 <= aspect_ratio <= 1.8):
            continue

        if area > best_area:
            best_area = area
            best_box = (x, y, ww, hh)

    if best_box is not None:
        x, y, ww, hh = best_box
        roi = rgb[y : y + hh, x : x + ww]
        return Image.fromarray(roi)

    return pil_img
