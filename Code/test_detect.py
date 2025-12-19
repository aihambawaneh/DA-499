import cv2
import numpy as np
from PIL import Image


def detect_sign_region(img: Image.Image) -> Image.Image:
    """
    Detect a traffic sign region in the image using HSV color masks and basic shape filtering.
    If no strong candidate is found, return the original image.
    """
    rgb = np.array(img)
    h, w = rgb.shape[:2]
    img_area = h * w

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Blue mask
    lower_blue = np.array([90, 60, 70])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # Red mask
    lower_red1 = np.array([0, 100, 80])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 80])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # Combine masks
    mask = cv2.bitwise_or(mask_blue, mask_red)

    # Morphology
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_score = 0.0

    for c in contours:
        area = cv2.contourArea(c)
        if area <= 0:
            continue

        area_ratio = area / float(img_area)
        if area_ratio < 0.001 or area_ratio > 0.15:
            continue

        x, y, ww, hh = cv2.boundingRect(c)
        aspect = ww / float(hh + 1e-6)
        if not (0.7 <= aspect <= 1.4):
            continue

        peri = cv2.arcLength(c, True)
        circularity = 4.0 * np.pi * area / (peri * peri + 1e-6)
        if circularity < 0.45:
            continue

        score = circularity * area_ratio

        if score > best_score:
            best_score = score
            best_box = (x, y, ww, hh)

    SCORE_THRESHOLD = 0.003

    if best_box is not None and best_score >= SCORE_THRESHOLD:
        x, y, ww, hh = best_box
        roi = rgb[y : y + hh, x : x + ww]
        return Image.fromarray(roi)

    return img

if __name__ == "__main__":
    input_image_path = r"C:\Users\Asus\Desktop\computer vision\Final_Dataset\images\test\Ag43.png"
    output_image_path = "output.jpg"    

    img = Image.open(input_image_path).convert("RGB")

    result = detect_sign_region(img)

    result.save(output_image_path)

    result.show()

    print("Done! Output saved as:", output_image_path)
