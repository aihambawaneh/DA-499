import cv2
import numpy as np
from PIL import Image

def detect_sign_region(pil_img: Image.Image) -> Image.Image:
    """
    Detect a traffic sign region using blue + red color in HSV.
    If no convincing contour is found → return the original image.
    """

    # Convert PIL image to OpenCV array
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # ---- Blue color mask ----
    lower_blue = np.array([90, 60, 40])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # ---- Red color mask (HSV requires 2 ranges) ----
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)

    # Combine both masks
    mask = cv2.bitwise_or(mask_blue, mask_red)

    # Clean the mask using morphology
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_box = None
    best_area = 0
    h, w = rgb.shape[:2]
    img_area = h * w

    # Loop over contours to find best candidate region
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        aspect_ratio = ww / float(hh + 1e-6)

        # Filter by size
        if area < img_area * 0.003:
            continue
        if area > img_area * 0.4:
            continue

        # Filter by aspect ratio
        if not (0.6 <= aspect_ratio <= 1.8):
            continue

        # Choose the largest valid candidate
        if area > best_area:
            best_area = area
            best_box = (x, y, ww, hh)

    # If a valid bounding box is found → crop and return it
    if best_box is not None:
        x, y, ww, hh = best_box
        print("Detected traffic sign at:", best_box)
        roi = rgb[y:y+hh, x:x+ww]
        return Image.fromarray(roi)

    # Otherwise → return the original image
    print("No convincing traffic sign detected. Returning original image.")
    return pil_img


# ===================== Test the detector =====================
TEST_IMAGE_PATH = r"C:\Users\Asus\Desktop\pro cv1\DA-499\Code\Sign detector\test1.png"

try:
    img = Image.open(TEST_IMAGE_PATH).convert("RGB")
    result = detect_sign_region(img)

    print("Original image size:", img.size)
    print("Returned image size:", result.size)

    # Show result in a window for debug/testing
    result_bgr = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
    cv2.imshow("Detected Region", result_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

except Exception as e:
    print("Error during test:", e)
