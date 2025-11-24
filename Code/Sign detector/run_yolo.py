from ultralytics import YOLO
import cv2
import os

# Loading the YOLO model:
model = YOLO("/home/abood_nawasreh/Documents/DA-499/Code/Sgin detector/runs/detect/train5/weights/best.pt")

# Load a test image:
image_path = f"{os.path.dirname(os.path.abspath(__file__))}/test5.webp"
image = cv2.imread(image_path)

# Run detection:
results = model(image)[0]

# Iterate over detected boxes
for box in results.boxes:
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
    confidence = float(box.conf[0])
    print(f"Box: {int(x1), int(y1), int(x2), int(y2)}, Confidence: {confidence}")

    # Optional: draw boxes on the image
    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

cv2.imshow("Detections", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
