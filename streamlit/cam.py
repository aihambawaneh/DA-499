import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import hashlib
import uuid

# ================== Load Model ==================
MODEL_PATH = "traffic35_1.keras"  # Update if your path is different
model = load_model(MODEL_PATH)

# ================== Labels ==================
labels = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 tons prohibited", "No entry",
    "General caution", "Dangerous curve left", "Dangerous curve right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing for vehicles over 3.5 tons", "Walk", "Don't stop",
    "Right or left",
]

INPUT_SIZE = 35

# ================== Preprocess Frame ==================
def preprocess_frame(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    img = img.resize((INPUT_SIZE, INPUT_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr[None, ...]

# ================== Camera Loop ==================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible.")
    exit()

file_hash = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Make it behave like a mirror (horizontal flip)
    frame = cv2.flip(frame, 1)

    # Hash to detect changes if needed
    new_hash = hashlib.md5(frame).hexdigest()
    if file_hash != new_hash:
        file_hash = new_hash

    x = preprocess_frame(frame)
    prediction = model.predict(x, verbose=0)
    idx = int(np.argmax(prediction, axis=1)[0])

    predicted_class_name = labels[idx] if idx < len(labels) else f"class_{idx}"

    cv2.putText(
        frame,
        f"Prediction: {predicted_class_name}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("Traffic Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
