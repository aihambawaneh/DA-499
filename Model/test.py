import cv2
import numpy as np
import tensorflow as tf
import tempfile
from gtts import gTTS
import pygame

# ------------ تحميل الموديل ------------
model = tf.keras.models.load_model("traffic.keras")

# ------------ إعداد المعطيات ------------
H, W, C = model.input_shape[1:]
label_cod = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric",
    43: "Walk",
    44: "Don't stop",
    45: "Right or left",
}


# ------------ دوال مساعدة ------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"الصورة غير موجودة: {img_path}")
    img = cv2.resize(img, (W, H))
    if C == 1:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.expand_dims(img, -1)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, 0), img


def speak_tts(text, lang="en", slow=False):
    """ينطق النص باستخدام gTTS + pygame. ينطق اسم الفئة فقط."""
    # gTTS يكتب إلى ملف مؤقت
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        gTTS(text=text, lang=lang, slow=slow).write_to_fp(tmp)
        mp3_path = tmp.name
    # تشغيل بالصوت عبر pygame
    pygame.mixer.init()
    pygame.mixer.music.load(mp3_path)
    pygame.mixer.music.play()
    clock = pygame.time.Clock()
    while pygame.mixer.music.get_busy():
        clock.tick(10)


# ------------ المسار إلى الصورة ------------
image_path = r"C:\Users\Asus\Desktop\computer vision\Final_Dataset\images\test\Ag1118.png"  # غيّرها لمسارك

# ------------ التنبؤ ------------
x, _ = preprocess_image(image_path)
pred = model.predict(x, verbose=0)[0]
class_id = int(np.argmax(pred))
confidence = float(np.max(pred))
label = label_cod.get(class_id, "Unknown")

print(f"النتيجة: {label} (الثقة: {confidence:.2f})")

# ------------ عرض الصورة مع النتيجة ------------
vis = cv2.imread(image_path)
cv2.putText(
    vis,
    f"{label} ({confidence:.2f})",
    (10, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2,
)
cv2.imshow("Result", vis)

# ------------ النطق بالـ TTS ------------
# اللغة الافتراضية إنجليزي لأن التسميات إنجليزية. لو بدك عربي بدّل lang="ar" ووفّر تسميات عربية.
speak_tts(label, lang="en", slow=False)

cv2.waitKey(0)
cv2.destroyAllWindows()
