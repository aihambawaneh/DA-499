# -*- coding: utf-8 -*-
from pathlib import Path
from io import BytesIO
import base64
import hashlib
import uuid  #
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, Model, Input

from gtts import gTTS
import streamlit.components.v1 as components

# ---------------- إعداد الصفحة ----------------
st.set_page_config(page_title="تصنيف إشارات المرور", page_icon="🚦", layout="wide")

# ---------------- مسارات ----------------
APP_DIR = Path(__file__).resolve().parent  # file the code
MODEL_PATH = APP_DIR / "traffic35_1.keras"
INPUT_SIZE = 35

# ====== Labels (EN + AR) ======
LABELS_EN = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 metric tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 metric",
    "Walk",
    "Don't stop",
    "Right or left",
]

LABELS_AR = [
    "السرعة القصوى (20 كم)",
    "السرعة القصوى (30 كم)",
    "السرعة القصوى (50 كم)",
    "السرعة القصوى (60 كم)",
    "السرعة القصوى (70 كم)",
    "السرعة القصوى (80 كم)",
    "نهاية حد السرعة (80 كم)",
    "السرعة القصوى (100 كم)",
    "السرعة القصوى (120 كم)",
    "ممنوع التجاوز",
    "ممنوع التجاوز للمركبات التي تزيد عن 3.5 طن",
    "أولوية المرور عند التقاطع التالي",
    "طريق ذو أولوية",
    "إعطي أولوية",
    "توقف",
    "ممنوع مرور المركبات",
    "ممنوع مرور المركبات التي تزيد عن 3.5 طن",
    "ممنوع الدخول",
    "تحذير عام",
    "منعطف خطر إلى اليسار",
    "منعطف خطر إلى اليمين",
    "منعطفان متتاليان",
    " مطب",
    "طريق زلق",
    "تضيق الطريق من اليمين",
    "أعمال طريق",
    "إشارة ضوئية أمامك",
    "انتبه مشاة",
    "منطقة عبور أطفال",
    "عبور دراجات",
    "احذر الجليد/الثلج",
    "عبور حيوانات برية",
    "نهاية جميع قيود السرعة والتجاوز",
    "انعطف يمينًا ",
    "انعطف يسارًا ",
    "إلى الأمام فقط",
    "سِر مستقيمًا أو يمينًا",
    "سِر مستقيمًا أو يسارًا",
    "اتجه يمينًا",
    "اتجه يسارًا",
    "دوّار إلزامي",
    "نهاية منع التجاوز",
    "نهاية منع التجاوز للمركبات فوق 3.5 طن",
    "انتبه مشاة",
    "ممنوع التوقف",
    "يمين أو يسار",
]


# ---------------- دوال مساعدة ----------------
def build_backbone_35x35x3():  # fun for preprocess the image
    inp = Input(shape=(35, 35, 3))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(512, 3, activation="relu", padding="same")(x)
    x = layers.Flatten()(x)
    return inp, x


@st.cache_resource(show_spinner=False)
def load_full_or_wrap_head(model_path: Path):  # upload in database
    if not model_path.exists():
        raise FileNotFoundError(f"لم يتم العثور على النموذج: {model_path}")
    m = load_model(model_path)
    in_shape = getattr(
        m, "input_shape", None
    )  # read the  model and know the input shape
    if (
        in_shape
        and isinstance(in_shape, tuple)
        and len(in_shape) == 4
        and in_shape[-1] in (1, 3)
    ):  # 4D is TRUE
        return m, INPUT_SIZE
    inp, feat512 = build_backbone_35x35x3()  # becouse convirt the shape if inage to 4D
    out = m(feat512)  # fun model
    return Model(inp, out, name="wrapped_head_30x30x3"), INPUT_SIZE


def load_image_from_bytes(b: bytes) -> Image.Image:
    if not b:
        raise ValueError("الملف فارغ.")
    return Image.open(BytesIO(b)).convert("RGB")


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    im = img.resize((size, size))
    x = np.asarray(im, dtype=np.float32) / 255.0
    return x[None, ...]


def is_binary_output(pred: np.ndarray) -> bool:
    return (pred.ndim == 2 and pred.shape[1] == 1) or (pred.ndim == 1)


def tts_bytes(text: str, lang: str = "en", slow: bool = False) -> bytes:
    buf = BytesIO()
    gTTS(text=text, lang=lang, slow=slow).write_to_fp(buf)
    buf.seek(0)  # back to index 0
    return buf.read()


def play_autoplay(mp3_bytes: bytes, token: str):
    """تشغيل تلقائي مع JS ومحاولات متعددة + حدث تفاعل احتياطي."""
    b64 = base64.b64encode(mp3_bytes).decode()
    html = f"""
    <audio id="tts-{token}" autoplay playsinline>
      <source src="data:audio/mpeg;base64,{b64}#t={token}" type="audio/mpeg">
    </audio>
    <script>
      (function(){{
        const a = document.getElementById("tts-{token}");
        if (!a) return;
        const tryPlay = () => a.play().catch(() => {{}});
        tryPlay();
        setTimeout(tryPlay, 150);
        document.addEventListener("click", tryPlay, {{ once: true }});
        document.addEventListener("keydown", tryPlay, {{ once: true }});
      }})();
    </script>
    """
    components.html(html, height=0)  # عشان ما يبين ال html


# ---------------- الشريط الجانبي ----------------
st.sidebar.header("الإعدادات")
threshold = st.sidebar.slider("عتبة التصنيف الثنائي", 0.0, 1.0, 0.5, 0.01)
tts_lang = st.sidebar.selectbox("لغة النطق", ["ar", "en"], index=0)  # النطق فقط
tts_slow = st.sidebar.toggle("سرعة بطيئة", value=False)
auto_speak = st.sidebar.checkbox("النطق تلقائي عند رفع صورة", value=True)

# تحميل النموذج
try:
    model, size = load_full_or_wrap_head(MODEL_PATH)
    st.sidebar.success("تم تحميل النموذج.")
except Exception as e:
    st.sidebar.error(f"فشل تحميل النموذج: {e}")
    st.stop()

# ---------------- الواجهة ----------------
st.title("🚦 تصنيف إشارات المرور")
left, right = st.columns([3, 3], gap="large")

with left:
    st.subheader("الصورة")
    file = st.file_uploader(
        "اختر صورة (PNG/JPG/WEBP/HEIC...)",
        key="uploader",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff", "heic", "heif"],
    )

    file_bytes = None
    file_hash = None
    if file is not None:
        file_bytes = file.getvalue()  # image as a bytes
        file_hash = hashlib.md5(file_bytes).hexdigest()
        try:
            st.image(load_image_from_bytes(file_bytes), use_container_width=True)
            st.caption(f"{file.name} | {len(file_bytes)} bytes | RGB")
        except Exception as e:
            st.error(f"تعذّر قراءة الصورة: {e}")

with right:
    st.subheader("النتيجة")

    if not file_bytes:
        st.info("حمّل صورة لعرض التنبؤ.")
        st.stop()

    # تتبع تغيّر الملف عبر بصمته
    changed = (
        st.session_state.get("last_file_hash") != file_hash
    )  # if the image is change
    if changed:
        st.session_state["last_file_hash"] = file_hash

    try:
        image = load_image_from_bytes(file_bytes)
        x = preprocess(image, size)
        with st.spinner("جاري التنبؤ..."):
            preds = model.predict(x, verbose=0)

        # تحديد الفهرس
        if is_binary_output(preds):
            p = float(np.ravel(preds)[0])
            idx = 1 if p >= threshold else 0
        else:
            probs = np.squeeze(preds, axis=0)
            idx = int(np.argmax(probs))

        # عرض النتيجة باللغتين دائمًا
        class_en = LABELS_EN[idx] if idx < len(LABELS_EN) else f"class_{idx}"
        class_ar = LABELS_AR[idx] if idx < len(LABELS_AR) else f"فئة_{idx}"
        shown_label = f"{class_ar} | {class_en}"  # show the class in two text
        st.success(f"🚦 التصنيف: **{shown_label}**")

        # النطق: اسم الفئة فقط بلغتك المختارة
        speak_text = class_ar if tts_lang == "ar" else class_en

        if auto_speak and changed:
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(
                    mp3, token=str(uuid.uuid4())
                )  # uuid for dont save the freq the audio in chrome and it unique
            except Exception as e:
                st.warning(f"تعذر توليد الصوت: {e}")

        if st.button("🔊 نطق"):
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(mp3, token=str(uuid.uuid4()))
            except Exception as e:
                st.warning(f"تعذر توليد الصوت: {e}")

    except UnidentifiedImageError:
        st.error("الملف ليس صورة مدعومة.")
    except Exception as e:
        st.error(f"حدث خطأ أثناء التنبؤ: {e}")
