# -*- coding: utf-8 -*-
from pathlib import Path
from io import BytesIO
import base64
import hashlib
import uuid
from datetime import datetime

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
from streamlit_cookies_manager import EncryptedCookieManager
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, Model, Input
from gtts import gTTS
import streamlit.components.v1 as components
import pandas as pd
import mysql.connector
import cv2  # traffic sign detection


# ======================= PAGE CONFIG =======================
st.set_page_config(page_title="Vision Maroor", page_icon="🚦", layout="wide")

# ======================= COOKIES =======================
cookies = EncryptedCookieManager(
    prefix="vision_maroor",
    password="CHANGE_ME_TO_LONG_SECRET",
)
if not cookies.ready():
    st.stop()

# ======================= MySQL CONFIG =======================
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",  # change according to your MySQL setup
    "database": "vision_maroor",
}


def get_db_connection():
    # fresh connection each time
    return mysql.connector.connect(**DB_CONFIG)


# ---------------- App background style ----------------

st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1f2b5f 0%, #0f172a 45%, #0d1424 100%) !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #3a3f47 0%, #1d242b 40%, #2c2f38 100%);
}
.round-loader {
    font-size: 32px;
    margin-bottom: 6px;
    display: inline-block;
    animation: spin-loader 1s linear infinite;
}
@keyframes spin-loader {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
[data-testid="stHeader"] {
    background: transparent !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ======================= SESSION KEYS =======================
if "logged_in" not in st.session_state:
    if cookies.get("logged_in") == "1":
        st.session_state["logged_in"] = True
        try:
            st.session_state["user_id"] = int(cookies.get("user_id") or 0) or None
        except ValueError:
            st.session_state["user_id"] = None
        st.session_state["email"] = cookies.get("email")
        st.session_state["position"] = cookies.get("position")
        st.session_state["name"] = cookies.get("name")
    else:
        st.session_state["logged_in"] = False

if "register_mode" not in st.session_state:
    st.session_state["register_mode"] = False

for key in ["user_id", "email", "position", "name"]:
    st.session_state.setdefault(key, None)


# ======================= DB HELPERS =======================
def get_user_by_email(email: str):
    conn = get_db_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT user_id, `Name` AS name, email, password, position, created_at "
            "FROM users WHERE email = %s",
            (email,),
        )
        row = cur.fetchone()
        cur.close()
        return row
    finally:
        conn.close()


def create_user(name: str, email: str, password: str, position: str = "User"):
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO users (`Name`, password, email, position, created_at)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (name, password, email, position, datetime.utcnow().isoformat()),
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def insert_login(user_id: int, email: str):
    """
    login table is assumed to contain:
      login_id (PK), user_id (FK), login_time (TIMESTAMP DEFAULT CURRENT_TIMESTAMP)
    We only insert user_id and leave login_time to DEFAULT.
    """
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO login (user_id)
            VALUES (%s)
            """,
            (user_id,),
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def save_prediction_to_db(file_name: str, class_en: str):
    user_id = st.session_state.get("user_id")
    email = st.session_state.get("email")
    if not user_id or not email:
        return

    conn = get_db_connection()
    try:
        cur = conn.cursor()

        cur.execute(
            """
            INSERT INTO image_path (image_path, timestamp, user_id)
            VALUES (%s, %s, %s)
            """,
            (file_name, datetime.utcnow().isoformat(), user_id),
        )
        image_id = cur.lastrowid

        cur.execute(
            "SELECT total_images FROM image_class WHERE class_name = %s",
            (class_en,),
        )
        row = cur.fetchone()

        if row:
            cur.execute(
                """
                UPDATE image_class
                SET total_images = total_images + 1,
                    image_id = %s,
                    image_path = %s
                WHERE class_name = %s
                """,
                (image_id, file_name, class_en),
            )
        else:
            cur.execute(
                """
                INSERT INTO image_class (class_name, total_images, image_id, image_path)
                VALUES (%s, 1, %s, %s)
                """,
                (class_en, image_id, file_name),
            )

        conn.commit()
        cur.close()
    finally:
        conn.close()


@st.cache_data(ttl=10)
def fetch_users_from_db():
    conn = get_db_connection()
    try:
        df = pd.read_sql(
            "SELECT user_id, `Name` AS name, email, position, created_at FROM users",
            conn,
        )
        return df
    finally:
        conn.close()


@st.cache_data(ttl=10)
def fetch_logins_from_db():
    """
    Read login records with email using a JOIN with users
    """
    conn = get_db_connection()
    try:
        df = pd.read_sql(
            """
            SELECT
                l.login_id,
                u.email,
                l.login_time,
                l.user_id
            FROM login AS l
            LEFT JOIN users AS u
                ON u.user_id = l.user_id
            ORDER BY l.login_time DESC
            LIMIT 50
            """,
            conn,
        )
        return df
    finally:
        conn.close()


# ======================= LOGIN PAGE =======================
def login_page():
    st.markdown("<br><br><br>", unsafe_allow_html=True)

    st.markdown(
        "<h2 style='text-align:center; color:#ffffff;'>Vision Maroor Login 🚦</h2>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        box = st.container(border=True)
        with box:
            st.markdown(
                """
                <div style="text-align:center; margin-bottom: 12px;">
                    <div style="font-size:38px; margin-bottom:6px;">🚦</div>
                    <div style="font-size:20px; font-weight:700; color:#ffd60a;">
                        Vision Maroor Classifier
                    </div>
                    <div style="font-size:13px; color:#dddddd; margin-top:4px;">
                        Log in using your Email
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            email_input = st.text_input("Email")
            password = st.text_input("Password", type="password")

            col_l, col_r = st.columns(2)
            with col_l:
                login_btn = st.button("Log in", use_container_width=True)
            with col_r:
                register_btn = st.button("Register", use_container_width=True)

            if login_btn:
                user = get_user_by_email(email_input)
                if user and user["password"] == password:
                    st.session_state["logged_in"] = True
                    st.session_state["user_id"] = user["user_id"]
                    st.session_state["email"] = user["email"]
                    st.session_state["position"] = user["position"]
                    st.session_state["name"] = user["name"]
                    st.session_state["register_mode"] = False

                    cookies["logged_in"] = "1"
                    cookies["user_id"] = str(user["user_id"])
                    cookies["email"] = user["email"]
                    cookies["position"] = user["position"]
                    cookies["name"] = user["name"]
                    cookies.save()

                    try:
                        insert_login(user["user_id"], user["email"])
                    except Exception as e:
                        st.warning(f"Login record was not saved: {e}")

                    st.rerun()
                else:
                    st.error("Invalid email or password")

            if register_btn:
                st.session_state["register_mode"] = True
                st.rerun()


# ======================= REGISTER PAGE =======================
def register_page():
    st.markdown("<br><br><br>", unsafe_allow_html=True)

    st.markdown(
        "<h2 style='text-align:center; color:#ffffff;'>Create Account 🚦</h2>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        box = st.container(border=True)
        with box:
            st.markdown(
                """
                <div style="text-align:center; margin-bottom: 12px;">
                    <div class="round-loader">⟳</div>
                    <div style="font-size:18px; font-weight:600; color:#ffd60a;">
                        Register New User
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            new_name = st.text_input("Name")
            new_email = st.text_input("Email")
            new_pass = st.text_input("Password", type="password")
            confirm_pass = st.text_input("Confirm Password", type="password")

            col_l, col_r = st.columns(2)
            with col_l:
                create_btn = st.button("Create Account", use_container_width=True)
            with col_r:
                back_btn = st.button("Back to Login", use_container_width=True)

            if create_btn:
                if not new_name or not new_email or not new_pass or not confirm_pass:
                    st.error("All fields are required.")
                elif "@" not in new_email or "." not in new_email:
                    st.error("Enter a valid email address.")
                elif len(new_pass) < 8:
                    st.error("Password must be at least 8 characters.")
                elif not any(c.isalpha() for c in new_pass):
                    st.error("Password must contain at least one letter.")
                elif new_pass != confirm_pass:
                    st.error("Passwords do not match.")
                else:
                    if get_user_by_email(new_email):
                        st.error("Email is already registered.")
                    else:
                        try:
                            create_user(new_name, new_email, new_pass, position="User")
                            st.success("Account created successfully. Please log in.")
                            st.session_state["register_mode"] = False
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error creating user in DB: {e}")

            if back_btn:
                st.session_state["register_mode"] = False
                st.rerun()


# ======================= ADMIN PAGE =======================
def admin_page():
    admin_tab = st.sidebar.radio(
        "Admin section",
        ["Users", "Login events"],
        index=0,
        key="admin_tab_radio",
    )

    st.markdown(
        """
        <div style='text-align: center;'>
            <h1>Admin page</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if admin_tab == "Users":
        st.subheader("Users & Positions")

        try:
            users_df = fetch_users_from_db()
            if not users_df.empty:
                edited_df = st.data_editor(
                    users_df,
                    num_rows="dynamic",
                    disabled=["user_id", "email", "created_at"],
                    key="users_editor",
                )

                if st.button("💾 Save changes"):
                    conn = get_db_connection()
                    cur = conn.cursor()
                    try:
                        for _, row in edited_df.iterrows():
                            user_id = int(row["user_id"])
                            position = str(row.get("position", "") or "")
                            name = str(row.get("name", "") or "")
                            cur.execute(
                                "UPDATE users SET position = %s, `Name` = %s WHERE user_id = %s",
                                (position, name, user_id),
                            )
                        conn.commit()
                        fetch_users_from_db.clear()
                        st.success("Users updated.")
                    except Exception as e:
                        conn.rollback()
                        st.error(f"Error updating users: {e}")
                    finally:
                        cur.close()
                        conn.close()
            else:
                st.info("No users found in DB.")
        except Exception as e:
            st.error(f"Error reading users: {e}")

        st.markdown("---")
        st.subheader("Add new user")

        with st.form("admin_add_user_form"):
            new_name = st.text_input("Name", key="admin_new_name")
            new_email = st.text_input("Email", key="admin_new_email")
            new_pass = st.text_input("Password", type="password", key="admin_new_pass")
            new_position = st.radio(
                "Position",
                ["Admin", "User"],
                index=1,
                key="admin_new_position",
            )
            submit_new_user = st.form_submit_button("➕ Create user")

        if submit_new_user:
            if not new_name or not new_email or not new_pass:
                st.error("Name, Email and Password are required.")
            elif "@" not in new_email or "." not in new_email:
                st.error("Enter a valid email address.")
            elif len(new_pass) < 8:
                st.error("Password must be at least 8 characters.")
            else:
                if get_user_by_email(new_email):
                    st.error("This email is already registered.")
                else:
                    try:
                        create_user(new_name, new_email, new_pass, new_position)
                        fetch_users_from_db.clear()
                        st.success(f"User {new_email} created successfully.")
                    except Exception as e:
                        st.error(f"Error creating user in DB: {e}")

    else:
        st.subheader("Login events")

        try:
            login_df = fetch_logins_from_db()
            if not login_df.empty:
                st.table(login_df)
                st.caption("Only the most recent 50 logins are displayed.")
            else:
                st.info("No login records yet.")
        except Exception as e:
            st.error(f"Error reading login records: {e}")


# ======================= MODEL & LABELS =======================
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "traffic35_1.keras"
INPUT_SIZE = 35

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
    "أعطِ أولوية",
    "توقف",
    "ممنوع مرور المركبات",
    "ممنوع مرور المركبات التي تزيد عن 3.5 طن",
    "ممنوع الدخول",
    "تحذير عام",
    "منعطف خطر إلى اليسار",
    "منعطف خطر إلى اليمين",
    "منعطفان متتاليان",
    "مطب",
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
    "انعطف يمينًا",
    "انعطف يسارًا",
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


# ====== Traffic sign detection (blue + red) ======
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


def build_backbone_35x35x3():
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
def load_full_or_wrap_head(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"The model not found {model_path}")
    m = load_model(model_path)
    in_shape = getattr(m, "input_shape", None)
    if (
        in_shape
        and isinstance(in_shape, tuple)
        and len(in_shape) == 4
        and in_shape[-1] in (1, 3)
    ):
        return m, INPUT_SIZE
    inp, feat512 = build_backbone_35x35x3()
    out = m(feat512)
    return Model(inp, out, name="wrapped_head_35x35x3"), INPUT_SIZE


def load_image_from_bytes(b: bytes) -> Image.Image:
    if not b:
        raise ValueError("The file is not a valid image")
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
    buf.seek(0)
    return buf.read()


def play_autoplay(mp3_bytes: bytes, token: str):
    b64 = base64.b64encode(mp3_bytes).decode()
    html = f"""
    <audio id="tts-{token}" autoplay playsinline>
      <source src="data:audio/mpeg;base64,{b64}#t={token}" type="audio/mpeg">
    </audio>
    <script>
      (function(){{
        const a = document.getElementById("tts-{token}");
        if (!a) return;
        const tryPlay = () => a.play().catch(() => {{ }});
        tryPlay();
        setTimeout(tryPlay, 150);
        document.addEventListener("click", tryPlay, {{ once: true }});
        document.addEventListener("keydown", tryPlay, {{ once: true }});
      }})();
    </script>
    """
    components.html(html, height=0)


# ======================= ROUTING (LOGIN / REGISTER / MAIN) =======================
if st.session_state["register_mode"] and not st.session_state["logged_in"]:
    register_page()
    st.stop()

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

current_name = st.session_state.get("name") or "Unknown"
current_position = st.session_state.get("position") or ""
is_admin = str(current_position).lower() == "admin"

# ===== شعار اليرموك فوق Welcome بدون حذف أي كود =====
try:
    logo_path = Path(__file__).resolve().parent / "yarmouk_logo.png"  # اسم ملف الشعار
    st.sidebar.image(str(logo_path), width=70, output_format="PNG")

except Exception:
    pass
# ===== نهاية إضافة الشعار =====

st.sidebar.write(f"Welcome {current_name} !")

if is_admin:
    page = st.sidebar.radio("Page", ["Classifying", "Admin page"], index=0)
else:
    page = "Classifying"

if page == "Admin page" and is_admin:
    admin_page()
    st.stop()

# ---------------- Sidebar (Settings + input source + logout) ----------------
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.01)
tts_lang = st.sidebar.selectbox("Spoken language", ["ar", "en"], index=0)
tts_slow = st.sidebar.toggle("TTS slow speed", value=False)
auto_speak = st.sidebar.checkbox("Auto speech", value=True)


st.sidebar.markdown("---")
input_mode = st.sidebar.radio(
    "Input source",
    ["Upload image", "Camera"],
    index=0,
    key="input_mode_radio",
)
st.sidebar.markdown("---")

col1, col2 = st.sidebar.columns(2)

#  About Us
with col1:
    pdf_path = Path(__file__).resolve().parent / "AboutUs.pdf"

    if pdf_path.exists():
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label="About Us",
            data=pdf_bytes,
            file_name="AboutUs.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.error("PDF")

#  Log out
with col2:
    if st.button("Log out", use_container_width=True):
        st.session_state["logged_in"] = False
        st.session_state["user_id"] = None
        st.session_state["email"] = None
        st.session_state["position"] = None
        st.session_state["name"] = None

        cookies["logged_in"] = "0"
        cookies["user_id"] = ""
        cookies["email"] = ""
        cookies["position"] = ""
        cookies["name"] = ""
        cookies.save()

        st.rerun()


# Load model
try:
    model, size = load_full_or_wrap_head(MODEL_PATH)
    st.sidebar.success("Model loaded successfully")
except Exception as e:
    st.sidebar.error(f"Model loading failed: {e}")
    st.stop()

# ---------------- Main UI (Classifying) ----------------
st.markdown(
    """
<style>
.equal-row > div {
    display: flex;
    flex-direction: column;
}
[data-testid="stFileUploader"] [data-testid="stUploadedFile"] {
    display: none !important;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("Traffic Sign Classification 🚦")

input_bytes = None
input_hash = None
input_filename = None

st.markdown('<div class="equal-row">', unsafe_allow_html=True)
left, right = st.columns([1, 1], gap="large")

# ---- LEFT: input image (upload / camera) ----
with left:
    st.markdown("<h2 style='margin-top:0;'>Input image</h2>", unsafe_allow_html=True)

    if input_mode == "Upload image":
        file = st.file_uploader(
            "Upload an image (PNG/JPG/WEBP/HEIC...)",
            key="uploader",
            type=[
                "png",
                "jpg",
                "jpeg",
                "bmp",
                "webp",
                "tif",
                "tiff",
                "heic",
                "heif",
            ],
        )
        if file is not None:
            st.write(f"**Image name:** {file.name}")
            input_bytes = file.getvalue()
            input_filename = file.name
    else:
        camera_image = st.camera_input("Camera capture")
        if camera_image is not None:
            input_bytes = camera_image.getvalue()
            input_filename = "camera_capture.png"

    if input_bytes is not None:
        input_hash = hashlib.md5(input_bytes).hexdigest()
        try:
            st.image(
                load_image_from_bytes(input_bytes),
                use_container_width=False,
                width=300,
            )
            st.caption(
                f"{input_filename} | {len(input_bytes)} bytes | RGB ({input_mode})"
            )
        except Exception as e:
            st.error(f"Unable to read the image: {e}")
            input_bytes = None

CONFIDENCE_MIN = 0.65  # 0.5 = 50% | 0.6 = 60%

# ---- RIGHT: prediction ----
with right:
    st.markdown("<h2 style='margin-top:0;'>Result</h2>", unsafe_allow_html=True)

    if not input_bytes:
        if input_mode == "Upload image":
            st.info("Upload an image to see the prediction.")
        else:
            st.info("Capture an image from the camera to see the prediction.")
        st.markdown("</div>", unsafe_allow_html=True)
        st.stop()
    
    changed = st.session_state.get("last_input_hash") != input_hash

    if changed:
        st.session_state["last_input_hash"] = input_hash

    try:
        # 1) original image
        image = load_image_from_bytes(input_bytes)

        # 2) detect sign region
        detected_img = detect_sign_region(image)

        st.markdown(
            "<div style='font-size:16px; font-weight:600; margin-bottom:6px;'>Detected sign region</div>",
            unsafe_allow_html=True,
        )
        st.image(detected_img, width=200)

        # 3) preprocess detected region
        x = preprocess(detected_img, size)

        with st.spinner("Predicting..."):
            preds = model.predict(x, verbose=0)

        if is_binary_output(preds):
            p = float(np.ravel(preds)[0])
            idx = 1 if p >= threshold else 0
            confidence = p if idx == 1 else 1 - p
        else:
            probs = np.squeeze(preds, axis=0)
            idx = int(np.argmax(probs))
            confidence = float(probs[idx])

        if confidence < CONFIDENCE_MIN:
            st.warning(
                "🚫 **No traffic sign detected**\n\n"
                "The image does not contain a clear traffic sign."
            )
            st.stop()
        class_en = LABELS_EN[idx] if idx < len(LABELS_EN) else f"class_{idx}"
        class_ar = LABELS_AR[idx] if idx < len(LABELS_AR) else f"فئة_{idx}"
        confidence_pct = confidence * 100

        st.success(
            f"**Prediction** 🚦\n\n**Arabic:** {class_ar}\n\n**English:** {class_en}\n\n **Confidence:** {confidence_pct:.2f} %"
        )

        try:
            save_prediction_to_db(input_filename or "image", class_en)
        except Exception as e:
            st.warning(f"Could not save to MySQL DB: {e}")

        speak_text = class_ar if tts_lang == "ar" else class_en

        if auto_speak and changed:
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(mp3, token=str(uuid.uuid4()))
            except Exception as e:
                st.warning(f"TTS error: {e}")

        if st.button("🔊 Play voice"):
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(mp3, token=str(uuid.uuid4()))
            except Exception as e:
                st.warning(f"TTS error: {e}")

    except UnidentifiedImageError:
        st.error("The file is not a supported image.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

st.markdown("</div>", unsafe_allow_html=True)
