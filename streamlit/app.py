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
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, Model, Input
from gtts import gTTS
import streamlit.components.v1 as components
import pandas as pd

# ---------------- Firebase ----------------
import firebase_admin
from firebase_admin import credentials, firestore

# Initialize Firebase once
if not firebase_admin._apps:
    cred = credentials.Certificate("serviceAccountKey.json")  # Make sure this file is next to app.py
    firebase_admin.initialize_app(cred)

db = firestore.client()

# ---------------- Page config ----------------
st.set_page_config(page_title="Vision Maroor", page_icon="🚦", layout="wide")

# Sidebar state
if "sidebar_open" not in st.session_state:
    st.session_state["sidebar_open"] = True  # Open by default

top_col1, top_col2 = st.columns([1, 9])

# ---------------- App background style ----------------
st.markdown("""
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
""", unsafe_allow_html=True)

# ======================= USERS & SESSION =======================
VALID_USERS = {
    "admin": {"email": "admin@example.com", "password": "1234", "position": "Admin"},
    "user": {"email": "user@example.com", "password": "0000", "position": "User"},
}


@st.cache_data(show_spinner=False)
def load_users_from_db():
    """Load users from Firestore and merge with VALID_USERS."""
    users = VALID_USERS.copy()
    try:
        docs = db.collection("users").stream()
        for doc in docs:
            data = doc.to_dict() or {}
            users[doc.id] = {
                "email": data.get("email", ""),
                "password": data.get("password", ""),
                "position": data.get("position", ""),
            }
    except Exception as e:
        print("Error loading users from Firestore:", e)
    return users


if (
    "users" not in st.session_state
    or not isinstance(st.session_state["users"], dict)
    or any(not isinstance(v, dict) for v in st.session_state["users"].values())
):
    st.session_state["users"] = load_users_from_db()

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "register_mode" not in st.session_state:
    st.session_state["register_mode"] = False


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
                        Log in using your Email or Username
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            login_id = st.text_input("Email or Username")
            password = st.text_input("Password", type="password")

            col_l, col_r = st.columns(2)
            with col_l:
                login_btn = st.button("Log in", use_container_width=True)
            with col_r:
                register_btn = st.button("Register", use_container_width=True)

            if login_btn:
                users = st.session_state["users"]

                found_user = None
                for uname, data in users.items():
                    if not isinstance(data, dict):
                        continue
                    if login_id == uname or login_id == data.get("email"):
                        found_user = uname
                        break

                if found_user and users[found_user]["password"] == password:
                    st.session_state["logged_in"] = True
                    st.session_state["username"] = found_user
                    st.session_state["register_mode"] = False

                    email = ""
                    if isinstance(users.get(found_user), dict):
                        email = users[found_user].get("email", "")

                    try:
                        db.collection("logins").add({
                            "username": found_user,
                            "email": email,
                            "login_time": datetime.utcnow().isoformat()
                        })
                    except Exception as e:
                        st.warning(f"Login record was not saved: {e}")

                    st.rerun()
                else:
                    st.error("Invalid email/username or password")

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

            new_username = st.text_input("Choose a Username")
            new_email = st.text_input("Email")
            new_pass = st.text_input("Password", type="password")
            confirm_pass = st.text_input("Confirm Password", type="password")

            col_l, col_r = st.columns(2)
            with col_l:
                create_btn = st.button("Create Account", use_container_width=True)
            with col_r:
                back_btn = st.button("Back to Login", use_container_width=True)

            if create_btn:
                users = st.session_state["users"]

                if not new_username or not new_email or not new_pass or not confirm_pass:
                    st.error("All fields are required.")
                elif "@" not in new_email or "." not in new_email:
                    st.error("Enter a valid email address.")
                elif len(new_pass) < 8:
                    st.error("Password must be at least 8 characters.")
                elif not any(c.isalpha() for c in new_pass):
                    st.error("Password must contain at least one letter.")
                elif new_pass != confirm_pass:
                    st.error("Passwords do not match.")
                elif new_username in users:
                    st.error("Username already exists.")
                elif any(
                    isinstance(data, dict) and data.get("email") == new_email
                    for data in users.values()
                ):
                    st.error("Email is already registered.")
                else:
                    st.session_state["users"][new_username] = {
                        "email": new_email,
                        "password": new_pass,
                        "position": "",
                    }

                    try:
                        db.collection("users").document(new_username).set({
                            "email": new_email,
                            "password": new_pass,  # In real apps store hashed
                            "position": "",
                            "created_at": datetime.utcnow().isoformat()
                        })
                    except Exception as e:
                        st.warning(f"User was not saved to Firestore: {e}")

                    st.success("Account created successfully. Please log in.")
                    st.session_state["register_mode"] = False
                    st.rerun()

            if back_btn:
                st.session_state["register_mode"] = False
                st.rerun()


# ======================= ADMIN PAGE HELPERS =======================
@st.cache_data(ttl=10)
def fetch_users_from_firestore():
    users_docs = db.collection("users").stream()
    rows = []
    for doc in users_docs:
        data = doc.to_dict() or {}
        rows.append({
            "username": doc.id,
            "email": data.get("email", ""),
            "password": data.get("password", ""),
            "position": data.get("position", ""),
            "created_at": data.get("created_at", ""),
        })
    return rows


@st.cache_data(ttl=10)
def fetch_logins_from_firestore():
    logs_docs = (
        db.collection("logins")
        .order_by("login_time", direction=firestore.Query.DESCENDING)
        .limit(50)
        .stream()
    )
    rows = []
    for doc in logs_docs:
        data = doc.to_dict() or {}
        rows.append({
            "username": data.get("username", ""),
            "email": data.get("email", ""),
            "login_time": data.get("login_time", ""),
        })
    return rows


# ======================= ADMIN PAGE =======================
def admin_page():
    admin_tab = st.sidebar.radio(
        "Admin section",
        ["Users", "Login events"],
        index=0,
        key="admin_tab_radio"
    )

    st.markdown(
        """
        <div style='text-align: center;'>
            <h1>Admin page</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ================= TAB: USERS =================
    if admin_tab == "Users":
        st.subheader("Users & Positions")

        try:
            users_rows = fetch_users_from_firestore()
            if users_rows:
                df_users = pd.DataFrame(users_rows)

                original_usernames = set(df_users["username"].tolist())

                edited_df = st.data_editor(
                    df_users,
                    num_rows="dynamic",
                    disabled=["username", "email", "password", "created_at"],
                    key="users_editor",
                )

                if st.button("💾 Save positions / deletions"):
                    new_usernames = set(edited_df["username"].tolist())
                    deleted_usernames = original_usernames - new_usernames

                    # Update positions for remaining users
                    for _, row in edited_df.iterrows():
                        username = row["username"]
                        position = row.get("position", "")

                        try:
                            db.collection("users").document(username).update({
                                "position": position
                            })
                        except Exception as e:
                            st.warning(f"Error updating position for user {username}: {e}")

                        users_dict = st.session_state.get("users", {})
                        if isinstance(users_dict.get(username), dict):
                            users_dict[username]["position"] = position

                    # Delete removed users
                    for username in deleted_usernames:
                        try:
                            db.collection("users").document(username).delete()
                        except Exception as e:
                            st.warning(f"Error deleting user {username} from Firestore: {e}")

                        try:
                            st.session_state["users"].pop(username, None)
                        except Exception:
                            pass

                    load_users_from_db.clear()
                    fetch_users_from_firestore.clear()

                    st.success("Positions updated and deleted users removed.")
            else:
                st.info("No users found in Firestore.")
        except Exception as e:
            st.error(f"Error reading users: {e}")

        # ========= Add new user from Admin =========
        st.markdown("---")
        st.subheader("Add new user")

        with st.form("admin_add_user_form"):
            new_username = st.text_input("Username (unique)", key="admin_new_username")
            new_email = st.text_input("Email", key="admin_new_email")
            new_pass = st.text_input("Password", type="password", key="admin_new_pass")
            new_position = st.radio(
                "Position",
                ["Admin", "User"],
                index=1,
                key="admin_new_position"
            )

            submit_new_user = st.form_submit_button("➕ Create user")

        if submit_new_user:
            users_dict = st.session_state.get("users", {})

            if not new_username or not new_email or not new_pass:
                st.error("Username, Email, and Password are all required.")
            elif new_username in users_dict:
                st.error("This username already exists.")
            elif any(
                isinstance(data, dict) and data.get("email") == new_email
                for data in users_dict.values()
            ):
                st.error("This email is already registered.")
            elif "@" not in new_email or "." not in new_email:
                st.error("Enter a valid email address.")
            elif len(new_pass) < 8:
                st.error("Password must be at least 8 characters.")
            else:
                try:
                    db.collection("users").document(new_username).set({
                        "email": new_email,
                        "password": new_pass,  # In real apps store hashed
                        "position": new_position,
                        "created_at": datetime.utcnow().isoformat()
                    })

                    st.session_state["users"][new_username] = {
                        "email": new_email,
                        "password": new_pass,
                        "position": new_position,
                    }

                    load_users_from_db.clear()
                    fetch_users_from_firestore.clear()

                    st.success(f"User {new_username} created successfully.")
                except Exception as e:
                    st.error(f"Error creating user in Firestore: {e}")

    # ================= TAB: LOGIN EVENTS =================
    else:
        st.subheader("Login events")

        try:
            login_rows = fetch_logins_from_firestore()
            if login_rows:
                st.table(login_rows)
                st.caption("Only the most recent 50 logins are displayed.")
            else:
                st.info("No login records yet.")
        except Exception as e:
            st.error(f"Error reading login records: {e}")


# ======================= PAGE CONTROL =======================
if st.session_state["register_mode"] and not st.session_state["logged_in"]:
    register_page()
    st.stop()

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

current_user = st.session_state.get("username")
users_dict_full = st.session_state.get("users", {})
user_position = ""
if isinstance(users_dict_full.get(current_user), dict):
    user_position = users_dict_full[current_user].get("position", "") or ""

is_admin = str(user_position).lower() == "admin"

if is_admin:
    page = st.sidebar.radio("Page", ["Classifying", "Admin page"], index=0)
else:
    page = "Classifying"

if page == "Admin page" and is_admin:
    admin_page()
    st.stop()

# ---------------- Model paths ----------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "traffic35_1.keras"
INPUT_SIZE = 35

# ====== Labels (EN + AR) ======
LABELS_EN = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
    "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
    "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5 metric", "Walk", "Don't stop",
    "Right or left",
]

LABELS_AR = [
    "السرعة القصوى (20 كم)", "السرعة القصوى (30 كم)", "السرعة القصوى (50 كم)",
    "السرعة القصوى (60 كم)", "السرعة القصوى (70 كم)", "السرعة القصوى (80 كم)",
    "نهاية حد السرعة (80 كم)", "السرعة القصوى (100 كم)", "السرعة القصوى (120 كم)",
    "ممنوع التجاوز", "ممنوع التجاوز للمركبات التي تزيد عن 3.5 طن",
    "أولوية المرور عند التقاطع التالي", "طريق ذو أولوية", "إعطي أولوية", "توقف",
    "ممنوع مرور المركبات", "ممنوع مرور المركبات التي تزيد عن 3.5 طن", "ممنوع الدخول",
    "تحذير عام", "منعطف خطر إلى اليسار", "منعطف خطر إلى اليمين", "منعطفان متتاليان",
    " مطب", "طريق زلق", "تضيق الطريق من اليمين", "أعمال طريق", "إشارة ضوئية أمامك",
    "انتبه مشاة", "منطقة عبور أطفال", "عبور دراجات", "احذر الجليد/الثلج",
    "عبور حيوانات برية", "نهاية جميع قيود السرعة والتجاوز", "انعطف يمينًا ",
    "انعطف يسارًا ", "إلى الأمام فقط", "سِر مستقيمًا أو يمينًا", "سِر مستقيمًا أو يسارًا",
    "اتجه يمينًا", "اتجه يسارًا", "دوّار إلزامي", "نهاية منع التجاوز",
    "نهاية منع التجاوز للمركبات فوق 3.5 طن", "انتبه مشاة", "ممنوع التوقف", "يمين أو يسار",
]


# ---------------- Model helper functions ----------------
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
    return Model(inp, out, name="wrapped_head_30x30x3"), INPUT_SIZE


def load_image_from_bytes(b: bytes) -> Image.Image:
    if not b:
        raise ValueError("The file is empty")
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
        const tryPlay = () => a.play().catch(() => {{}});
        tryPlay();
        setTimeout(tryPlay, 150);
        document.addEventListener("click", tryPlay, {{ once: true }});
        document.addEventListener("keydown", tryPlay, {{ once: true }});
      }})();
    </script>
    """
    components.html(html, height=0)


# ---------------- Sidebar (Settings + logout) ----------------
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Threshold", 0.0, 1.0, 0.5, 0.01)
tts_lang = st.sidebar.selectbox("Spoken language", ["ar", "en"], index=0)
tts_slow = st.sidebar.toggle("Slow speed", value=False)
auto_speak = st.sidebar.checkbox("Auto speech", value=True)

st.sidebar.markdown("---")
current_user_sidebar = st.session_state.get("username", "Unknown")
current_user_position = ""
users_dict_for_sidebar = st.session_state.get("users", {})
if isinstance(users_dict_for_sidebar.get(current_user_sidebar), dict):
    current_user_position = users_dict_for_sidebar[current_user_sidebar].get("position", "")

st.sidebar.write(f"User: {current_user_sidebar} ({current_user_position})")
if st.sidebar.button("Log out"):
    st.session_state["logged_in"] = False
    st.session_state["username"] = None
    st.rerun()

# Load model
try:
    model, size = load_full_or_wrap_head(MODEL_PATH)
    st.sidebar.success("The model has been loaded")
except Exception as e:
    st.sidebar.error(f"Model loading failed: {e}")
    st.stop()

# ---------------- Main UI (Classifying) ----------------
st.markdown("""
<style>
.equal-row > div {
    display: flex;
    flex-direction: column;
}
</style>
""", unsafe_allow_html=True)

st.title("Traffic Sign 🚦")

st.markdown("""
<style>
[data-testid="stFileUploader"] [data-testid="stUploadedFile"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

file_bytes = None
file_hash = None

st.markdown('<div class="equal-row">', unsafe_allow_html=True)
left, right = st.columns([1, 1], gap="large")

# -------- Left column: Image --------
with left:
    st.markdown("<h2 style='margin-top:0;'>The image</h2>", unsafe_allow_html=True)

    file = st.file_uploader(
        "Upload the image (PNG/JPG/WEBP/HEIC...)",
        key="uploader",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff", "heic", "heif"],
    )

    if file is not None:
        st.write(f"**Image name:** {file.name}")

        file_bytes = file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()

        try:
            st.image(
                load_image_from_bytes(file_bytes),
                use_container_width=False,
                width=300,
            )
            st.caption(f"{file.name} | {len(file_bytes)} bytes | RGB")
        except Exception as e:
            st.error(f"Unable to read the image: {e}")

# -------- Right column: result + Firestore save --------
with right:
    st.markdown("<h2 style='margin-top:0;'>Result</h2>", unsafe_allow_html=True)

    if not file_bytes:
        st.info("Upload an image to display the prediction.")
        st.markdown("</div>", unsafe_allow_html=True)
        st.stop()

    changed = st.session_state.get("last_file_hash") != file_hash
    if changed:
        st.session_state["last_file_hash"] = file_hash

    try:
        image = load_image_from_bytes(file_bytes)
        x = preprocess(image, size)
        with st.spinner("Predicting…"):
            preds = model.predict(x, verbose=0)

        if is_binary_output(preds):
            p = float(np.ravel(preds)[0])
            idx = 1 if p >= threshold else 0
        else:
            probs = np.squeeze(preds, axis=0)
            idx = int(np.argmax(probs))

        class_en = LABELS_EN[idx] if idx < len(LABELS_EN) else f"class_{idx}"
        class_ar = LABELS_AR[idx] if idx < len(LABELS_AR) else f"فئة_{idx}"

        st.success(
            f" **Classification** 🚦\n\n"
            f"**Arabic:** {class_ar}\n\n"
            f"**English:** {class_en}"
        )

        # -------- Save in Firestore collections --------
        try:
            username = st.session_state.get("username", "unknown")
            users_dict = st.session_state.get("users", {})
            user_email = ""
            if isinstance(users_dict, dict) and isinstance(users_dict.get(username), dict):
                user_email = users_dict[username].get("email", "")

            db.collection("known Image").add({
                "class": class_en,
                "image path": file.name,
                "timestamp": datetime.utcnow().isoformat()
            })

            db.collection("path_image").add({
                "date added": datetime.utcnow().isoformat(),
                "image name": file.name,
                "path of image": file.name,
                "user email": user_email,
            })

        except Exception as e:
            st.warning(f"Could not save to Firestore: {e}")

        speak_text = class_ar if tts_lang == "ar" else class_en

        if auto_speak and changed:
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(mp3, token=str(uuid.uuid4()))
            except Exception as e:
                st.warning(f"Unable to generate audio: {e}")

        if st.button("🔊 Voice output"):
            try:
                mp3 = tts_bytes(speak_text, lang=tts_lang, slow=tts_slow)
                play_autoplay(mp3, token=str(uuid.uuid4()))
            except Exception as e:
                st.warning(f"Audio generation error: {e}")

    except UnidentifiedImageError:
        st.error("The file is not a supported image.")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

st.markdown("</div>", unsafe_allow_html=True)
