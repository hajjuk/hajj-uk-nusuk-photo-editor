import streamlit as st
from PIL import Image
from rembg import remove
import io
import base64
import qrcode
import numpy as np
import os
import cv2
from types import SimpleNamespace

# -----------------------------
# Face detector
# ------------------------------
@st.cache_resource
def load_face_detector():
    model_path = "face_detection_yunet_2023mar.onnx"
    return cv2.FaceDetectorYN.create(
        model_path,
        "",
        (320, 320),
        0.6,
        0.3,
        5000
    )

def detect_face(image):
    try:
        image_np = np.array(image.convert("RGB"))
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        detector = load_face_detector()
        detector.setInputSize((image_bgr.shape[1], image_bgr.shape[0]))

        _, faces = detector.detect(image_bgr)

        if faces is not None and len(faces) > 0:
            face = max(faces, key=lambda f: f[2] * f[3])

            return SimpleNamespace(
                origin_x=int(face[0]),
                origin_y=int(face[1]),
                width=int(face[2]),
                height=int(face[3])
            )

        return None

    except Exception as e:
        st.warning(f"Automatic face detection unavailable: {e}")
        return None

# -----------------------------
# HAJJ UK - NUSUK PHOTO EDITOR
# -----------------------------
st.set_page_config(
    page_title="HAJJ 2027 NUSUK Photo Editor",
    page_icon="📷",
    layout="centered"
)

WHATSAPP_LINK = "https://chat.whatsapp.com/LtJPCiDUdxE1tMcqDq3Wmn"

st.markdown("""
<style>
.stApp {
    background-color: #F7F5F1;
}
h1, h2, h3, h4, h5, h6, p, label, caption {
    text-align: center !important;
}
.stMarkdown, .stText, .stCaption {
    text-align: center;
}
[data-testid="stAlert"] {
    text-align: center;
}
[data-testid="stImage"] {
    text-align: center;
}
.app-header {
    text-align: center;
    padding: 24px 18px 26px;
    margin: 0 auto 22px auto;
    background: linear-gradient(135deg, #FFFFFF 0%, #F8F5EF 100%);
    border-radius: 18px;
    box-shadow: 0 5px 18px rgba(178, 138, 80, 0.12);
    border: 1px solid #E8DCCB;
}
.app-header .eyebrow {
    color: #B28A50;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    margin: 0 0 7px 0;
}
.app-header h1 {
    color: #8C693B;
    font-size: 34px;
    font-weight: 800;
    margin: 0 auto 4px auto;
    text-align: center;
}
.app-header h2 {
    color: #8C693B;
    font-size: 23px;
    font-weight: 500;
    margin: 0 auto 10px auto;
    text-align: center;
}
.app-header .brandline {
    color: #B28A50;
    font-size: 13px;
    margin: 0 auto;
}
.intro-title {
    color: #8C693B;
    font-size: 26px;
    font-weight: 700;
    text-align: center;
    margin: 8px 0 8px 0;
}
.intro-copy {
    color: #475569;
    font-size: 16px;
    text-align: center;
    line-height: 1.55;
    margin-bottom: 18px;
}
.requirement-card {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 14px;
    padding: 14px 12px;
    margin: 10px 0 22px 0;
    text-align: center;
}
.requirement-card .requirement-title {
    color: #8C693B;
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 10px;
}
.requirement-items {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
}
.requirement-pill {
    background: #F8F3EA;
    color: #8C693B;
    border: 1px solid #E8DCCB;
    border-radius: 999px;
    padding: 7px 12px;
    font-size: 13px;
}
.photo-guidance {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 14px;
    padding: 16px 18px;
    text-align: left;
    margin: 10px 0 14px 0;
}
.photo-guidance-title {
    color: #8C693B;
    font-size: 16px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 10px;
}
.photo-guidance ul {
    color: #334155;
    padding-left: 22px;
    margin: 0;
    line-height: 1.7;
}
div[data-testid="stCameraInput"] {
    margin-top: 10px;
    border-radius: 12px;
    overflow: hidden;
}
div.stButton > button[kind="primary"] {
    width: 100%;
    border-radius: 12px;
    min-height: 50px;
    font-weight: 600;
}
div.stButton > button {
    border-radius: 12px;
    min-height: 54px;
    font-weight: 600;
    border: 1px solid #D5E2DC;
}
div.stButton > button:hover {
    border-color: #B39164;
    color: #8C693B;
}

/* Stage 3: photo workflow polish */
.photo-step-title {
    color: #8C693B;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    margin: 24px 0 6px 0;
}
.photo-step-copy {
    color: #64748B;
    text-align: center;
    font-size: 14px;
    line-height: 1.55;
    margin: 0 0 12px 0;
}
.photo-status-card {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 14px;
    padding: 14px 16px;
    margin: 12px 0;
    text-align: center;
}
div[data-testid="stSlider"] {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 12px;
    padding: 10px 14px 4px 14px;
    margin: 8px 0;
}

@media (max-width: 640px) {
    .app-header {
        padding: 20px 12px;
        border-radius: 14px;
    }
    .app-header h1 {
        font-size: 30px;
    }
    .app-header h2 {
        font-size: 20px;
    }
    .intro-title {
        font-size: 22px;
    }
}

/* Stage 4 visual polish */
:root { --nusuk-gold: #B28A50; --nusuk-dark-gold: #8C693B; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #B28A50 !important;
    border-color: #B28A50 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background-color: #B28A50 !important;
}
[data-testid="stSlider"] {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 12px;
    padding: 12px 14px 4px;
    margin-bottom: 10px;
}
.download-completion {
    background: #FFFFFF;
    border: 1px solid #E8DCCB;
    border-radius: 16px;
    padding: 18px 16px;
    text-align: center;
    margin: 12px 0;
}
.download-completion h3 { color: #8C693B; margin-bottom: 4px; }
.download-completion p { color: #52635D; margin-bottom: 0; }

/* NUSUK brand colour overrides */
button[kind="primary"], div.stButton > button[kind="primary"], [data-testid="stDownloadButton"] button {
    background: #B28A50 !important;
    border-color: #B28A50 !important;
    color: #FFFFFF !important;
}
button[kind="primary"]:hover, div.stButton > button[kind="primary"]:hover, [data-testid="stDownloadButton"] button:hover {
    background: #8C693B !important;
    border-color: #8C693B !important;
    color: #FFFFFF !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #B28A50 !important; border-color: #B28A50 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div { background-color: #B28A50 !important; }
[data-testid="stExpander"] summary, a { color: #8C693B !important; }
[data-testid="stAlert"] { border-color: #E8DCCB !important; }

/* Stronger NUSUK-gold slider overrides */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background-color: #B28A50 !important;
    border: 2px solid #B28A50 !important;
    box-shadow: none !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="presentation"] {
    background-color: #B28A50 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background-color: #B28A50 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] * {
    accent-color: #B28A50 !important;
}

/* Final polish: responsive requirement panels and gold slider accents */
@media (max-width: 640px) {
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] { flex: 1 1 100% !important; width: 100% !important; }
}
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stTickBar"] { color: #B28A50 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] { background: #B28A50 !important; border-color: #B28A50 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child { background: #EDE7DF !important; }
[data-testid="stSlider"] [data-baseweb="slider"] > div:first-child > div { background: #B28A50 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="presentation"] { background: #B28A50 !important; }

/* HAJJ UK mobile readability and restored Nusuk gold palette */
:root { --nusuk-gold:#B28A50; --nusuk-dark:#8C693B; --nusuk-bg:#F7F5F1; --nusuk-text:#334155; }
html, body, [data-testid="stApp"] { color:var(--nusuk-text) !important; }
[data-testid="stAppViewContainer"] { background:var(--nusuk-bg) !important; }
/* Streamlit default text elements: enforce readable dark contrast */
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span, [data-testid="stCaptionContainer"],
.stText, label, .stMarkdown { color:#334155 !important; }
h1,h2,h3,h4,h5,h6 { color:#8C693B !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stSlider"] label, [data-testid="stFileUploader"] label,
[data-testid="stCameraInput"] label { color:#334155 !important; }
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] { color:#334155 !important; }
[data-testid="stAlert"] p { color:#334155 !important; }
/* Buttons */
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
button[kind="primary"] { background:#B28A50 !important; color:white !important; border-color:#B28A50 !important; }
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover,
button[kind="primary"]:hover { background:#8C693B !important; color:white !important; border-color:#8C693B !important; }
/* Slider tracks and labels */
[data-testid="stSlider"] { background:#fff !important; }
[data-testid="stSlider"] * { color:#334155 !important; }
[data-testid="stSlider"] [role="slider"] { background:#B28A50 !important; border-color:#B28A50 !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div[role="presentation"] { background:#B28A50 !important; }
/* Links and expander text */
a { color:#8C693B !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color:#8C693B !important; }
/* Mobile: tighter spacing, cards and full-width buttons */
@media(max-width:640px) {
  .block-container { padding-top:1rem !important; padding-bottom:1.5rem !important; padding-left:1rem !important; padding-right:1rem !important; }
  [data-testid="stVerticalBlock"] { gap:0.7rem !important; }
  .app-header { padding:16px 12px !important; margin-bottom:14px !important; }
  .app-header h1 { font-size:28px !important; }
  .app-header h2 { font-size:18px !important; }
  .intro-title { font-size:21px !important; }
  .intro-copy, .photo-step-copy { font-size:15px !important; line-height:1.5 !important; }
  .requirement-card,.photo-guidance,.photo-status-card,.download-completion { padding:13px !important; }
  [data-testid="stHorizontalBlock"] { gap:0.5rem !important; }
  [data-testid="stButton"] button,[data-testid="stDownloadButton"] button { min-height:48px !important; font-size:16px !important; }
}

/* Final mobile contrast and compact photo details */
[data-testid="stAlert"] { background:#F8F3EA !important; color:#334155 !important; }
[data-testid="stAlert"] * { color:#334155 !important; }
[data-testid="stCameraInput"] button, [data-testid="stCameraInput"] button * {
    color:#FFFFFF !important; background:#B28A50 !important;
}
[data-testid="stCameraInput"] button { border-color:#B28A50 !important; }
.photo-specs-compact { display:flex; flex-wrap:wrap; justify-content:center; gap:8px;
    margin:14px 0 18px; }
.photo-spec-item { background:#F8F3EA; border:1px solid #E8DCCB; border-radius:12px;
    padding:8px 12px; text-align:center; color:#334155; }
.photo-spec-label { font-size:12px; color:#64748B; margin-bottom:2px; }
.photo-spec-value { font-size:17px; font-weight:700; color:#334155; }
[data-testid="stDownloadButton"] button { font-size:16px !important; font-weight:700 !important; }
@media(max-width:640px) {
 .photo-spec-item { flex:1 1 28%; min-width:90px; padding:7px 9px; }
 .photo-spec-value { font-size:15px !important; }
 .download-completion h3 { font-size:22px !important; }
 .download-completion p { font-size:15px !important; line-height:1.45 !important; }
}

</style>
""", unsafe_allow_html=True)


with open("hajj_uk_logo_header.webp", "rb") as logo_file:
    logo_data = base64.b64encode(logo_file.read()).decode("utf-8")

st.markdown(
    f"""
    <div class="app-header">
        <img src="data:image/webp;base64,{logo_data}"
             style="width:180px; max-width:60%; height:auto; display:block; margin:0 auto 25px;">
        <h1>HAJJ 2027</h1>
        <h2>NUSUK 2027 – Photo Assistant</h2>
        <p class="brandline">A HAJJ UK Service</p>
    </div>
    """,
    unsafe_allow_html=True
)


st.markdown('<div class="intro-title">Prepare your NUSUK photograph</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="intro-copy">Prepare your photograph for Hajj 2027 registration. '
    'We will remove the background and create a clean white backdrop.</div>',
    unsafe_allow_html=True
)
st.markdown("""
<div class="requirement-card">
    <div class="requirement-title">Your photo will be prepared to meet these specifications</div>
    <div class="requirement-items">
        <span class="requirement-pill">480 × 640 pixels</span>
        <span class="requirement-pill">JPEG format</span>
        <span class="requirement-pill">Under 1 MB</span>
        <span class="requirement-pill">White background</span>
    </div>
</div>
""", unsafe_allow_html=True)


st.markdown("### Select your photograph")
st.markdown("""
<div class="photo-guidance">
    <div class="photo-guidance-title">Tips for the best photo</div>
    <ul>
        <li>Face the camera straight-on.</li>
        <li>Ensure your face is clearly visible.</li>
        <li>Use good lighting, preferably natural light.</li>
        <li>Keep your head and shoulders in the frame.</li>
        <li>Avoid hats, glasses and shadows across your face.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<p style='text-align:center; color:#475569;'>Choose how you'd like to add your photograph</p>",
    unsafe_allow_html=True
)

photo_col1, photo_col2 = st.columns(2)
if "photo_method" not in st.session_state:
    st.session_state["photo_method"] = None

with photo_col1:
    if st.button("📷  Take a selfie", use_container_width=True, key="choose_camera"):
        st.session_state["photo_method"] = "camera"

with photo_col2:
    if st.button("📁  Upload a photo", use_container_width=True, key="choose_upload"):
        st.session_state["photo_method"] = "upload"

photo_method = st.session_state["photo_method"]
selected_photo = None

if photo_method == "camera":
    st.caption("Position your face in the camera and take your photo.")
    selected_photo = st.camera_input("Take your selfie", label_visibility="collapsed")
elif photo_method == "upload":
    st.caption("Select a photograph saved on your device.")
    selected_photo = st.file_uploader(
        "Choose photograph",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
else:
    st.info("Choose one of the options above to get started.")

if selected_photo:
    original = Image.open(selected_photo).convert("RGB")

    st.markdown('<div class="photo-step-title">Step 1 · Review your photo</div><div class="photo-step-copy">Check the photo you selected before preparing it.</div>', unsafe_allow_html=True)

    with st.container(horizontal_alignment="center"):
        st.image(original, width=300)
        if st.button("Remove background and prepare photo", type="primary"):
            with st.spinner("Processing your photograph..."):
                original_bytes = io.BytesIO()
                original.save(original_bytes, format="PNG")
                processed = remove(original_bytes.getvalue())
                rgba_image = Image.open(io.BytesIO(processed)).convert("RGBA")
                white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
                white_background.alpha_composite(rgba_image)
                st.session_state["processed_image"] = white_background.convert("RGB")
                # Reset framing controls whenever a new photo is processed
                st.session_state["reset_framing_controls"] = True

if "processed_image" in st.session_state:
    image = st.session_state["processed_image"]
    face_box = detect_face(image)

    recommended_zoom = 125
    auto_horizontal = 50
    auto_vertical = 50

    # Face-guided automatic framing defaults
    target_width, target_height = 480, 640
    image_width, image_height = image.size
    base_scale = max(target_width / image_width, target_height / image_height)

    if face_box:
        st.info("Face detected! Automatic framing has been calculated. You can fine-tune it using the sliders.")
        target_face_height = 220
        scaled_face_height = face_box.height * base_scale
        if scaled_face_height > 0:
            recommended_zoom = int(round((target_face_height / scaled_face_height) * 100))
            recommended_zoom = max(80, min(160, recommended_zoom))

            auto_scale = base_scale * (recommended_zoom / 100)
            scaled_width = int(image_width * auto_scale)
            scaled_height = int(image_height * auto_scale)
            face_center_x = (face_box.origin_x + face_box.width / 2) * auto_scale
            max_x = max(0, scaled_width - target_width)
            target_face_center_y = target_height * 0.32
            desired_crop_x = max(0, min(max_x, face_center_x - target_width / 2))
            if max_x > 0:
                auto_horizontal = int(round((desired_crop_x / max_x) * 100))
                auto_horizontal = max(0, min(100, auto_horizontal))
    else:
        st.warning("No face detected. You can still use the sliders to adjust your photograph.")

    st.markdown('<div class="photo-step-title">Step 2 · Check the photo requirements</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="photo-step-copy">Before adjusting your photograph, compare it with the examples below.</div>',
        unsafe_allow_html=True
    )
    try:
        requirements_image = Image.open("photo_requirements.png")
        mid = requirements_image.width // 2
        men_panel = requirements_image.crop((0, 0, mid, requirements_image.height))
        women_panel = requirements_image.crop((mid, 0, requirements_image.width, requirements_image.height))
        req_col1, req_col2 = st.columns(2, gap="small")
        with req_col1:
            st.image(men_panel, use_container_width=True)
        with req_col2:
            st.image(women_panel, use_container_width=True)
    except FileNotFoundError:
        st.warning("Photo requirements image not found. Please add photo_requirements.png to the GitHub repository.")

    st.markdown('<div class="photo-step-title">Step 3 · Adjust your photo</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="photo-step-copy">Your photo is automatically positioned. Use the sliders below to fine-tune your photograph so that your face, head and shoulders match the positioning shown in the examples above.</div>',
        unsafe_allow_html=True
    )
    # Apply automatic framing values once for each newly processed photo.
    # Widget keys then preserve the user's manual adjustments on reruns.
    if st.session_state.get("reset_framing_controls", False):
        st.session_state["photo_horizontal"] = auto_horizontal
        st.session_state["photo_vertical"] = auto_vertical
        st.session_state["photo_zoom"] = recommended_zoom
        st.session_state["reset_framing_controls"] = False

    st.markdown("**Fine-tune the framing**")
    st.caption("Adjust only if needed. The preview updates as you move each control.")

    reset_col, _ = st.columns([1, 2])
    with reset_col:
        if st.button("↺ Reset adjustments", key="reset_adjustments"):
            st.session_state["photo_horizontal"] = auto_horizontal
            st.session_state["photo_vertical"] = auto_vertical
            st.session_state["photo_zoom"] = recommended_zoom

    horizontal = st.slider("↔  Horizontal · Left / Right", 0, 100, key="photo_horizontal")
    vertical = st.slider("↕  Vertical · Up / Down", 0, 100, key="photo_vertical")
    zoom = st.slider("⊕  Zoom · Smaller / Larger", 50, 200, key="photo_zoom")

    # Resize image according to zoom
    scale = base_scale * (zoom / 100)
    resized_width = max(1, int(image_width * scale))
    resized_height = max(1, int(image_height * scale))
    resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)

    # Calculate crop or padding independently for each dimension
    max_x = max(0, resized_width - target_width)
    max_y = max(0, resized_height - target_height)

    # Horizontal handling
    if resized_width >= target_width:
        source_left = int(max_x * horizontal / 100)
        destination_x = 0
        crop_width = target_width
    else:
        source_left = 0
        destination_x = int((target_width - resized_width) * horizontal / 100)
        crop_width = resized_width

    # Vertical handling
    if resized_height >= target_height:
        source_top = int(max_y * vertical / 100)
        destination_y = 0
        crop_height = target_height
    else:
        source_top = 0
        destination_y = int((target_height - resized_height) * vertical / 100)
        crop_height = resized_height

    # Create white background and place the photograph correctly
    canvas = Image.new("RGB", (target_width, target_height), (255, 255, 255))

    cropped_image = resized.crop((
        source_left,
        source_top,
        source_left + crop_width,
        source_top + crop_height
    ))

    canvas.paste(cropped_image, (destination_x, destination_y))
    final_image = canvas

    st.markdown('<div class="photo-step-title">Step 4 · Preview your finished photo</div><div class="photo-step-copy">Review the result below. You can still adjust the framing above.</div>', unsafe_allow_html=True)
    with st.container(horizontal_alignment="center"):
         st.image(final_image, width=300)
    # Compress JPEG to below 1 MB
    quality = 100
    while True:
        output = io.BytesIO()
        final_image.save(output, format="JPEG", quality=quality, optimize=True, subsampling=0)
        if output.tell() < 950000 or quality <= 20:
            break
        quality -= 5

    file_size = output.tell()
    jpeg_bytes = output.getvalue()
    st.markdown(
        '<div class="download-completion"><h3>✓ Your photo is ready!</h3>'
        '<p>Review your photograph before downloading for your NUSUK registration.</p></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="photo-specs-compact">'
        f'<div class="photo-spec-item"><div class="photo-spec-label">Dimensions</div><div class="photo-spec-value">480 × 640</div></div>'
        f'<div class="photo-spec-item"><div class="photo-spec-label">Format</div><div class="photo-spec-value">JPEG</div></div>'
        f'<div class="photo-spec-item"><div class="photo-spec-label">File size</div><div class="photo-spec-value">{file_size / 1024:.1f} KB</div></div>'
        f'</div>', unsafe_allow_html=True
    )

    # Mobile-friendly native share flow (especially useful inside Telegram on iPhone).
    # Keep Streamlit's standard download as a fallback.
    photo_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    share_component = f"""<div style="font-family:Arial,sans-serif;text-align:center;padding:8px;">
      <button id="sharePhoto" style="background:#8C693B;color:white;border:0;border-radius:12px;padding:14px 20px;font-size:16px;font-weight:700;width:100%;">
        📲 Save / Share Photo
      </button>
      <div id="shareStatus" style="font-size:14px;color:#475569;margin-top:10px;">On iPhone, choose <b>Save Image</b> in the share sheet.</div>
      <a id="fallbackDownload" download="hajj_nusuk_photo.jpg" href="data:image/jpeg;base64,{photo_b64}" style="display:block;margin-top:12px;background:#F7F5F1;color:#8C693B;border:1px solid #DCCDB8;border-radius:12px;padding:12px;text-decoration:none;font-weight:700;">⬇ Download JPEG (fallback)</a>
    </div>
    <script>
      const b64 = "{photo_b64}";
      const button = document.getElementById('sharePhoto');
      button.addEventListener('click', async () => {{
        const status = document.getElementById('shareStatus');
        try {{
          const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
          const file = new File([bytes], 'hajj_nusuk_photo.jpg', {{type:'image/jpeg'}});
          if (navigator.share && navigator.canShare && navigator.canShare({{files:[file]}})) {{
            await navigator.share({{files:[file], title:'HAJJ UK NUSUK Photo'}});
            status.textContent = 'Use Save Image / Save to Photos in the share sheet.';
          }} else {{
            status.textContent = 'Sharing is not supported here. Use the Download JPEG link below.';
          }}
        }} catch (e) {{
          status.textContent = 'Sharing was cancelled or unavailable. Use the Download JPEG link below.';
        }}
      }});
    </script></div>"""
    st.components.v1.html(share_component, height=170, scrolling=False)
    st.markdown("""
    <div class="photo-guidance">
      <div class="photo-guidance-title">Save your photo to your phone</div>
      <ul>
        <li><b>iPhone in Telegram:</b> Tap <b>Save / Share Photo</b>. In the iPhone share sheet, look for <b>Save Image</b> or <b>Save to Photos</b>.</li>
        <li>If the share button is unavailable, use <b>Download JPEG (fallback)</b>.</li>
        <li><b>Android / desktop:</b> Use the download link as an alternative.</li>
      </ul>
    </div>
    <p style="text-align:center;color:#475569;">Please check the official photo requirements before using your photo.</p>
    """, unsafe_allow_html=True)

st.divider()
st.markdown("### Hajj 2027 Support & Guidance")
st.write("For Hajj 2027 support and guidance, join the HAJJ UK WhatsApp group.")
st.markdown(f"[Join the Hajj 2027 WhatsApp Group]({WHATSAPP_LINK})")

qr_image = qrcode.make(WHATSAPP_LINK)
qr_buffer = io.BytesIO()
qr_image.save(qr_buffer, format="PNG")
import base64

qr_base64 = base64.b64encode(qr_buffer.getvalue()).decode()

st.markdown(
    f"""
    <div style="width:100%; display:flex; flex-direction:column; align-items:center;">
        <img src="data:image/png;base64,{qr_base64}" width="200">
        <p style="text-align:center; color:#777; margin-top:15px;">
            Scan the QR code to join the Hajj 2027 WhatsApp group.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

with open("hajj_uk_logo.png", "rb") as logo_file:
    logo_base64 = base64.b64encode(logo_file.read()).decode()

st.markdown(
    "<div style='text-align:center; padding-top:20px;'>"
    "<p style='color:#B39164; font-size:14px; font-weight:600;'>"
    "A HAJJ UK Service"
    "</p></div>",
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <div style="text-align:center; width:100%;">
        <img src="data:image/png;base64,{logo_base64}"
             width="150"
             style="display:block; margin:0 auto;">
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div style="text-align:center;">
        <p style="color:#765A3D; font-size:12px; margin:3px 0;">
            HAJJ UK · Hajj 2027
        </p>
        <p style="color:#B39164; font-size:12px; margin:3px 0;">
            Nusuk Photo Preparation Tool
        </p>
        <p style="color:#777777; font-size:12px; margin-top:12px;">
            Supporting pilgrims on their journey to Hajj 2027.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
