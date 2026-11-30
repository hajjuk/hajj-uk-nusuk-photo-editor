import streamlit as st
from PIL import Image
from rembg import remove
import io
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
    background-color: #f5f7f6;
}

/* Centre headings and general text */
h1, h2, h3, h4, h5, h6,
p, label, caption {
    text-align: center !important;
}

/* Centre Streamlit markdown and text content */
.stMarkdown,
.stText,
.stCaption {
    text-align: center;
}

/* Centre information and message boxes */
[data-testid="stAlert"] {
    text-align: center;
}

/* Centre radio option labels */
[data-testid="stRadio"] label {
    justify-content: center;
}

/* Centre uploaded images, QR codes and logos */
[data-testid="stImage"] {
    text-align: center;
}

/* Header styling */
.app-header {
    text-align: center;
    margin-bottom: 0px;
    padding-top: 10px;
}
.app-header h1 {
    color: #123B32;
    font-size: 36px;
    font-weight: 800;
    margin: 0 auto 8px auto;
    text-align: center;
}
.app-header h2 {
    color: #123B32;
    font-size: 25px;
    font-weight: 500;
    margin: 0 auto 4px auto;
    text-align: center;
}
.app-header p {
    text-align: center;
    margin: 5px auto 0 auto;
}
.developed-text {
    text-align: center;
    color: #666666;
    font-size: 13px;
    margin-bottom: 2px;
}

.brand-logo {
    display: flex;
    justify-content: center;
    margin-top: -5px;
    margin-bottom: 15px;
}

.footer-text {
    text-align: center;
    color: #777777;
    font-size: 12px;
    margin-top: 5px;
}
/* Photo selection polish */
div[data-testid="stRadio"] {
    margin-top: 10px;
    margin-bottom: 20px;
}

div[data-testid="stRadio"] label {
    padding: 8px 12px;
    border-radius: 10px;
}

/* Camera area spacing */
div[data-testid="stCameraInput"] {
    margin-top: 10px;
    border-radius: 12px;
    overflow: hidden;
}

/* Primary action button */
div.stButton > button[kind="primary"] {
    width: 100%;
    border-radius: 12px;
    min-height: 50px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
    <h1>HAJJ 2027</h1>
    <h2>NUSUK Photo Editor</h2>
    <p style="font-size:13px; color:#B3915A; margin-top:5px;">
        Developed by HAJJ UK
    </p>
</div>
""", unsafe_allow_html=True)
st.divider()

st.markdown("### Prepare your passport photograph")
st.write("We'll remove the background, replace it with white and prepare your image.")
st.info("Final image: 480 × 640 pixels | JPEG | Under 1 MB")

st.markdown("### Choose your photograph")
st.info("For best results when taking your selfie:\n\n- Face the camera straight-on.\n- Ensure your face is clearly visible.\n- Use good lighting, preferably natural light.\n- Keep your head and shoulders in the frame.\n- Avoid hats, glasses and shadows across your face.")
st.markdown(
    "<p style='text-align:center;'>Choose an option</p>",
    unsafe_allow_html=True
)

left_col, centre_col, right_col = st.columns([1, 3, 1])

with centre_col:
    radio_left, radio_middle, radio_right = st.columns([1, 3, 1])

    with radio_middle:
        photo_method = st.radio(
            "Choose an option",
            ["📷 Take a Selfie", "📁 Upload from Device"],
            horizontal=True,
            label_visibility="collapsed"
        )


selected_photo = None

if photo_method == "📷 Take a Selfie":
    st.caption(
        "Position yourself facing the camera, with your face clearly visible "
        "and good lighting."
    )
    selected_photo = st.camera_input("Take your selfie")

else:
    st.caption(
        "Choose a clear photograph from your device. JPG, JPEG, PNG or WEBP."
    )
st.info("For best results, upload a portrait selfie or photograph taken straight-on, with your face clearly visible, good lighting and your head and shoulders in the frame. Avoid distant, full-body photographs or images taken at an angle.")    
selected_photo = st.file_uploader(
        "Choose photograph",
        type=["jpg", "jpeg", "png", "webp"]
    )

if selected_photo:
    original = Image.open(selected_photo).convert("RGB")

    st.markdown("### Original photograph")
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
        # Aim for a moderate face size and place its centre slightly below the upper third,
        # leaving breathing room above the head while retaining the shoulders.
        target_face_height = 220
        scaled_face_height = face_box.height * base_scale
    if scaled_face_height > 0:
        recommended_zoom = int(round((target_face_height / scaled_face_height) * 100))
        recommended_zoom = max(80, min(160, recommended_zoom))

        auto_scale = base_scale * (recommended_zoom / 100)
        scaled_width = int(image_width * auto_scale)
        scaled_height = int(image_height * auto_scale)
        face_center_x = (face_box.origin_x + face_box.width / 2) * auto_scale
        face_center_y = (face_box.origin_y + face_box.height / 2) * auto_scale
        max_x = max(0, scaled_width - target_width)
        max_y = max(0, scaled_height - target_height)

        # Keep the detected face horizontally centred and position it at 30% of frame height.
        # Clamp the crop to the available image area, then convert to slider percentages.
        target_face_center_y = target_height * 0.32
        desired_crop_x = max(0, min(max_x, face_center_x - target_width / 2))
        desired_crop_y = max(0, min(max_y, face_center_y - target_face_center_y))

        if max_x > 0:
            auto_horizontal = int(round((desired_crop_x / max_x) * 100))
            auto_horizontal = max(0, min(100, auto_horizontal))
        auto_vertical = 50
      
    st.markdown("### Position your photograph")

    # Apply automatic framing values once for each newly processed photo.
    # Widget keys then preserve the user's manual adjustments on reruns.
    if st.session_state.get("reset_framing_controls", False):
        st.session_state["photo_horizontal"] = auto_horizontal
        st.session_state["photo_vertical"] = auto_vertical
        st.session_state["photo_zoom"] = recommended_zoom
        st.session_state["reset_framing_controls"] = False

    horizontal = st.slider("Horizontal positioning", 0, 100, key="photo_horizontal")
    vertical = st.slider("Vertical positioning", 0, 100, key="photo_vertical")
    zoom = st.slider("Zoom", 50, 200, key="photo_zoom")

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

    st.markdown("### Photo preview")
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
    st.success("Photograph prepared successfully!")
    st.write("Image dimensions: 480 × 640 pixels")
    st.write(f"File size: {file_size / 1024:.1f} KB")
    st.info("Please check your photo against the examples below. Use the adjustment sliders if needed before downloading.")
    st.download_button(
        label="Download passport photograph",
        data=output.getvalue(),
        file_name="hajj_nusuk_photo.jpg",
        mime="image/jpeg",
        type="primary"
    )

st.divider()

st.markdown("### NUSUK Photo Requirements")

with st.container(horizontal_alignment="center"):
    st.image("mens_photo_requirements.png", caption="Men's Photo Requirements", width=550)

with st.container(horizontal_alignment="center"):
    st.image("womens_photo_requirements.png", caption="Women's Photo Requirements", width=550)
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
