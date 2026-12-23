import base64
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

# Paths are relative to this file, so the app works from any folder
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "my_model.onnx"
IMG_SIZE = 640
MIN_CONF = 0.05  # my_model.onnx was exported with this minimum confidence

# YOLO class names

yolo_classes = [
    "battery",
    "biological",
    "cardboard",
    "clothes",
    "glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
]

# Disposal instructions for each class
disposal_messages = {
    "battery": "⚡ **Battery detected!** Dispose in the **HAZARDOUS** bin.",
    "biological": "🍃 **Biological waste detected!** Dispose in the **ORGANIC** bin.",
    "cardboard": "📦 **Cardboard detected!** Flatten and dispose in the **RECYCLING** bin.",
    "clothes": "👕 **Clothes detected!** Consider donating, or dispose in the **GENERAL** bin.",
    "glass": "🍶 **Glass detected!** Dispose in the **RECYCLING** bin.",
    "metal": "🔩 **Metal detected!** Dispose in the **RECYCLING** bin.",
    "paper": "📄 **Paper detected!** Dispose in the **RECYCLING** bin.",
    "plastic": "♻️ **Plastic detected!** Dispose in the **RECYCLING** bin.",
    "shoes": "👟 **Shoes detected!** Consider donating, or dispose in the **GENERAL** bin.",
    "trash": "🗑️ **General trash detected!** Dispose in the **GENERAL** bin.",
}

# Color coding for different waste categories
waste_colors = {
    "battery": "🟥",  # Red for hazardous
    "biological": "🟢",  # Green for compost/organic
    "cardboard": "🟡",  # Yellow for recycling
    "clothes": "🟦",  # Blue for donation/textile
    "glass": "🟡",  # Yellow for recycling
    "metal": "🟡",  # Yellow for recycling
    "paper": "🟡",  # Yellow for recycling
    "plastic": "🟡",  # Yellow for recycling
    "shoes": "🟦",  # Blue for donation/textile
    "trash": "⬛",  # Black for general waste
}

st.set_page_config(
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    page_title="Object Detection",
)

# Initialize session state variables
if "is_detecting" not in st.session_state:
    st.session_state.is_detecting = False
if "is_webcam_active" not in st.session_state:
    st.session_state.is_webcam_active = False


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the model once and share it between all visitors"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(MODEL_PATH), options, providers=["CPUExecutionProvider"]
    )


camera_component = components.declare_component(
    "garbage_camera", path=str(APP_DIR / "camera_component")
)


def detect(frame, conf_threshold, selected_classes):
    """Run the model on a BGR frame. Returns a list of (box, confidence, class name)"""
    h, w = frame.shape[:2]
    # Resize keeping the aspect ratio, then pad to a square
    scale = min(IMG_SIZE / h, IMG_SIZE / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2
    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(frame, (new_w, new_h))
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    model = load_model()
    output = model.run(None, {model.get_inputs()[0].name: blob})[0][0]

    detections = []
    for x1, y1, x2, y2, conf, class_id in output:
        name = yolo_classes[int(class_id)]
        if conf < max(conf_threshold, MIN_CONF):
            continue
        if selected_classes and name not in selected_classes:
            continue
        box = (
            int(np.clip((x1 - left) / scale, 0, w)),
            int(np.clip((y1 - top) / scale, 0, h)),
            int(np.clip((x2 - left) / scale, 0, w)),
            int(np.clip((y2 - top) / scale, 0, h)),
        )
        detections.append((box, float(conf), name))
    return detections


def draw_detections(frame, detections):
    for (x1, y1, x2, y2), conf, name in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
        cv2.putText(
            frame,
            f"{name}: {conf:.2f}",
            (x1, max(15, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )


def display_detection_messages(detected_classes):
    """Display disposal messages for detected objects with color coding"""
    if detected_classes:
        st.subheader("🎯 Detection Results:")
        # Get unique detected classes
        unique_classes = list(dict.fromkeys(detected_classes))
        
        # Display messages in columns for better layout
        if len(unique_classes) <= 2:
            cols = st.columns(len(unique_classes))
        else:
            cols = st.columns(2)
        
        for i, class_name in enumerate(unique_classes):
            col_index = i if len(unique_classes) <= 2 else i % 2
            with cols[col_index]:
                # Determine message type and color based on waste category
                if class_name == "battery":
                    st.error(f"🟥 {disposal_messages[class_name]}")
                elif class_name == "biological":
                    st.success(f"🟢 {disposal_messages[class_name]}")
                elif class_name in ["cardboard", "glass", "metal", "paper", "plastic"]:
                    st.warning(f"🟡 {disposal_messages[class_name]}")
                elif class_name in ["clothes", "shoes"]:
                    st.info(f"🟦 {disposal_messages[class_name]}")
                else:  # trash
                    st.error(f"⬛ {disposal_messages[class_name]}")


# Live object detection using the visitor's own camera, through the browser.
# As a fragment, only this part reruns for each frame, not the whole page.
@st.fragment
def live_streaming(conf_threshold, selected_classes):
    frame_data = st.session_state.get("camera")
    result, detected_classes = None, []

    if frame_data:
        jpeg = base64.b64decode(frame_data["image"].split(",", 1)[1])
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            h, w = frame.shape[:2]
            detections = detect(frame, conf_threshold, selected_classes)
            detected_classes = [name for _, _, name in detections]
            result = {
                "id": frame_data["id"],
                "boxes": [
                    {
                        "box": [x1 / w, y1 / h, x2 / w, y2 / h],
                        "conf": conf,
                        "name": name,
                    }
                    for (x1, y1, x2, y2), conf, name in detections
                ],
            }

    camera_component(result=result, key="camera", default=None)
    display_detection_messages(detected_classes)


def video_streaming(uploaded_file, conf_threshold, selected_classes):
    stframe = st.empty()
    message_container = st.empty()

    with tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(uploaded_file.name).suffix
    ) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        video_path = tmp_file.name

    cap = cv2.VideoCapture(video_path)
    # Check about 5 frames per second of video, so a small CPU can keep up
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / 5))
    all_detected_classes = []
    index = 0

    try:
        while cap.grab():
            index += 1
            if (index - 1) % step:
                continue
            ret, frame = cap.retrieve()
            if not ret:
                break

            detections = detect(frame, conf_threshold, selected_classes)
            all_detected_classes.extend(name for _, _, name in detections)
            draw_detections(frame, detections)
            stframe.image(frame, channels="BGR")
            with message_container.container():
                display_detection_messages(all_detected_classes)
    finally:
        cap.release()
        os.unlink(video_path)

    if index == 0:
        st.error("Could not read this video. Try an MP4 (H.264) file.")


# Function for object detection on uploaded image
def image_detection(uploaded_file, conf_threshold, selected_classes):
    # Apply phone photo rotation; convert handles transparent and grayscale images
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    detections = detect(image_cv, conf_threshold, selected_classes)
    draw_detections(image_cv, detections)

    # Display the image and detection messages
    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(image_cv, channels="BGR")
    with col2:
        display_detection_messages([name for _, _, name in detections])


# Callbacks run before the page redraws, so button labels are always up to date
def toggle_webcam():
    st.session_state.is_webcam_active = not st.session_state.is_webcam_active
    st.session_state.is_detecting = st.session_state.is_webcam_active


def toggle_detection():
    st.session_state.is_detecting = not st.session_state.is_detecting


# Sidebar controls for user input
with st.sidebar:
    st.title("Object Detection Settings " + "⚙️")
    confidence_threshold = st.slider("Confidence Threshold", MIN_CONF, 1.0, 0.2)
    selected_classes = st.multiselect(
        "Select classes for object detection", yolo_classes
    )

    # Unified file uploader for both images and videos
    uploaded_file = st.file_uploader(
        "Upload an image or video " + "📤",
        type=["mp4", "mov", "avi", "m4v", "jpg", "png", "jpeg"],
    )

    st.button(
        "Use Webcam 📷" if not st.session_state.is_webcam_active else "Stop Webcam 🛑",
        on_click=toggle_webcam,
    )

    st.button(
        (
            "Start Detection ▶️"
            if not st.session_state.is_detecting
            else "Stop Detection 🛑"
        ),
        on_click=toggle_detection,
        disabled=(not uploaded_file and not st.session_state.is_webcam_active),
    )

    # Add a legend section
    st.markdown("---")
    st.subheader("📋 Disposal Guide")
    with st.expander("View all disposal instructions"):
        # Group by color categories
        st.markdown("### 🟥 **Hazardous Bin**")
        st.error("⚡ **Battery:** Dispose in the **HAZARDOUS** bin.")
        
        st.markdown("### 🟢 **Organic Bin**")
        st.success("🍃 **Biological:** Dispose in the **ORGANIC** bin.")
        
        st.markdown("### 🟡 **Recyclables**")
        st.warning("📦 **Cardboard:** Flatten and dispose in the **RECYCLING** bin.")
        st.warning("🍶 **Glass:** Dispose in the **RECYCLING** bin.")
        st.warning("🔩 **Metal:** Dispose in the **RECYCLING** bin.")
        st.warning("📄 **Paper:** Dispose in the **RECYCLING** bin.")
        st.warning("♻️ **Plastic:** Dispose in the **RECYCLING** bin.")
        
        st.markdown("### 🟦 **Donate**")
        st.info("👕 **Clothes:** Consider **Donating** or dispose in the **GENERAL** bin.")
        st.info("👟 **Shoes:** Consider **Donating** or dispose in the **GENERAL** bin.")
        
        st.markdown("### ⬛ **General Waste**")
        st.error("🗑️ **Trash:** Dispose in the **GENERAL** bin.")

# Handle object detection based on user input
if st.session_state.is_detecting:
    if st.session_state.is_webcam_active:
        st.info("Detecting objects using webcam...")
        live_streaming(confidence_threshold, selected_classes)
    elif uploaded_file:
        file_extension = uploaded_file.name.split(".")[-1].lower()
        if file_extension in ["mp4", "mov", "avi", "m4v"]:
            st.info("Detecting objects in video...")
            video_streaming(uploaded_file, confidence_threshold, selected_classes)
        elif file_extension in ["jpg", "jpeg", "png"]:
            st.info("Detecting objects in image...")
            image_detection(uploaded_file, confidence_threshold, selected_classes)
else:
    st.title("Smart Garbage Detection & Sorting Assistant")
    st.info("Upload an image or video, or start the webcam for object detection.")

    col1, col2 = st.columns(2)
    with col1:
        st.write(
            """
            ### 🗂️ Garbage Detection Using YOLO
            This is a group project by **Num Chakhatanon** and **Dawis Meedech** to help people sort garbage more easily.
            
            **Features:**
            - Real-time object detection via webcam
            - Image and video analysis
            - Smart disposal recommendations
            - Multiple waste categories supported
            """
        )
    
    with col2:
        st.write(
            """
            ### 📖 How to Use:
            1. **Upload** an image/video or use your **webcam**
            2. **Adjust** confidence threshold as needed
            3. **Select** specific classes to detect (optional)
            4. **Start detection** and follow the disposal instructions
            
            The system will automatically provide disposal guidance for detected items!
            """
        )
