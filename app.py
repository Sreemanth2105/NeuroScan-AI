"""
NeuroScan AI — Streamlit application
Educational brain-MRI classification prototype. Not a medical diagnostic tool.

Expected Google Drive structure:
NeuroScan_AI/
  configuration/model_config.json
  models/...
  app/app.py

The app uses the saved Keras model and the preprocessing recorded in model_config.json.
It does not train or download the dataset.
"""

from __future__ import annotations

import io
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Optional libraries are handled gracefully.
try:
    import tensorflow as tf
except Exception:
    tf = None

try:
    import cv2
except Exception:
    cv2 = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage
    )
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False


# -------------------------------------------------------------------
# PAGE CONFIGURATION AND PATHS
# -------------------------------------------------------------------

st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CONFIG_PATH = ROOT / "configuration" / "model_config.json"
MODEL_DIR = ROOT / "models"
HISTORY_PATH = ROOT / "outputs" / "prediction_history.csv"

DEFAULT_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

# Original NeuroScan AI interface: navy canvas, blue sidebar and teal hero.
st.markdown(
    """
    <style>
    :root {
        --navy: #0F172A;
        --sidebar: #111D32;
        --panel: #1E293B;
        --panel-soft: #172338;
        --border: #334155;
        --text: #F8FAFC;
        --muted: #94A3B8;
        --teal: #06B6D4;
        --teal-dark: #155E75;
        --red: #EF4444;
        --green: #10B981;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background: var(--navy) !important;
        color: var(--text) !important;
        font-family: "Segoe UI", sans-serif;
    }
    .block-container {
        max-width: 1500px !important;
        width: 100% !important;
        padding: 2rem 3rem 3rem !important;
    }
    [data-testid="stHeader"] { background: rgba(15,23,42,.96) !important; }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
    /* Force the original left navigation panel to remain visible */
    section[data-testid="stSidebar"],
    [data-testid="stSidebar"] {
        display: block !important;
        visibility: visible !important;
        opacity: 1 !important;
        transform: translateX(0) !important;
        width: 260px !important;
        min-width: 260px !important;
        max-width: 260px !important;
        flex: 0 0 260px !important;
        background: var(--sidebar) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 260px !important;
        min-width: 260px !important;
        background: var(--sidebar) !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"],
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] [data-testid="stRadio"],
    [data-testid="stSidebar"] [data-testid="stToggle"] {
        visibility: visible !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] * { color: var(--text) !important; }
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: 14px; }
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: transparent !important; border: 0 !important; box-shadow: none !important;
        padding: 0 !important;
    }
    h1, h2, h3, h4, p, label, span, li { color: var(--text); }
    .hero {
        background: linear-gradient(110deg, #164E63 0%, #0E7490 100%);
        border: 1px solid #0891B2;
        border-radius: 16px;
        padding: 25px 30px;
        margin: 4px 0 26px 0;
        box-shadow: 0 8px 24px rgba(0,0,0,.16);
    }
    .hero h1 {
        color: #F8FAFC !important;
        font-size: clamp(1.65rem, 3vw, 2.35rem);
        font-weight: 800; margin: 0 0 8px 0;
    }
    .hero p { color: #E0F2FE !important; margin: 0; font-size: 1rem; }
    .panel, .metric-card {
        background: var(--panel) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px; padding: 18px 20px; margin-bottom: 14px;
        box-shadow: 0 5px 18px rgba(0,0,0,.10);
    }
    .metric-card { min-height: 98px; }
    .metric-label { color: var(--muted) !important; font-size: .82rem; margin-bottom: 5px; }
    .metric-value { color: #F8FAFC !important; font-size: 1.55rem; font-weight: 800; }
    .result-alert {
        background: #3B1B28 !important; border: 1px solid #EF4444 !important;
        border-radius: 13px; padding: 18px 20px; margin: 8px 0 18px 0;
    }
    .result-normal {
        background: #10352C !important; border: 1px solid #10B981 !important;
        border-radius: 13px; padding: 18px 20px; margin: 8px 0 18px 0;
    }
    .eyebrow { color: #FCA5A5 !important; font-size: .75rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 7px; }
    .normal-eyebrow { color: #6EE7B7 !important; }
    .predicted { color: #F8FAFC !important; font-size: 1.8rem; font-weight: 800; margin: 2px 0 0 0; }
    .muted, .small-note { color: var(--muted) !important; }
    .small-note { font-size: .86rem; line-height: 1.55; }
    .section-rule { border: 0; border-top: 1px solid var(--border); margin: 24px 0; }
    .stButton > button, .stDownloadButton > button {
        background: #B8323B !important; color: #FFFFFF !important;
        border: 1px solid #B8323B !important; border-radius: 9px !important;
        font-weight: 650 !important; padding: .65rem 1.1rem !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #922630 !important; border-color: #922630 !important; color: #FFFFFF !important;
    }
    [data-testid="stFileUploader"] {
        background: var(--panel) !important; border: 1px dashed var(--teal) !important;
        border-radius: 14px !important; padding: 14px !important;
    }
    [data-testid="stFileUploader"] section { background: #292A2B !important; border-radius: 10px; }
    [data-testid="stProgress"] > div { background: #334155 !important; }
    [data-testid="stProgress"] > div > div { background-color: var(--teal) !important; }
    [data-testid="stMetric"] {
        background: var(--panel) !important; border: 1px solid var(--border) !important;
        border-radius: 15px !important; padding: 18px !important;
        box-shadow: 0 5px 18px rgba(0,0,0,.10);
    }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; }
    [data-testid="stMetricValue"] { color: #F8FAFC !important; font-weight: 750 !important; }
    [data-testid="stImage"] img { border-radius: 12px !important; border: 1px solid var(--border); }
    [data-testid="stDataFrame"], [data-testid="stAlert"], [data-testid="stTable"] { border-radius: 13px; }
    [data-testid="stRadio"] [aria-checked="true"] { accent-color: #EF4444 !important; }
    [data-testid="stExpander"] { background: var(--panel) !important; border: 1px solid var(--border) !important; }
    hr { border-color: var(--border) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# MODEL CONFIGURATION AND LOADING
# -------------------------------------------------------------------

def read_config() -> dict[str, Any]:
    """Read model metadata written by the training notebook."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}. "
            "Run the model-training notebook's save-configuration section first."
        )
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_model_path(config: dict[str, Any]) -> Path:
    """Use the configured model path, then try known saved-model filenames."""
    configured = config.get("model_path")
    candidates: list[Path] = []

    if configured:
        configured_path = Path(str(configured))
        candidates.append(configured_path)
        if not configured_path.is_absolute():
            candidates.append(ROOT / configured_path)

        # Some notebook versions stored a path without the .keras extension.
        if configured_path.suffix == "":
            candidates.extend([
                configured_path.with_suffix(".keras"),
                configured_path.with_suffix(".h5"),
                ROOT / (str(configured_path) + ".keras"),
            ])

    candidates.extend([
        MODEL_DIR / "best_resnet50_model.keras",
        MODEL_DIR / "ResNet50_finetune.keras",
        MODEL_DIR / "ResNet50.keras",
        MODEL_DIR / "best_model.keras",
        MODEL_DIR / "best_resnet50_model.h5",
    ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    tried = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find the saved Keras model. Paths checked:\n" + tried
    )


@st.cache_resource(show_spinner="Loading saved NeuroScan AI model...")
def load_model(model_path_string: str):
    """Load an existing model; this function never trains a model."""
    if tf is None:
        raise ImportError("TensorFlow is not installed in this Colab runtime.")
    return tf.keras.models.load_model(model_path_string, compile=False)


def class_names_from_config(config: dict[str, Any]) -> list[str]:
    names = config.get("class_names", DEFAULT_CLASSES)
    if not isinstance(names, list) or len(names) != 4:
        return DEFAULT_CLASSES
    return [str(name).lower() for name in names]


def model_preprocessing_name(config: dict[str, Any]) -> str:
    value = config.get("preprocessing", "ResNet50")
    return str(value).lower()


# -------------------------------------------------------------------
# IMAGE PREPROCESSING AND PREDICTION
# -------------------------------------------------------------------

def preprocess_image(image: Image.Image, config: dict[str, Any]) -> np.ndarray:
    """
    Prepare an image using the preprocessing used by the training notebook.
    The current saved model is configured for ResNet50 preprocessing.
    """
    size = config.get("image_size", [224, 224])
    if isinstance(size, int):
        height = width = size
    else:
        height, width = int(size[0]), int(size[1])

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32)

    prep = model_preprocessing_name(config)
    if "resnet" in prep:
        if tf is None:
            raise ImportError("TensorFlow is required for ResNet50 preprocessing.")
        array = tf.keras.applications.resnet50.preprocess_input(array)
    elif "mobilenet" in prep:
        if tf is None:
            raise ImportError("TensorFlow is required for MobileNetV2 preprocessing.")
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    elif "efficientnet" in prep:
        # EfficientNet Keras applications include rescaling in the model.
        # The notebook's pipeline therefore passed float pixels in [0, 255].
        array = array
    elif "vgg" in prep:
        if tf is None:
            raise ImportError("TensorFlow is required for VGG16 preprocessing.")
        array = tf.keras.applications.vgg16.preprocess_input(array)
    else:
        # Custom CNN pipeline used 0–1 rescaling.
        array = array / 255.0

    return np.expand_dims(array, axis=0)


def predict_tumor(model, image: Image.Image, config: dict[str, Any]):
    """Return class probabilities and predicted class index."""
    batch = preprocess_image(image, config)
    predictions = np.asarray(model.predict(batch, verbose=0))[0].astype(float)
    predictions = np.clip(predictions, 0.0, None)

    if predictions.size != 4:
        raise ValueError(
            f"The model returned {predictions.size} outputs; expected 4 classes."
        )

    # If model outputs logits or values not summing to one, normalize safely.
    total = float(predictions.sum())
    if total <= 0:
        raise ValueError("The model returned invalid class probabilities.")
    probabilities = predictions / total
    predicted_index = int(np.argmax(probabilities))
    return probabilities, predicted_index


# -------------------------------------------------------------------
# GRAD-CAM
# -------------------------------------------------------------------

def _find_layer_recursive(model, layer_name: str):
    """Find a named layer, including inside nested Keras models."""
    try:
        return model.get_layer(layer_name), model
    except Exception:
        pass

    for layer in getattr(model, "layers", []):
        if isinstance(layer, tf.keras.Model):
            try:
                found, owner = _find_layer_recursive(layer, layer_name)
                return found, owner
            except Exception:
                continue
    raise ValueError(f"Grad-CAM layer '{layer_name}' was not found.")


def generate_gradcam(
    model,
    image: Image.Image,
    config: dict[str, Any],
    class_index: int,
):
    """
    Generate a genuine gradient-based Grad-CAM when the configured layer
    can be connected to the model output. Returns None when unsupported.
    """
    if tf is None:
        return None

    layer_name = config.get("last_conv_layer")
    if not layer_name:
        return None

    try:
        batch = preprocess_image(image, config)
        target_layer, owner_model = _find_layer_recursive(model, str(layer_name))

        # Standard case: target layer is directly part of the outer model.
        try:
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[target_layer.output, model.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(batch, training=False)
                score = predictions[:, class_index]
            grads = tape.gradient(score, conv_outputs)
        except Exception:
            # Nested-backbone case: calculate gradients through the nested model
            # and the outer classification head after that backbone.
            if owner_model is model:
                raise

            backbone = owner_model
            backbone_index = next(
                i for i, layer in enumerate(model.layers) if layer is backbone
            )
            feature_model = tf.keras.Model(
                inputs=backbone.inputs,
                outputs=[target_layer.output, backbone.output],
            )

            with tf.GradientTape() as tape:
                conv_outputs, features = feature_model(batch, training=False)
                x = features
                for outer_layer in model.layers[backbone_index + 1:]:
                    x = outer_layer(x, training=False)
                predictions = x
                score = predictions[:, class_index]
            grads = tape.gradient(score, conv_outputs)

        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_value = tf.reduce_max(heatmap)
        heatmap = heatmap / (max_value + tf.keras.backend.epsilon())
        heatmap = heatmap.numpy()

        original = ImageOps.exif_transpose(image).convert("RGB")
        target_size = original.size
        heatmap_img = Image.fromarray(
            np.uint8(np.clip(heatmap, 0, 1) * 255)
        ).resize(target_size, Image.Resampling.BILINEAR)

        heat = np.asarray(heatmap_img, dtype=np.uint8)
        if cv2 is not None:
            colored = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        else:
            # Simple RGB heatmap fallback if OpenCV is unavailable.
            colored = np.stack([heat, np.zeros_like(heat), 255 - heat], axis=-1)

        base = np.asarray(original, dtype=np.float32)
        overlay = np.clip(0.58 * base + 0.42 * colored.astype(np.float32), 0, 255)
        return Image.fromarray(overlay.astype(np.uint8))

    except Exception as exc:
        st.session_state["gradcam_error"] = str(exc)
        return None


# -------------------------------------------------------------------
# EXPERIMENTAL OPENCV PREVIEW
# -------------------------------------------------------------------

def opencv_preview(image: Image.Image) -> Image.Image | None:
    """Create a simple threshold/contour preview; not tumor segmentation."""
    if cv2 is None:
        return None

    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, threshold = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    preview = rgb.copy()
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(preview, [largest], -1, (6, 182, 212), 2)
    return Image.fromarray(preview)


# -------------------------------------------------------------------
# HISTORY AND PDF EXPORT
# -------------------------------------------------------------------

def save_history(filename: str, class_name: str, confidence: float,
                 probabilities: dict[str, float], model_name: str):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": filename,
        "prediction": class_name,
        "confidence": round(confidence * 100, 2),
        "model": model_name,
    }
    for label, value in probabilities.items():
        row[f"{label}_probability"] = round(value * 100, 2)

    if pd is not None:
        frame = pd.DataFrame([row])
        if HISTORY_PATH.exists():
            frame.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
        else:
            frame.to_csv(HISTORY_PATH, index=False)
    else:
        import csv
        exists = HISTORY_PATH.exists()
        with HISTORY_PATH.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row.keys()))
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def create_pdf_report(
    filename: str,
    prediction: str,
    confidence: float,
    probability_map: dict[str, float],
    model_name: str,
    image: Image.Image,
) -> bytes | None:
    if not REPORTLAB_AVAILABLE:
        return None

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NTitle", parent=styles["Title"], textColor=colors.HexColor("#0F172A")
    )
    body_style = ParagraphStyle(
        "NBody", parent=styles["BodyText"], leading=16
    )

    story = [
        Paragraph("NeuroScan AI — Brain MRI Classification Report", title_style),
        Spacer(1, 6 * mm),
        Paragraph(f"<b>Image:</b> {filename}", body_style),
        Paragraph(f"<b>Predicted class:</b> {prediction}", body_style),
        Paragraph(f"<b>Model:</b> {model_name}", body_style),
        Paragraph(f"<b>Model confidence:</b> {confidence * 100:.2f}%", body_style),
        Spacer(1, 5 * mm),
    ]

    rows = [["Class", "Probability"]]
    rows.extend([[name, f"{value * 100:.2f}%"]
                 for name, value in probability_map.items()])
    table = Table(rows, colWidths=[85 * mm, 55 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F1F5F9")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([table, Spacer(1, 7 * mm)])

    image_buffer = io.BytesIO()
    image.convert("RGB").save(image_buffer, format="PNG")
    image_buffer.seek(0)
    story.append(PDFImage(image_buffer, width=95 * mm, height=95 * mm))
    story.extend([
        Spacer(1, 7 * mm),
        Paragraph(
            "<b>Important disclaimer:</b> This is an educational research "
            "prototype, not a medical diagnostic tool. Model confidence is "
            "not diagnostic certainty. Do not use this report for treatment "
            "decisions. Consult a qualified healthcare professional.",
            body_style,
        ),
    ])
    doc.build(story)
    return buffer.getvalue()


# -------------------------------------------------------------------
# DISPLAY HELPERS
# -------------------------------------------------------------------

def readable_class(name: str) -> str:
    return DISPLAY_NAMES.get(name.lower(), name.replace("_", " ").title())


def fit_image_canvas(image: Image.Image, size=(512, 512)) -> Image.Image:
    """Put images on the same square canvas without stretching them."""
    fitted = ImageOps.contain(image.convert("RGB"), size)
    canvas = Image.new("RGB", size, (15, 23, 42))
    x = (size[0] - fitted.width) // 2
    y = (size[1] - fitted.height) // 2
    canvas.paste(fitted, (x, y))
    return canvas


def show_probability_bars(probabilities: dict[str, float]):
    """Display accurate bars: 0% must remain empty, 100% fully filled."""
    st.markdown("### Class Probability Distribution")
    for label, value in probabilities.items():
        percentage = float(np.clip(value, 0.0, 1.0))
        left, right = st.columns([5, 1])
        with left:
            st.markdown(f"**{label}**")
        with right:
            st.markdown(
                f"<div style='text-align:right;color:#94A3B8'>"
                f"{percentage * 100:.2f}%</div>",
                unsafe_allow_html=True,
            )
        # Streamlit progress expects a number in [0, 1].
        st.progress(percentage)


def render_hero():
    st.markdown(
        """
        <div class="hero">
          <h1>🧠 NeuroScan AI: Brain Tumor Detection System</h1>
          <p>Deep Learning-Based Brain MRI Classification | CNN and Transfer Learning</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(config: dict[str, Any], model_loaded: bool):
    """Restore the original charcoal sidebar navigation."""
    with st.sidebar:
        st.markdown("## 🧠 NeuroScan AI")
        st.caption("BRAIN MRI INTELLIGENCE")
        st.markdown("---")
        page = st.radio(
            "Navigation",
            ["Dashboard", "MRI Analysis", "Model Information", "Prediction History"],
            key="neuroscan_sidebar_navigation",
        )
        st.markdown("---")
        st.markdown("### Model Details")
        if model_loaded:
            st.success("Model loaded successfully")
        else:
            st.error("Model not loaded")
        st.caption(str(config.get("selected_model", "ResNet50")))
        accuracy = config.get("test_accuracy")
        if accuracy is not None:
            st.metric("Test Accuracy", f"{float(accuracy) * 100:.2f}%")
        st.markdown("---")
        gradcam_on = st.toggle("Grad-CAM Heatmap Overlay", value=True, key="neuroscan_gradcam_toggle")
        st.markdown("---")
        st.caption("Academic research prototype only. Not intended for medical diagnosis.")
    return page, gradcam_on


# -------------------------------------------------------------------
# MAIN APP
# -------------------------------------------------------------------

def main():
    render_hero()

    try:
        config = read_config()
        model_path = resolve_model_path(config)
        model = load_model(str(model_path))
        model_loaded = True
        classes = class_names_from_config(config)
        model_name = str(config.get("selected_model", model_path.stem))
        test_accuracy = config.get("test_accuracy")
        model_error = None
    except Exception as exc:
        config = {}
        model = None
        model_loaded = False
        classes = DEFAULT_CLASSES
        model_name = "Unavailable"
        test_accuracy = None
        model_error = str(exc)

    page, gradcam_enabled = render_sidebar(config, model_loaded)

    if page == "Dashboard":
        st.markdown("## Project Dashboard")
        a, b, c = st.columns(3)
        with a:
            st.markdown(
                '<div class="metric-card"><div class="metric-label">'
                'MRI Categories</div><div class="metric-value">4</div></div>',
                unsafe_allow_html=True,
            )
        with b:
            st.markdown(
                '<div class="metric-card"><div class="metric-label">'
                'Model Architecture</div><div class="metric-value">ResNet50</div></div>',
                unsafe_allow_html=True,
            )
        with c:
            value = f"{float(test_accuracy) * 100:.2f}%" if test_accuracy is not None else "—"
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">'
                f'Test Accuracy</div><div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        left, right = st.columns(2)
        with left:
            st.markdown(
                '<div class="panel"><h3>MRI Classification</h3>'
                '<p>Upload a brain MRI scan to classify it using the saved '
                'deep learning model.</p></div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                '<div class="panel"><h3>AI Visualization</h3>'
                '<p>View class probabilities and an optional Grad-CAM '
                'attention visualization.</p></div>',
                unsafe_allow_html=True,
            )
        st.markdown("## Supported Classification Categories")
        cols = st.columns(4)
        for col, name in zip(cols, ["Glioma", "Meningioma", "No Tumor", "Pituitary Tumor"]):
            with col:
                st.markdown(
                    f'<div class="panel"><b style="color:#22D3EE">{name}</b></div>',
                    unsafe_allow_html=True,
                )
        if not model_loaded:
            st.error(f"Saved model could not be loaded: {model_error}")

    elif page == "MRI Analysis":
        st.markdown("## MRI Classification Workspace")
        st.info(
            "Upload a brain MRI image (JPG, JPEG or PNG). This model was trained "
            "on MRI images; CT scans and other image types are outside its intended input."
        )
        uploaded = st.file_uploader(
            "Upload Brain MRI Scan",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
        )

        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image = ImageOps.exif_transpose(image).convert("RGB")
                st.markdown("---")
                # Calculate the prediction before rendering Grad-CAM so the heatmap
                # always targets this uploaded image's predicted class.
                probs, pred_idx = (None, None)
                if model_loaded:
                    with st.spinner("Analyzing MRI image..."):
                        probs, pred_idx = predict_tumor(model, image, config)
                    st.session_state["predicted_index"] = pred_idx

                left, right = st.columns([1.08, 0.92], gap="large")

                with left:
                    st.markdown("### MRI Image Visualization")
                    st.caption("Original MRI Scan")
                    st.image(
                        fit_image_canvas(image),
                        use_container_width=True,
                    )

                    if gradcam_enabled:
                        st.markdown("### AI Attention / Grad-CAM Heatmap")
                        if model_loaded:
                            with st.spinner("Generating Grad-CAM..."):
                                overlay = generate_gradcam(
                                    model, image, config,
                                    int(pred_idx if pred_idx is not None else 0),
                                )
                            if overlay is not None:
                                st.image(
                                    fit_image_canvas(overlay),
                                    use_container_width=True,
                                )
                                st.caption(
                                    "Gradient-based attention visualization. "
                                    "Highlighted areas show regions influencing "
                                    "the model output; they are not validated tumor "
                                    "boundaries or tumor localization."
                                )
                            else:
                                st.warning(
                                    "Genuine Grad-CAM could not be generated for "
                                    "this model/layer. No synthetic heatmap is shown."
                                )
                                if st.session_state.get("gradcam_error"):
                                    with st.expander("Grad-CAM technical details"):
                                        st.code(st.session_state["gradcam_error"])
                        else:
                            st.warning("Grad-CAM is unavailable because the model did not load.")

                    with st.expander("Experimental OpenCV preview"):
                        preview = opencv_preview(image)
                        if preview is not None:
                            st.image(fit_image_canvas(preview), use_container_width=True)
                        else:
                            st.info("OpenCV is not installed in this runtime.")
                        st.caption(
                            "This is a basic threshold/contour visualization only. "
                            "It is not tumor segmentation or a medical measurement."
                        )

                with right:
                    st.markdown("### Classification Report")
                    if not model_loaded:
                        st.error(
                            "The saved model is unavailable. Check the model file "
                            "and model_config.json in Google Drive."
                        )
                    else:
                        # If class order in the config differs from the standard order,
                        # map the predicted index to its actual class name.
                        predicted_key = classes[pred_idx]
                        predicted_label = readable_class(predicted_key)
                        confidence = float(probs[pred_idx])
                        probability_map = {
                            readable_class(name): float(probs[i])
                            for i, name in enumerate(classes)
                        }

                        is_no_tumor = predicted_key == "notumor"
                        banner_class = "result-normal" if is_no_tumor else "result-alert"
                        eyebrow_class = "eyebrow normal-eyebrow" if is_no_tumor else "eyebrow"
                        banner_title = "NO TUMOR CLASS PREDICTED" if is_no_tumor else "TUMOR CLASS PREDICTED"
                        st.markdown(
                            f'<div class="{banner_class}">'
                            f'<div class="{eyebrow_class}">{banner_title}</div>'
                            f'<div style="font-size:1.45rem;font-weight:800;color:#F8FAFC">'
                            f'{predicted_label}</div></div>',
                            unsafe_allow_html=True,
                        )

                        st.markdown("### Predicted Class")
                        st.markdown(
                            f'<div class="predicted">{predicted_label}</div>',
                            unsafe_allow_html=True,
                        )
                        m1, m2 = st.columns(2)
                        with m1:
                            st.metric("Model Confidence", f"{confidence * 100:.2f}%")
                        with m2:
                            st.metric("Analysis Mode", "AI MODEL")

                        st.markdown(
                            '<p class="small-note">Model confidence is a prediction '
                            'score, not diagnostic certainty. It does not confirm or '
                            'rule out a medical condition.</p>',
                            unsafe_allow_html=True,
                        )
                        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

                        show_probability_bars(probability_map)

                        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
                        st.markdown("### Clinical Information")
                        descriptions = {
                            "glioma": "The model assigned this image to the glioma class. Gliomas are a group of tumors that arise from glial cells in the brain or spinal cord.",
                            "meningioma": "The model assigned this image to the meningioma class. Meningiomas arise from the membranes surrounding the brain and spinal cord.",
                            "pituitary": "The model assigned this image to the pituitary tumor class. These tumors develop in or around the pituitary gland.",
                            "notumor": "The model assigned this image to the no-tumor class. This classification does not rule out disease or replace a radiologist's review.",
                        }
                        st.markdown(
                            f'<div class="panel">{descriptions.get(predicted_key, "Model classification result.")}</div>',
                            unsafe_allow_html=True,
                        )
                        st.markdown("### Recommended Next Steps")
                        st.markdown(
                            '<div class="panel">Have MRI findings reviewed by a qualified '
                            'radiologist or healthcare professional. Do not make medical '
                            'decisions based on this prototype or its confidence score.</div>',
                            unsafe_allow_html=True,
                        )

                        try:
                            save_history(
                                uploaded.name, predicted_label, confidence,
                                probability_map, model_name,
                            )
                        except Exception as exc:
                            st.warning(f"Could not save prediction history: {exc}")

                        st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
                        st.markdown("### Export Report")
                        if REPORTLAB_AVAILABLE:
                            pdf_bytes = create_pdf_report(
                                uploaded.name, predicted_label, confidence,
                                probability_map, model_name, image,
                            )
                            if pdf_bytes:
                                st.download_button(
                                    "Generate PDF Report",
                                    data=pdf_bytes,
                                    file_name=f"NeuroScan_Report_{datetime.now():%Y%m%d_%H%M%S}.pdf",
                                    mime="application/pdf",
                                )
                        else:
                            st.info("Install reportlab to enable PDF export.")

            except Exception as exc:
                st.error(f"Could not analyze this image: {exc}")
        else:
            st.markdown(
                '<div class="panel"><h3>Ready for MRI Analysis</h3>'
                '<p class="muted">Upload an MRI image above to view the original '
                'scan, model prediction, class probabilities and optional Grad-CAM.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

    elif page == "Model Information":
        st.markdown("## Model Information")
        if not model_loaded:
            st.error(f"Model is not available: {model_error}")
        else:
            rows = [
                ("Selected model", model_name),
                ("Model file", str(model_path)),
                ("Input image size", str(config.get("image_size", [224, 224]))),
                ("Preprocessing", str(config.get("preprocessing", "Not specified"))),
                ("Grad-CAM layer", str(config.get("last_conv_layer", "Not specified"))),
                ("Class labels", ", ".join(classes)),
                (
                    "Test accuracy",
                    f"{float(test_accuracy) * 100:.2f}%" if test_accuracy is not None else "Not recorded",
                ),
            ]
            st.table([{"Parameter": k, "Value": v} for k, v in rows])

        st.markdown("## Project Components")
        st.markdown(
            """
            - Brain MRI image preprocessing and four-class classification
            - Saved ResNet50 fine-tuned model integration
            - Class probability visualization
            - Grad-CAM attention visualization, when supported by the model
            - Experimental OpenCV threshold and contour preview
            - Prediction history and PDF report export
            """
        )

    elif page == "Prediction History":
        st.markdown("## Prediction History")
        if HISTORY_PATH.exists():
            if pd is not None:
                try:
                    history = pd.read_csv(HISTORY_PATH, engine="python", on_bad_lines="skip")
                    if history.empty:
                        st.info("The history file has no readable prediction rows yet.")
                    else:
                        st.dataframe(history, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download history CSV",
                        data=HISTORY_PATH.read_bytes(),
                        file_name="neuroscan_prediction_history.csv",
                        mime="text/csv",
                    )
                    st.caption("Unreadable malformed rows, if any, are skipped for display; the original CSV is not changed.")
                except Exception as exc:
                    st.error(f"Could not read prediction history: {exc}")
                    st.info("You can still use MRI Analysis. The history file may need to be backed up and repaired.")
            else:
                st.code(HISTORY_PATH.read_text(encoding="utf-8"))
        else:
            st.info("No predictions have been saved in this session yet.")

    st.markdown("---")
    st.markdown(
        '<div class="panel" style="text-align:center">'
        '<span class="small-note"><b>NeuroScan AI</b> | Academic research prototype. '
        'Not a medical diagnostic tool. Model predictions, confidence values and '
        'visualizations must not be used for diagnosis or treatment decisions. '
        'Always consult qualified healthcare professionals.</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
