import csv
import hashlib
from collections import Counter
from datetime import datetime
from html import escape
from io import BytesIO, StringIO

import streamlit as st
from PIL import Image

from auth import show_auth_page
from database import (
    delete_analysis,
    get_user_analyses,
    initialize_database,
    save_analysis,
)
from disease_guidance import DISEASE_GUIDANCE
from gradcam import (
    analyze_leaf_with_gradcam,
    blend_gradcam_overlay,
    format_prediction_label,
)
from pdf_report import generate_pdf_report


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="LEAFCARE-AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()


# =====================================================
# SESSION STATE
# =====================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None

if "last_camera_hash" not in st.session_state:
    st.session_state.last_camera_hash = None


# =====================================================
# DARK THEME CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at top left, #123526 0%, transparent 35%),
        radial-gradient(circle at bottom right, #102d29 0%, transparent 35%),
        linear-gradient(135deg, #020806, #06130e, #020806);
    color: #eafff2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #00ff99 !important;
    font-weight: 900 !important;
}

h2, h3 {
    color: #00ff99 !important;
}

p, label, li {
    color: #d1eadb;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #03150d,
        #061e14,
        #020b07
    );
    border-right: 1px solid #00ff8850;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #00b86b, #00d9a0);
    color: #001b10;
    border: none;
    border-radius: 12px;
    font-weight: 800;
    padding: 12px 25px;
    transition: 0.3s;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #00ff88, #00e5ff);
    color: #00150c;
    box-shadow: 0 0 20px #00ff8870;
    transform: translateY(-2px);
}

.stTextInput input,
.stPasswordInput input,
.stTextArea textarea {
    background-color: #0b2117 !important;
    color: white !important;
    border: 1px solid #00ff8850 !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    background: #092016;
    border: 1px dashed #00ff88;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #092318;
    border: 1px solid #00ff8840;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: #00ff99;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(10, 40, 27, 0.75);
    border: 1px solid #00ff8850;
    border-radius: 18px;
    padding: 15px;
    box-shadow: 0 0 18px #00ff8815;
}

hr {
    border-color: #00ff8840;
}

.footer {
    text-align: center;
    color: #8eb9a0;
    font-size: 13px;
    padding: 25px;
    margin-top: 40px;
    border-top: 1px solid #00ff8830;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_crop_details(prediction):

    prediction = str(prediction)

    if "Tomato" in prediction:
        return "🍅", "Tomato"

    elif "Potato" in prediction:
        return "🥔", "Potato"

    elif "Pepper" in prediction:
        return "🌶️", "Pepper"

    return "🌿", "Plant"


def format_confidence(confidence):

    try:
        confidence = float(confidence)

        if confidence <= 1:
            confidence *= 100

        return confidence

    except (ValueError, TypeError):
        return 0.0


def build_history_csv(records):
    """Serialize analysis history records into UTF-8 CSV text."""
    output = StringIO()
    fieldnames = [
        "id",
        "filename",
        "prediction",
        "confidence_pct",
        "severity",
        "source",
        "analysis_date",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow({
            "id": rec.get("id", ""),
            "filename": rec.get("filename", ""),
            "prediction": rec.get("prediction", ""),
            "confidence_pct": f"{format_confidence(rec.get('confidence', 0)):.2f}",
            "severity": rec.get("severity", "N/A"),
            "source": rec.get("source", "Image Upload"),
            "analysis_date": rec.get("analysis_date", ""),
        })
    return output.getvalue()


def run_leaf_analysis(image, filename, source_label):
    """Run real-world enhancement, Grad-CAM disease analysis, DB save, and session update."""
    result = analyze_leaf_with_gradcam(
        image=image,
        auto_focus_leaf=True,
        use_tta=True,
        normalize_lighting=True,
    )

    analysis_date = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    severity_level = result["severity"]["level"]

    save_analysis(
        username=st.session_state.username,
        filename=filename,
        prediction=result["prediction"],
        confidence=result["confidence"],
        analysis_date=analysis_date,
        source=source_label,
        severity=severity_level,
    )

    st.session_state.prediction_data = {
        "raw_prediction": result["raw_prediction"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "top_predictions": result["top_predictions"],
        "quality": result["quality"],
        "was_cropped": result["was_cropped"],
        "original_image": result["model_input_image"],
        "gradcam_overlay": result["gradcam_overlay"],
        "gradcam_heatmap": result["gradcam_heatmap"],
        "cam_metrics": result["cam_metrics"],
        "severity": result["severity"],
        "health_score": result["health_score"],
        "action_plan": result["action_plan"],
        "reliability": result["reliability"],
        "filename": filename,
        "source": source_label,
        "analysis_date": analysis_date,
        "guidance": result["guidance"],
    }


def display_guidance(guidance):

    if not guidance:
        st.info("No additional disease guidance is available.")
        return

    st.subheader("🌱 Plant Care Guidance")

    if guidance.get("name"):
        st.markdown(f"### {guidance['name']}")

    if guidance.get("symptoms"):
        st.markdown("#### 🔍 Symptoms")
        st.write(guidance["symptoms"])

    if guidance.get("causes"):
        st.markdown("#### 🦠 Possible Causes")
        st.write(guidance["causes"])

    if guidance.get("precautions"):
        st.markdown("#### ⚠️ Precautions")

        for item in guidance["precautions"]:
            st.markdown(f"- {item}")

    if guidance.get("prevention"):
        st.markdown("#### 🛡️ Prevention")

        for item in guidance["prevention"]:
            st.markdown(f"- {item}")

    if guidance.get("organic"):
        st.markdown("#### 🌿 Organic Care")

        for item in guidance["organic"]:
            st.markdown(f"- {item}")

    if guidance.get("treatment"):
        st.markdown("#### 💊 Treatment Suggestions")
        st.write(guidance["treatment"])


# =====================================================
# AUTHENTICATION
# =====================================================

if not st.session_state.authenticated:

    show_auth_page()
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🌿 LEAFCARE-AI")

    st.caption("Explainable Plant Health System")

    st.divider()

    st.write(
        f"👤 Welcome, {escape(str(st.session_state.username))}"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Disease Detection",
            "Prediction History",
            "Disease Library",
            "About Project"
        ]
    )

    st.divider()

    if st.button("🚪 Logout", use_container_width=True):

        st.session_state.authenticated = False
        st.session_state.username = ""
        st.session_state.prediction_data = None
        st.session_state.last_camera_hash = None

        st.rerun()


# =====================================================
# MAIN HEADING
# =====================================================

st.title("🌿 LEAFCARE-AI")

st.markdown(
    "<p style='text-align:center;color:#9ac9ad;'>"
    "Real-World Plant Problem Detection with Laptop Camera & Grad-CAM"
    "</p>",
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# HOME PAGE (DASHBOARD)
# =====================================================

if page == "Home":

    st.header("🌱 Plant Health Dashboard")

    records = get_user_analyses(st.session_state.username)
    total_scans = len(records)
    healthy_count = sum(
        1 for rec in records if "healthy" in str(rec.get("prediction", "")).lower()
    )
    diseased_count = total_scans - healthy_count
    avg_conf = (
        sum(format_confidence(rec.get("confidence", 0)) for rec in records) / total_scans
        if total_scans > 0
        else 0.0
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("🔍 Total Scans", total_scans)
    with m2:
        st.metric("🟢 Healthy Leaves", healthy_count)
    with m3:
        st.metric("🟠 Issues Detected", diseased_count)
    with m4:
        st.metric("🎯 Avg Confidence", f"{avg_conf:.1f}%")

    if records:
        st.subheader("📊 Your Recent Detection Breakdown")
        counts = Counter(rec.get("prediction", "Unknown") for rec in records)
        chart_data = {
            "Condition": list(counts.keys()),
            "Scans": list(counts.values()),
        }
        st.bar_chart(chart_data, x="Condition", y="Scans")

    with st.container(border=True):

        st.write(
            "LEAFCARE-AI combines live laptop camera capture, automatic real-world "
            "lighting & leaf framing correction, Grad-CAM visual heatmaps, leaf health "
            "scoring, and 24-hour field action plans for tomato, potato, and pepper crops."
        )

    st.subheader("✨ Real-World Features")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):
            st.subheader("📷 Live Laptop Camera + Auto Enhancement")
            st.write(
                "Capture leaves directly from your laptop camera with automatic "
                "white-balance correction, leaf isolation, and blur/light checks."
            )

        with st.container(border=True):
            st.subheader("🔥 Interactive Grad-CAM Heatmaps")
            st.write(
                "Visualize exact regions driving each AI decision and adjust "
                "heatmap opacity smoothly to inspect leaf symptoms."
            )

    with col2:

        with st.container(border=True):
            st.subheader("🩺 Health Score, Severity & 24h Action Plan")
            st.write(
                "Get a 0–100 Leaf Health Score, spread risk rating, Mild/Moderate/Severe "
                "triage, and immediate next-step care actions."
            )

        with st.container(border=True):
            st.subheader("📚 Disease Library & CSV/PDF Reports")
            st.write(
                "Browse all 15 supported conditions, export scan history to CSV, "
                "or download clean PDF inspection reports."
            )

    st.info(
        "Select **Disease Detection** from the sidebar to scan a leaf with your laptop camera."
    )


# =====================================================
# DISEASE DETECTION PAGE
# =====================================================

elif page == "Disease Detection":

    st.header("🔬 Leaf Disease Detection")

    input_method = st.radio(
        "Choose Input Source",
        ["📷 Laptop Camera", "📁 Upload Leaf Image"],
        horizontal=True
    )

    # -------------------------------------------------
    # OPTION 1: REAL LAPTOP CAMERA
    # -------------------------------------------------

    if input_method == "📷 Laptop Camera":

        camera_file = st.camera_input(
            "Take a picture of the plant leaf"
        )

        if camera_file is not None:

            camera_bytes = camera_file.getvalue()
            camera_hash = hashlib.md5(camera_bytes).hexdigest()
            image = Image.open(BytesIO(camera_bytes)).convert("RGB")

            if st.session_state.last_camera_hash != camera_hash:

                with st.spinner("Analysing leaf photo with Grad-CAM..."):

                    try:
                        capture_name = (
                            f"camera_capture_"
                            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        )
                        run_leaf_analysis(
                            image=image,
                            filename=capture_name,
                            source_label="Laptop Camera",
                        )
                        st.session_state.last_camera_hash = camera_hash
                        st.success("Camera leaf analysis completed!")

                    except Exception as error:
                        st.error(f"Unable to analyse the camera photo: {error}")

    # -------------------------------------------------
    # OPTION 2: FILE UPLOAD
    # -------------------------------------------------

    else:

        uploaded_file = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.subheader("🖼️ Uploaded Leaf Image")

            st.image(
                image,
                caption="Original Uploaded Image",
                use_container_width=True
            )

            if st.button(
                "🔍 Analyse Leaf Image",
                use_container_width=True
            ):

                with st.spinner("Analysing leaf image with Grad-CAM..."):

                    try:
                        run_leaf_analysis(
                            image=image,
                            filename=uploaded_file.name,
                            source_label="Image Upload",
                        )
                        st.success("Leaf analysis completed!")

                    except Exception as error:
                        st.error(f"Unable to analyse the image: {error}")

    # =================================================
    # DISPLAY RESULTS
    # =================================================

    if st.session_state.prediction_data is not None:

        data = st.session_state.prediction_data

        prediction = data["prediction"]
        confidence = data["confidence"]
        cam_metrics = data.get("cam_metrics", {})
        quality = data.get("quality", {})
        severity = data.get("severity", {})
        health_score = data.get("health_score", 0)
        action_plan = data.get("action_plan", {})
        reliability = data.get("reliability", {})
        top_predictions = data.get("top_predictions", [])

        crop_icon, crop_name = get_crop_details(prediction)

        st.divider()

        header_col, clear_col = st.columns([4, 1])

        with header_col:
            st.header("📊 Analysis Results")
            focus_mode = "Auto-Focused Leaf" if data.get("was_cropped") else "Full Frame"
            st.caption(
                f"Source: {data.get('source', 'Image')} ({focus_mode}) | "
                f"File: {data['filename']} | "
                f"Date: {data['analysis_date']}"
            )

        with clear_col:
            if st.button("🗑️ Clear Result", use_container_width=True):
                st.session_state.prediction_data = None
                st.session_state.last_camera_hash = None
                st.rerun()

        # Real-world quality warnings
        for q_warn in quality.get("warnings", []):
            st.warning(f"📷 Real-world photo check: {q_warn}")

        # =============================================
        # PREDICTION, HEALTH SCORE, SEVERITY & GRAD-CAM
        # =============================================

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            with st.container(border=True):
                st.subheader("🧠 Prediction")
                st.markdown(f"### {crop_icon} {prediction}")
                st.metric("Confidence", f"{confidence:.2f}%")

        with col2:
            with st.container(border=True):
                st.subheader("💚 Health Score")
                st.metric("Score", f"{health_score} / 100")
                st.write(f"Trust: {reliability.get('level', 'Moderate')}")

        with col3:
            with st.container(border=True):
                st.subheader("🩺 Severity & Risk")
                st.metric("Severity", severity.get("badge", "N/A"))
                st.write(f"Spread Risk: {action_plan.get('spread_risk', 'Low')}")

        with col4:
            with st.container(border=True):
                st.subheader("🔥 Grad-CAM")
                st.metric(
                    "High-Attention Area",
                    f"{cam_metrics.get('high_attention_pct', 0.0):.1f}%"
                )
                st.write(
                    f"Photo: {quality.get('status', 'Good')} | "
                    f"Leaf: {quality.get('plant_ratio', 0.0):.0f}%"
                )

        if reliability.get("note"):
            st.info(f"ℹ️ **Assessment:** {reliability['note']}")

        # =============================================
        # REAL-WORLD 24-HOUR ACTION PLAN
        # =============================================

        if action_plan:
            with st.container(border=True):
                st.subheader(f"🚜 Recommended Action: {action_plan.get('headline', 'Next Steps')}")
                for step in action_plan.get("steps", []):
                    st.markdown(f"- {step}")

        # =============================================
        # TOP-3 PREDICTION PROBABILITIES
        # =============================================

        if top_predictions:
            st.subheader("📈 Top Model Predictions")
            for rank, (cls_label, prob) in enumerate(top_predictions, start=1):
                st.write(f"**{rank}. {cls_label}** — {prob:.2f}%")
                st.progress(min(1.0, max(0.0, prob / 100.0)))

        # =============================================
        # INTERACTIVE GRAD-CAM VISUAL COMPARISON
        # =============================================

        st.subheader("🔥 Grad-CAM Visual Explanation")

        overlay_alpha = st.slider(
            "Adjust Grad-CAM Overlay Opacity",
            min_value=0.10,
            max_value=0.85,
            value=0.42,
            step=0.05,
        )

        dynamic_overlay = blend_gradcam_overlay(
            data["original_image"],
            data["gradcam_heatmap"],
            alpha=overlay_alpha,
        )

        image_col1, image_col2, image_col3 = st.columns(3)

        with image_col1:
            st.image(
                data["original_image"],
                caption="Focused Leaf Image",
                use_container_width=True
            )

        with image_col2:
            st.image(
                dynamic_overlay,
                caption=f"Grad-CAM Overlay ({int(overlay_alpha * 100)}% opacity)",
                use_container_width=True
            )

        with image_col3:
            st.image(
                data["gradcam_heatmap"],
                caption="Pure Grad-CAM Heatmap",
                use_container_width=True
            )

        st.markdown("""
        **Grad-CAM Heatmap Guide**

        - 🔴 **Red / Orange** – Strongest AI focus (regions driving the disease or healthy decision).
        - 🟡 **Yellow / Green** – Moderate model attention around leaf texture and edges.
        - 🔵 **Blue** – Low attention / background areas ignored by the classifier.
        """)

        st.caption(
            "Grad-CAM visualizes the internal convolutional activation gradients of LeafCareCNN "
            "for the top predicted class. Lighting, camera angle, and background can still influence results."
        )

        # =============================================
        # PLANT CARE GUIDANCE
        # =============================================

        display_guidance(data["guidance"])

        st.divider()

        # =============================================
        # PDF REPORT DOWNLOAD
        # =============================================

        st.subheader("📄 Download PDF Report")

        try:

            pdf_bytes = generate_pdf_report(
                leaf_image=data["original_image"],
                filename=data["filename"],
                prediction=data["prediction"],
                confidence=data["confidence"],
                analysis_date=data["analysis_date"],
                guidance=data["guidance"],
                annotated_image=dynamic_overlay,
                high_attention_pct=cam_metrics.get("high_attention_pct", 0.0),
                source=data.get("source"),
                severity=severity.get("level"),
                reliability=reliability.get("level"),
                health_score=health_score,
                spread_risk=action_plan.get("spread_risk"),
            )

            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name="LEAFCARE_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Unable to generate the PDF report: {error}"
            )


# =====================================================
# PREDICTION HISTORY PAGE
# =====================================================

elif page == "Prediction History":

    st.header("📊 Prediction History")

    try:

        records = get_user_analyses(st.session_state.username)

        if records:

            top_bar1, top_bar2 = st.columns([3, 1])
            with top_bar1:
                st.success(f"Total saved analyses: {len(records)}")
            with top_bar2:
                csv_text = build_history_csv(records)
                st.download_button(
                    "⬇️ Export CSV",
                    data=csv_text,
                    file_name="LEAFCARE_AI_History.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            for record in records:

                rec_id = record.get("id")
                filename = record.get("filename", "Unknown")
                prediction = record.get("prediction", "Unknown")
                confidence = format_confidence(record.get("confidence", 0))
                analysis_date = record.get("analysis_date", "Unknown")
                source = record.get("source", "Image Upload")
                severity = record.get("severity", "N/A")

                crop_icon, crop_name = get_crop_details(prediction)

                with st.expander(
                    f"{crop_icon} {crop_name} | {prediction} ({confidence:.1f}%) — {analysis_date}"
                ):

                    info_col, action_col = st.columns([4, 1])
                    with info_col:
                        st.write(f"**Image:** {filename}")
                        st.write(f"**Prediction:** {prediction}")
                        st.write(f"**Confidence:** {confidence:.2f}%")
                        st.write(f"**Severity:** {severity} | **Source:** {source}")
                        st.write(f"**Date:** {analysis_date}")

                    with action_col:
                        if rec_id is not None and st.button(
                            "🗑️ Delete",
                            key=f"del_{rec_id}",
                            use_container_width=True,
                        ):
                            if delete_analysis(rec_id, st.session_state.username):
                                st.rerun()

        else:

            st.info(
                "No analysis history is available yet. "
                "Capture or upload a leaf image to create your first record."
            )

    except Exception as error:

        st.error(
            f"Unable to load prediction history: {error}"
        )


# =====================================================
# DISEASE LIBRARY PAGE
# =====================================================

elif page == "Disease Library":

    st.header("📚 Crop Disease & Care Library")
    st.write(
        "Browse symptoms, causes, precautions, organic care, and prevention tips "
        "for all 15 supported leaf conditions."
    )

    lib_crop = st.selectbox(
        "Crop Category",
        ["All Crops", "🍅 Tomato", "🥔 Potato", "🌶️ Pepper"],
    )

    matched = []
    for raw_key, info in DISEASE_GUIDANCE.items():
        display_title = info.get("name", format_prediction_label(raw_key))
        crop_icon, crop_name = get_crop_details(raw_key)

        if lib_crop != "All Crops" and crop_name not in lib_crop:
            continue

        matched.append((crop_icon, display_title, info))

    st.caption(f"Showing {len(matched)} of {len(DISEASE_GUIDANCE)} conditions")

    for crop_icon, display_title, info in matched:
        with st.expander(f"{crop_icon} {display_title}"):
            display_guidance(info)


# =====================================================
# ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.header("ℹ️ About LEAFCARE-AI")

    with st.container(border=True):

        st.subheader("🌿 LEAFCARE-AI: Real-World Plant Health Screening")

        st.write(
            "LEAFCARE-AI is an AI-powered plant leaf diagnostic application built "
            "for real-world camera screening, explainable Grad-CAM visualization, "
            "severity & health scoring, 24-hour action plans, and inspection records."
        )

        st.subheader("⚙️ Technologies Used")

        st.markdown("""
        - Python & Streamlit (Laptop Camera Capture & Interactive Dashboard)
        - PyTorch (LeafCareCNN V3 + Multi-View Test-Time Augmentation)
        - Grad-CAM (Gradient-weighted Class Activation Mapping with Opacity Control)
        - OpenCV (White-Balance/CLAHE Lighting Normalization, Leaf Auto-Focus & Quality Diagnostics)
        - SQLite Database (User Accounts, Inspection History & CSV Export)
        - ReportLab (Single-Page PDF Inspection Reports)
        """)

        st.subheader("🌱 Supported Crops")

        st.markdown("""
        - 🍅 Tomato (10 conditions)
        - 🥔 Potato (3 conditions)
        - 🌶️ Pepper (2 conditions)
        """)

        st.subheader("⚠️ Important Note")

        st.write(
            "AI predictions, health scores, severity levels, and Grad-CAM heatmaps are "
            "decision-support estimates and are not confirmed agricultural diagnoses. "
            "Consult an agricultural expert before making treatment decisions."
        )


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    🌿 LEAFCARE-AI | Real-World Plant Health &amp; Grad-CAM System
</div>
""", unsafe_allow_html=True)
