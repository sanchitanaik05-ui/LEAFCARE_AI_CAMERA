# LEAFCARE-AI

Real-world **Plant Leaf Disease Detection System** with **Laptop Camera Capture**, **Automatic Lighting & Leaf Focus Correction**, **Grad-CAM Explainable AI**, **Leaf Health Score (0–100)**, **Severity & Spread Risk Assessment**, **24-Hour Action Plans**, **Disease Library**, **History + CSV Export**, and **PDF Reports**.

## Project Files

- `app.py` — Main Streamlit app (Dashboard, Laptop Camera, Upload, Grad-CAM Opacity Slider, History, Disease Library)
- `auth.py` — Login and account registration
- `database.py` — SQLite user and analysis history (`leafcare.db`)
- `leaf_detector.py` — CNN model loading, automatic white-balance/CLAHE lighting normalization, leaf auto-focus, quality check, and multi-view TTA prediction
- `gradcam.py` — Grad-CAM heatmap generator, dynamic opacity blending, Leaf Health Score, severity & spread risk, and 24-hour action plan builder
- `disease_guidance.py` — Symptoms, causes, precautions, prevention, organic care, and treatment guidance for 15 crop conditions
- `pdf_report.py` — Single-page dark-themed PDF report generator
- `models/leafcare_model_v3.pth` — Trained PyTorch model
- `requirements.txt` — Python dependencies

## How to Run

1. Open this folder in **VS Code**.
2. Install packages (if needed):
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```
4. In the browser, log in, open **Disease Detection**, and use **📷 Laptop Camera** or **📁 Upload Leaf Image** to get instant diagnostics, Grad-CAM heatmaps, action plans, and PDF reports.
