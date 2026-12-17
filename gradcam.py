import cv2
import numpy as np
import torch
from PIL import Image

from disease_guidance import get_disease_guidance
from leaf_detector import (
    DEVICE,
    assess_image_quality,
    enhance_real_world_lighting,
    focus_leaf_region,
    load_model,
    predict_leaf_detailed,
)


def format_prediction_label(raw_prediction):
    """Convert raw class identifiers into a clean display label."""
    return " ".join(str(raw_prediction).replace("_", " ").split())


def blend_gradcam_overlay(base_image, heatmap_image, alpha=0.42):
    """Blend a pure Grad-CAM heatmap over the leaf image with configurable opacity."""
    alpha = float(np.clip(alpha, 0.05, 0.90))
    base_np = np.array(base_image.convert("RGB"), dtype=np.uint8)
    heat_np = np.array(heatmap_image.convert("RGB"), dtype=np.uint8)

    if base_np.shape[:2] != heat_np.shape[:2]:
        heat_np = cv2.resize(
            heat_np,
            (base_np.shape[1], base_np.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )

    blended = cv2.addWeighted(base_np, 1.0 - alpha, heat_np, alpha, 0)
    return Image.fromarray(blended)


def estimate_severity(raw_prediction, leaf_image, cam_metrics):
    """Estimate disease severity from class type, Grad-CAM focus area, and leaf discoloration."""
    if "healthy" in str(raw_prediction).lower():
        return {
            "level": "Healthy",
            "badge": "🟢 Healthy",
            "affected_pct": 0.0,
            "summary": "No disease symptoms detected; continue routine monitoring.",
        }

    rgb = np.array(leaf_image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    plant_pixels = (hue >= 8) & (hue <= 95) & (sat >= 25) & (val >= 25)
    symptomatic_pixels = (
        ((hue >= 5) & (hue <= 36) & (sat >= 40) & (val >= 25))
        | ((val <= 65) & (sat >= 25) & plant_pixels)
    )

    plant_count = int(np.sum(plant_pixels))
    if plant_count > 50:
        discoloration_pct = float(np.sum(symptomatic_pixels & plant_pixels) / plant_count * 100.0)
    else:
        discoloration_pct = 0.0

    cam_focus_pct = float(cam_metrics.get("high_attention_pct", 0.0)) + 0.5 * float(
        cam_metrics.get("moderate_attention_pct", 0.0)
    )
    severity_score = max(discoloration_pct, cam_focus_pct)

    if severity_score < 12.0:
        level, badge = "Mild", "🟡 Mild"
        summary = "Early or localized symptoms detected. Isolate affected leaves and monitor closely."
    elif severity_score < 32.0:
        level, badge = "Moderate", "🟠 Moderate"
        summary = "Noticeable symptomatic coverage. Prune affected foliage and follow prevention steps."
    else:
        level, badge = "Severe", "🔴 Severe"
        summary = "Widespread leaf stress detected. Consult an agricultural specialist promptly."

    return {
        "level": level,
        "badge": badge,
        "affected_pct": round(min(100.0, severity_score), 1),
        "summary": summary,
    }


def compute_health_score(raw_prediction, severity, confidence):
    """Compute an intuitive 0-100 leaf health score for quick real-world triage."""
    if "healthy" in str(raw_prediction).lower():
        return int(round(min(99, max(78, 70 + confidence * 0.29))))

    affected = float(severity.get("affected_pct", 15.0))
    level = severity.get("level", "Mild")
    base_map = {"Mild": 74, "Moderate": 52, "Severe": 28}
    base = base_map.get(level, 60)
    score = base - min(18, affected * 0.25)
    return int(max(5, min(85, round(score))))


def build_action_plan(raw_prediction, severity):
    """Provide real-world spread risk and immediate 24-hour field steps."""
    pred = str(raw_prediction)
    level = severity.get("level", "Healthy")

    if "healthy" in pred.lower():
        return {
            "spread_risk": "🟢 None",
            "headline": "Routine Care & Monitoring",
            "steps": [
                "Maintain morning base watering (avoid wetting foliage late in the day).",
                "Inspect lower leaves weekly for early spots or pests.",
                "Keep spacing clear for airflow around the plant.",
            ],
        }

    high_risk_keywords = ("Late_blight", "Curl_Virus", "mosaic_virus")
    if any(key in pred for key in high_risk_keywords) or level == "Severe":
        spread_risk = "🔴 High (Rapid Spread)"
    elif level == "Moderate":
        spread_risk = "🟠 Moderate"
    else:
        spread_risk = "🟡 Low–Moderate"

    if "Virus" in pred:
        headline = "Isolate Plant & Control Vectors"
        steps = [
            "Separate or prune heavily affected growth and avoid touching healthy plants afterward.",
            "Check undersides of leaves for whiteflies or aphids and manage insect vectors.",
            "Sanitize pruning shears and wash hands with soap before handling other crops.",
        ]
    elif "Spider_mites" in pred:
        headline = "Check Leaf Undersides & Mite Control"
        steps = [
            "Inspect leaf undersides with a magnifying lens for fine webbing or mites.",
            "Gently rinse foliage with water (especially undersides) if appropriate.",
            "Avoid drought stress and remove heavily damaged leaves away from healthy plants.",
        ]
    elif "Bacterial" in pred:
        headline = "Stop Overhead Watering & Sanitize"
        steps = [
            "Switch strictly to soil-level watering to prevent splash spread.",
            "Remove severely spotted leaves only when foliage is completely dry.",
            "Disinfect gardening tools between plants and clear fallen leaf debris.",
        ]
    else:
        headline = "Prune Affected Foliage & Improve Airflow"
        steps = [
            "Trim heavily spotted lower leaves when plants are dry and dispose away from compost.",
            "Water at the root zone in the morning and add mulch to prevent soil splash.",
            "Inspect neighboring plants over the next 48 hours and consult a local agronomist if spreading.",
        ]

    return {
        "spread_risk": spread_risk,
        "headline": headline,
        "steps": steps,
    }


def assess_reliability(confidence, top_predictions, quality):
    """Assess prediction reliability using confidence, runner-up margin, and photo quality."""
    margin = 100.0
    if len(top_predictions) >= 2:
        margin = float(top_predictions[0][1]) - float(top_predictions[1][1])

    q_status = quality.get("status", "Good")

    if confidence >= 80.0 and margin >= 25.0 and q_status != "Poor":
        return {
            "level": "High",
            "note": f"Strong model certainty (lead margin +{margin:.1f}% over runner-up).",
        }
    if confidence >= 60.0 and margin >= 10.0 and q_status != "Poor":
        return {
            "level": "Moderate",
            "note": f"Reasonable confidence (margin +{margin:.1f}%). Verify symptoms against guidance.",
        }
    return {
        "level": "Low",
        "note": (
            f"Uncertain result (margin +{margin:.1f}%, photo quality: {q_status}). "
            "Retake a clearer, closer photo in bright even light."
        ),
    }


def generate_gradcam(image, target_class_idx=None):
    """Compute a smooth Grad-CAM heatmap overlay from LeafCareCNN's final conv block."""
    model, classes, transform, _ = load_model()

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    rgb_image = image.convert("RGB")
    orig_np = np.array(rgb_image)
    orig_h, orig_w = orig_np.shape[:2]

    input_tensor = transform(rgb_image).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad_(True)

    model.zero_grad(set_to_none=True)

    with torch.enable_grad():
        conv_activations = model.features[:11](input_tensor)
        conv_activations.retain_grad()

        pooled_features = model.features[11:](conv_activations)
        logits = model.classifier(pooled_features)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=1).item())

        target_score = logits[0, target_class_idx]
        target_score.backward()

        gradients = conv_activations.grad[0].detach()
        activations = conv_activations[0].detach()

    channel_weights = gradients.mean(dim=(1, 2), keepdim=True)
    cam = torch.sum(channel_weights * activations, dim=0)
    cam = torch.relu(cam).cpu().numpy()

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam = cam / cam_max
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    cam_resized = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    blur_k = max(5, (min(orig_h, orig_w) // 16) | 1)
    cam_smooth = cv2.GaussianBlur(cam_resized, (blur_k, blur_k), 0)
    if cam_smooth.max() > 1e-8:
        cam_smooth = cam_smooth / cam_smooth.max()

    heatmap_uint8 = np.uint8(np.clip(cam_smooth * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    overlay_rgb = cv2.addWeighted(orig_np, 0.58, heatmap_rgb, 0.42, 0)

    high_attention_pct = round(float(np.mean(cam_smooth >= 0.50) * 100.0), 1)
    moderate_attention_pct = round(
        float(np.mean((cam_smooth >= 0.25) & (cam_smooth < 0.50)) * 100.0), 1
    )

    peak_y, peak_x = np.unravel_index(np.argmax(cam_smooth), cam_smooth.shape)

    metrics = {
        "high_attention_pct": high_attention_pct,
        "moderate_attention_pct": moderate_attention_pct,
        "peak_x_pct": round(float(peak_x / max(1, orig_w)) * 100.0, 1),
        "peak_y_pct": round(float(peak_y / max(1, orig_h)) * 100.0, 1),
        "target_class": classes[target_class_idx],
    }

    return overlay_rgb, heatmap_rgb, metrics


def analyze_leaf_with_gradcam(image, auto_focus_leaf=True, use_tta=True, normalize_lighting=True):
    """Run real-world preprocessing, quality check, TTA prediction, Grad-CAM, and action plan."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    raw_rgb = image.convert("RGB")

    quality = assess_image_quality(raw_rgb)

    if auto_focus_leaf:
        focused_image, was_cropped = focus_leaf_region(raw_rgb)
    else:
        focused_image, was_cropped = raw_rgb, False

    model_input_image = (
        enhance_real_world_lighting(focused_image) if normalize_lighting else focused_image
    )

    pred_info = predict_leaf_detailed(model_input_image, use_tta=use_tta, top_k=3)
    raw_prediction = pred_info["predicted_class"]
    predicted_idx = pred_info["predicted_idx"]
    confidence = pred_info["confidence"]

    overlay_rgb, heatmap_rgb, cam_metrics = generate_gradcam(
        model_input_image, target_class_idx=predicted_idx
    )

    top_predictions = [
        (format_prediction_label(cls_name), prob)
        for cls_name, prob in pred_info["top_predictions"]
    ]

    severity = estimate_severity(raw_prediction, model_input_image, cam_metrics)
    health_score = compute_health_score(raw_prediction, severity, confidence)
    action_plan = build_action_plan(raw_prediction, severity)
    reliability = assess_reliability(confidence, top_predictions, quality)
    guidance = get_disease_guidance(raw_prediction)

    return {
        "raw_prediction": raw_prediction,
        "prediction": format_prediction_label(raw_prediction),
        "confidence": confidence,
        "top_predictions": top_predictions,
        "quality": quality,
        "was_cropped": was_cropped,
        "model_input_image": focused_image,
        "gradcam_overlay": Image.fromarray(overlay_rgb),
        "gradcam_heatmap": Image.fromarray(heatmap_rgb),
        "cam_metrics": cam_metrics,
        "severity": severity,
        "health_score": health_score,
        "action_plan": action_plan,
        "reliability": reliability,
        "guidance": guidance,
    }
