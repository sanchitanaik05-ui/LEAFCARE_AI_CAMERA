from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# =================================
# MODEL SETTINGS
# =================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "leafcare_model_v3.pth"

DEVICE = torch.device("cpu")

torch.set_num_threads(2)


# =================================
# CNN MODEL ARCHITECTURE
# =================================

class LeafCareCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),

            nn.Dropout(0.4),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


# =================================
# LOAD TRAINED V3 MODEL (CACHED)
# =================================

@lru_cache(maxsize=1)
@torch.no_grad()
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"V3 model not found at '{MODEL_PATH}'. "
            "Copy your trained 'leafcare_model_v3.pth' file into the 'models' folder."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]
    image_size = int(checkpoint["image_size"])

    model = LeafCareCNN(
        checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])

    return model, classes, transform, image_size


# =================================
# REAL-WORLD IMAGE QUALITY & FOCUS
# =================================

def assess_image_quality(image):
    """Evaluate brightness, sharpness, and leaf-color presence for real-world photos."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Broad HSV range covering green, yellow, and brown plant foliage
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    plant_mask = (
        (hue >= 8) & (hue <= 95) & (sat >= 25) & (val >= 25)
    )
    plant_ratio = float(np.mean(plant_mask))

    warnings = []
    if brightness < 42:
        warnings.append("Image is too dark. Move to brighter natural or indoor light.")
    elif brightness > 228:
        warnings.append("Image is overexposed. Reduce direct glare on the leaf.")

    if sharpness < 25:
        warnings.append("Image looks blurry. Hold the leaf steady before capturing.")

    if plant_ratio < 0.08:
        warnings.append(
            "Very little leaf foliage detected in frame. Center a single leaf closer to the camera."
        )

    if not warnings:
        status = "Good"
    elif len(warnings) == 1:
        status = "Fair"
    else:
        status = "Poor"

    return {
        "status": status,
        "brightness": round(brightness, 1),
        "sharpness": round(sharpness, 1),
        "plant_ratio": round(plant_ratio * 100, 1),
        "warnings": warnings,
    }


def focus_leaf_region(image):
    """Crop tightly around the dominant foreground leaf to reduce real-world background clutter."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    rgb = np.array(image.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]

    max_side = 360
    scale = min(1.0, max_side / max(orig_h, orig_w))
    small_w = max(32, int(orig_w * scale))
    small_h = max(32, int(orig_h * scale))
    small_bgr = cv2.cvtColor(
        cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2BGR,
    )

    mask = np.zeros((small_h, small_w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    margin_x = max(2, int(small_w * 0.08))
    margin_y = max(2, int(small_h * 0.08))
    rect = (
        margin_x,
        margin_y,
        max(1, small_w - 2 * margin_x),
        max(1, small_h - 2 * margin_y),
    )

    try:
        cv2.grabCut(
            small_bgr,
            mask,
            rect,
            bg_model,
            fg_model,
            4,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return image.convert("RGB"), False

    fg_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    fg_mask = cv2.morphologyEx(
        fg_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2
    )

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image.convert("RGB"), False

    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(small_w * small_h)

    # Only crop when a clear leaf subject is smaller than most of the frame
    if area_ratio < 0.06 or area_ratio > 0.84:
        return image.convert("RGB"), False

    x, y, w, h = cv2.boundingRect(largest)
    x1 = max(0, int((x / scale) - orig_w * 0.06))
    y1 = max(0, int((y / scale) - orig_h * 0.06))
    x2 = min(orig_w, int(((x + w) / scale) + orig_w * 0.06))
    y2 = min(orig_h, int(((y + h) / scale) + orig_h * 0.06))

    if (x2 - x1) < 32 or (y2 - y1) < 32:
        return image.convert("RGB"), False

    cropped = Image.fromarray(rgb[y1:y2, x1:x2])
    return cropped, True


def enhance_real_world_lighting(image):
    """Apply gentle gray-world white balance and LAB CLAHE to normalize real-world lighting."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    rgb = np.array(image.convert("RGB"), dtype=np.float32)

    # Gentle gray-world white balance (blended 50% with original to avoid over-correction)
    channel_means = rgb.mean(axis=(0, 1)) + 1e-6
    gray_mean = float(channel_means.mean())
    scale = np.clip(gray_mean / channel_means, 0.75, 1.35)
    balanced = np.clip(rgb * scale, 0, 255).astype(np.uint8)
    rgb_u8 = rgb.astype(np.uint8)
    mixed_rgb = cv2.addWeighted(rgb_u8, 0.5, balanced, 0.5, 0)

    # Mild CLAHE on luminance channel to recover detail in shadows without altering hue
    lab = cv2.cvtColor(mixed_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    lab_enhanced = cv2.merge((l_enhanced, a_ch, b_ch))
    final_rgb = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    return Image.fromarray(final_rgb)


# =================================
# PREDICT LEAF DISEASE
# =================================

def _build_tta_tensors(image, transform):
    """Build lightweight multi-view tensors (original + horizontal flip + center zoom)."""
    w, h = image.size
    crop_margin_x = int(w * 0.08)
    crop_margin_y = int(h * 0.08)
    center_crop = image.crop(
        (crop_margin_x, crop_margin_y, max(crop_margin_x + 1, w - crop_margin_x), max(crop_margin_y + 1, h - crop_margin_y))
    )
    views = [
        image,
        image.transpose(Image.FLIP_LEFT_RIGHT),
        center_crop,
    ]
    return torch.stack([transform(view) for view in views], dim=0)


def predict_leaf_detailed(image, use_tta=True, top_k=3):
    """Predict leaf disease with optional Test-Time Augmentation and top-k breakdown."""
    model, classes, transform, _ = load_model()

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")

    with torch.no_grad():
        if use_tta:
            batch_tensor = _build_tta_tensors(image, transform).to(DEVICE)
            logits = model(batch_tensor)
            probabilities = torch.softmax(logits, dim=1).mean(dim=0)
        else:
            image_tensor = transform(image).unsqueeze(0).to(DEVICE)
            logits = model(image_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        k = min(top_k, len(classes))
        top_probs, top_indices = torch.topk(probabilities, k=k)

    predicted_idx = int(top_indices[0].item())
    predicted_class = classes[predicted_idx]
    confidence_value = round(float(top_probs[0].item() * 100), 2)

    top_predictions = [
        (classes[int(idx.item())], round(float(prob.item() * 100), 2))
        for prob, idx in zip(top_probs, top_indices)
    ]

    return {
        "predicted_class": predicted_class,
        "predicted_idx": predicted_idx,
        "confidence": confidence_value,
        "top_predictions": top_predictions,
    }


def predict_leaf(image, use_tta=True):
    """Backwards-compatible wrapper returning (predicted_class, confidence_percent)."""
    result = predict_leaf_detailed(image, use_tta=use_tta)
    return result["predicted_class"], result["confidence"]
