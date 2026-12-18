from __future__ import annotations
import cv2
import numpy as np
from PIL import Image

def preprocess_hand(image: Image.Image, size: int = 224) -> tuple[Image.Image, dict]:
    """Normalize a hand radiograph and return it with basic quality diagnostics."""
    gray = np.asarray(image.convert("L"))
    if gray.size == 0:
        raise ValueError("The uploaded image is empty.")
    h, w = gray.shape
    if min(h, w) < 64:
        raise ValueError("Image is too small. Upload a higher-resolution radiograph.")
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    # Preserve anatomy and aspect ratio; pad rather than stretch.
    scale = size / max(h, w)
    resized = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.zeros((size, size), dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    quality = {
        "width": int(w), "height": int(h),
        "laplacian_variance": round(blur, 2),
        "contrast_std": round(contrast, 2),
        "low_sharpness_warning": blur < 20,
        "low_contrast_warning": contrast < 15,
    }
    return Image.fromarray(rgb), quality
