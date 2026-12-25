"""Preprocessing pipeline that converts air-drawn canvases to EMNIST 28x28 format."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from config import MIN_CANVAS_INK_PIXELS, MODEL_INPUT_SIZE


def decode_canvas_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 PNG/JPEG data URL into a grayscale ink mask (white on black)."""
    if not data_url or "," not in data_url:
        raise ValueError("Invalid image data URL.")
    _, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode canvas image.")

    # Handle RGBA (transparent canvas where strokes are drawn in ANY palette color)
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = img[:, :, :3]
        alpha_u8 = img[:, :, 3]
        alpha = alpha_u8.astype(np.float32) / 255.0
        corner_mean = float(
            np.mean([img[0, 0, :3], img[0, -1, :3], img[-1, 0, :3], img[-1, -1, :3]])
        )
        # Opaque white-background drawing -> invert luminance
        if corner_mean > 200 and float(np.mean(alpha)) > 0.9:
            gray = 255 - cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        # Transparent canvas (normal Agent Writer canvas) -> use alpha channel directly
        # so blue/violet/rose strokes retain 100% crisp white ink intensity!
        elif int(alpha_u8.min()) < 220:
            gray = alpha_u8.copy()
        else:
            gray_rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray = np.clip(gray_rgb * alpha, 0, 255).astype(np.uint8)
    elif img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corner_mean = float(np.mean([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]]))
        if corner_mean > 200:
            gray = 255 - gray
    else:
        gray = img.copy()
        corner_mean = float(np.mean([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]]))
        if corner_mean > 200:
            gray = 255 - gray

    return gray


def preprocess_for_emnist(
    ink_mask: np.ndarray,
    target_size: int = MODEL_INPUT_SIZE,
    min_ink_pixels: int = MIN_CANVAS_INK_PIXELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a white-on-black drawing mask into a normalized (1, 1, 28, 28) tensor.

    Steps (matching EMNIST preprocessing closely):
    1. Threshold lightly to remove faint anti-aliasing noise.
    2. Dilate slightly if strokes are very thin relative to bounding box.
    3. Crop tightly around the character bounding box.
    4. Resize preserving aspect ratio so the longer side fits 20 px inside a 28x28 box.
    5. Center by center-of-mass (improves accuracy on asymmetric letters like L, P, 7, 1).
    6. Normalize pixel values to [0.0, 1.0].

    Returns:
        (model_input_nchw, preview_uint8_28x28)
    """
    if ink_mask is None or ink_mask.size == 0:
        raise ValueError("Empty image provided for preprocessing.")

    gray = ink_mask.copy()
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    # Remove tiny noise speckles
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    ink_pixels = int(np.count_nonzero(binary))
    if ink_pixels < min_ink_pixels:
        raise ValueError("Canvas is empty. Please draw a character before recognizing.")

    # Drop isolated stray noise blobs (e.g., accidental tracking glitch dots)
    # while keeping genuine multi-part character components (e.g., i/j dots, split strokes)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_area = int(areas.max())
        min_keep_area = max(12, int(round(largest_area * 0.025)))
        cleaned = np.zeros_like(binary)
        kept_any = False
        for lbl_idx in range(1, num_labels):
            if int(stats[lbl_idx, cv2.CC_STAT_AREA]) >= min_keep_area:
                cleaned[labels == lbl_idx] = 255
                kept_any = True
        if kept_any and int(np.count_nonzero(cleaned)) >= min_ink_pixels:
            gray = cv2.bitwise_and(gray, cleaned)
            binary = cleaned

    # Find bounding box of all remaining ink
    coords = cv2.findNonZero(binary)
    x, y, w, h = cv2.boundingRect(coords)

    # Crop with small safety margin
    pad = 8
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(gray.shape[1], x + w + pad)
    y2 = min(gray.shape[0], y + h + pad)
    crop = gray[y1:y2, x1:x2]

    # Measure stroke thickness via distance transform so we ONLY thicken genuinely
    # thin strokes and never blot out closed loops (A, B, 4, 6, 8, 9, O, P, Q, R)
    max_dim = max(crop.shape[0], crop.shape[1])
    if max_dim > 50:
        crop_bin = (crop > 25).astype(np.uint8)
        dist = cv2.distanceTransform(crop_bin, cv2.DIST_L2, 3)
        ink_dists = dist[crop_bin > 0]
        est_thickness = float(np.percentile(ink_dists, 90) * 2.0) if ink_dists.size else 0.0
        target_thickness = max_dim * 0.095  # ~1.9 px stroke inside 20 px EMNIST box
        if est_thickness < target_thickness * 0.85:
            extra = max(2, min(9, int(round(target_thickness - est_thickness))))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra, extra))
            crop = cv2.dilate(crop, kernel, iterations=1)
        crop = cv2.GaussianBlur(crop, (3, 3), 0)

    # Resize longest edge to 20px (leaving 4px border around 28x28 canvas, same as MNIST/EMNIST)
    inner_box = int(round(target_size * (20.0 / 28.0)))
    ch, cw = crop.shape
    scale = inner_box / float(max(ch, cw))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    # Place centered on 28x28 black canvas
    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized.astype(np.float32)

    # Shift slightly toward center of mass for optimal CNN invariance
    moments = cv2.moments(canvas)
    if moments["m00"] > 1e-3:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        shift_x = np.clip((target_size - 1) / 2.0 - cx, -3.5, 3.5)
        shift_y = np.clip((target_size - 1) / 2.0 - cy, -3.5, 3.5)
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(
            canvas, M, (target_size, target_size), flags=cv2.INTER_LINEAR, borderValue=0
        )

    # Boost contrast so peak ink reaches 255
    max_val = float(canvas.max())
    if max_val > 1e-3:
        canvas = canvas * (255.0 / max_val)

    preview = np.clip(canvas, 0, 255).astype(np.uint8)
    normalized = (preview.astype(np.float32) / 255.0).reshape(1, 1, target_size, target_size)
    return normalized, preview

