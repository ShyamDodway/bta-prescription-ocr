"""Image preprocessing for binarized, square-stretched prescription crops.

Visual inspection (see reports/eda_samples.png) revealed two key quirks:
1. All images are 512x512 RGB black-on-white binarized crops, vertically
   stretched / horizontally compressed relative to natural handwriting.
2. Many crops contain tiny stray ink specks above or below the word that
   inflate the vertical bounding box if cropped naively.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def _ink_mask(gray: np.ndarray, ink_threshold: int = 200) -> np.ndarray:
    return gray < ink_threshold


def _remove_small_specks(mask: np.ndarray, min_area: int = 12) -> np.ndarray:
    """Remove tiny disconnected ink specks using cv2 if available, else fast row/col filter."""
    try:
        import cv2
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return mask
        keep = np.zeros(num_labels, dtype=bool)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep[i] = True
        cleaned = keep[labels]
        # Safety: if everything was removed, keep original
        return cleaned if cleaned.any() else mask
    except ImportError:
        # Pure numpy fallback: drop sparse isolated rows with < 3 ink pixels
        row_sums = mask.sum(axis=1)
        col_sums = mask.sum(axis=0)
        keep_rows = row_sums >= 3
        keep_cols = col_sums >= 3
        if keep_rows.any() and keep_cols.any():
            out = mask.copy()
            out[~keep_rows, :] = False
            out[:, ~keep_cols] = False
            return out if out.any() else mask
        return mask


def preprocess_image(
    img: Image.Image,
    mode: str = "raw",
    *,
    aspect_boost: float = 1.8,
    pad: int = 18,
    ink_threshold: int = 200,
    min_speck_area: int = 15,
    target_height: int | None = None,
) -> Image.Image:
    """Preprocess a prescription crop according to `mode`.

    Modes:
      - "raw": convert to RGB unchanged.
      - "crop_pad": remove tiny specks, crop tightly to ink bbox, pad with white.
      - "crop_unstretch": crop_pad + stretch width by `aspect_boost` to undo
        vertical square-warping (restores natural horizontal word aspect ratio).
    """
    rgb = img.convert("RGB")
    if mode == "raw":
        return rgb

    gray = np.array(rgb.convert("L"))
    mask = _ink_mask(gray, ink_threshold=ink_threshold)
    if not mask.any():
        return rgb

    cleaned = _remove_small_specks(mask, min_area=min_speck_area)
    ys, xs = np.where(cleaned)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Also whiten tiny removed specks outside keep mask? Use cleaned mask lightly
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size

    if mode == "crop_unstretch" and aspect_boost > 1.0:
        new_w = max(cw, int(round(cw * aspect_boost)))
        crop = crop.resize((new_w, ch), Image.Resampling.BICUBIC)
        cw, ch = crop.size
    elif mode != "crop_pad" and mode != "crop_unstretch":
        raise ValueError(f"Unknown preprocess mode: {mode}")

    # Add white margin
    canvas = ImageOps.expand(crop, border=pad, fill=(255, 255, 255))

    if target_height is not None and canvas.size[1] > 0:
        scale = target_height / canvas.size[1]
        tw = max(16, int(round(canvas.size[0] * scale)))
        canvas = canvas.resize((tw, target_height), Image.Resampling.BICUBIC)

    return canvas
