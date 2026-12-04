import cv2
import numpy as np
from PIL import Image


def suppress_thick_white_stem_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Takes a 224x224 uint8 RGB numpy array and suppresses thick bright-white
    midribs/stems by replacing them with the leaf's median green color,
    while preserving narrow winding Leaf Miner trails and dark lesions.
    """
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    # White stem pixels: low saturation (S < 65) and high brightness (V > 165)
    white_mask = ((s < 65) & (v > 165)).astype(np.uint8) * 255

    # Exclude outer bright enclosure background (keep only white regions bordered by green leaf)
    green_mask = ((h >= 25) & (h <= 95) & (s >= 40) & (v >= 35)).astype(np.uint8) * 255
    leaf_envelope = cv2.dilate(green_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    stem_candidates = cv2.bitwise_and(white_mask, leaf_envelope)

    # Morphological opening (9x9 ellipse):
    # Narrow Leaf Miner tunnels (<8px wide) disappear; thick midribs survive.
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    thick_stem = cv2.morphologyEx(stem_candidates, cv2.MORPH_OPEN, kernel_open)

    # Slightly expand mask edges so bright anti-aliased stem borders don't remain
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thick_stem_mask = cv2.dilate(thick_stem, kernel_dilate) > 0

    if not np.any(thick_stem_mask):
        return rgb_uint8

    out = rgb_uint8.copy()
    valid_green = (green_mask > 0) & (~thick_stem_mask)
    if np.any(valid_green):
        fill_color = np.median(out[valid_green], axis=0).astype(np.uint8)
    else:
        fill_color = np.array([65, 125, 75], dtype=np.uint8)

    out[thick_stem_mask] = fill_color
    return out


def center_crop_and_resize_rgb(frame_array, target_size=(224, 224)):
    """
    Center-crops a true-RGB frame to 1:1, resizes to 224x224, applies thick-stem
    suppression, and returns (uint8_rgb_image, float32_batch_tensor).
    """
    if frame_array is None:
        raise ValueError("Invalid frame array")
    h, w, _ = frame_array.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_array[y0:y0 + side, x0:x0 + side]

    img = Image.fromarray(cropped)
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    rgb_uint8 = suppress_thick_white_stem_rgb(np.array(img, dtype=np.uint8))

    img_array = rgb_uint8.astype(np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    return rgb_uint8, img_batch