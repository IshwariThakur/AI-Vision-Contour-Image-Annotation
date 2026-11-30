"""Underwater image enhancement for the "enhance view" toggle.

Deep-sea ROV images have a strong blue/green colour cast (red light is absorbed
first in water) and low contrast (scattering, artificial lighting). Two classic
steps from the image-processing lectures fix most of it:

1. Gray-world white balance: assume the average scene colour is gray and scale
   each RGB channel so its mean matches the overall mean. This removes the cast.
2. Contrast-limited adaptive histogram equalisation (CLAHE) on the V channel of
   HSV only. Equalising V instead of R, G, B separately boosts contrast without
   shifting hues (Lab 01, exercise 3).

The geometry of the image is unchanged, so annotations made on the enhanced
view are valid for the original image.
"""
import cv2
import numpy as np


def gray_world(bgr: np.ndarray) -> np.ndarray:
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.maximum(means, 1e-6)
    gains = np.clip(gains, 0.5, 3.0)  # avoid blowing up an almost-empty channel
    return np.clip(img * gains, 0, 255).astype(np.uint8)


def clahe_v(bgr: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def enhance_underwater(bgr: np.ndarray) -> np.ndarray:
    return clahe_v(gray_world(bgr))
