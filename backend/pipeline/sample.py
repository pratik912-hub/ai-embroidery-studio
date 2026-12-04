"""Synthetic demo image (clearly labelled 'demo' in the UI). It is rendered with OpenCV, then goes through
the *real* analysis pipeline like any uploaded image."""
import cv2
import numpy as np


def make_sample_flower(size: int = 700) -> np.ndarray:
    rng = np.random.RandomState(7)
    img = np.full((size, size, 3), (222, 226, 232), np.uint8)  # light fabric (BGR)
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    c = size // 2
    pink, pink2, gold, green, dgreen = (120, 60, 200), (150, 100, 225), (40, 170, 235), (70, 140, 40), (50, 100, 30)
    # stem + leaves
    cv2.line(img, (c, c + 60), (c, size - 70), dgreen, 14)
    for sgn in (-1, 1):
        pts = cv2.ellipse2Poly((c + sgn * 95, c + 250), (95, 34), sgn * -28, 0, 360, 4)
        cv2.fillPoly(img, [pts], green)
        pts2 = cv2.ellipse2Poly((c + sgn * 70, c + 150), (70, 26), sgn * 35, 0, 360, 4)
        cv2.fillPoly(img, [pts2], dgreen)
    # petals
    for k in range(8):
        a = np.deg2rad(k * 45)
        px, py = c + int(np.cos(a) * 105), c - 20 + int(np.sin(a) * 105)
        pts = cv2.ellipse2Poly((px, py), (82, 40), int(np.rad2deg(a)), 0, 360, 4)
        cv2.fillPoly(img, [pts], pink if k % 2 == 0 else pink2)
    # centre
    cv2.circle(img, (c, c - 20), 52, gold, -1)
    cv2.circle(img, (c, c - 20), 20, (30, 90, 170), -1)
    # fine thread-like texture
    for _ in range(2500):
        x, y = rng.randint(0, size, 2)
        cv2.line(img, (x, y), (x + rng.randint(-3, 4), y + rng.randint(-3, 4)), tuple(int(v) for v in img[y, x] * 0.93), 1)
    return cv2.GaussianBlur(img, (3, 3), 0)
