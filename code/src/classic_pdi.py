import time

import cv2
import numpy as np

from src.config import BrazoAConfig
from src.preprocessing import (
    apply_clahe,
    apply_gaussian_blur,
    apply_white_tophat,
    extract_green_channel,
    invert_grayscale,
    pad_fov_border,
)


def threshold_otsu_fov(gray: np.ndarray, fov: np.ndarray) -> tuple[np.ndarray, int]:
    fov_b = fov.astype(bool)
    vals = gray[fov_b]
    if vals.size == 0:
        return np.zeros_like(gray, dtype=np.uint8), 0

    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    bins = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_total = float(np.dot(bins, hist))
    sum0 = np.cumsum(bins * hist)

    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.divide(sum0, w0, out=np.zeros_like(sum0), where=valid)
    mu1 = np.divide(sum_total - sum0, w1, out=np.zeros_like(sum0), where=valid)

    between_var = np.full(256, -np.inf, dtype=np.float64)
    between_var[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2
    t = int(np.argmax(between_var))

    mask = ((gray > t) & fov_b).astype(np.uint8) * 255
    return mask, t


def threshold_kapur_fov(gray: np.ndarray, fov: np.ndarray) -> tuple[np.ndarray, int]:
    fov_b = fov.astype(bool)
    vals = gray[fov_b]
    if vals.size == 0:
        return np.zeros_like(gray, dtype=np.uint8), 0

    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    p = hist / total

    p0 = np.cumsum(p)
    p1 = 1.0 - p0

    plogp = np.zeros_like(p)
    nz = p > 0
    plogp[nz] = p[nz] * np.log(p[nz])

    h_cum = np.cumsum(plogp)
    h_total = float(h_cum[-1])

    valid = (p0 > 0) & (p1 > 0)
    entropy = np.full(256, -np.inf, dtype=np.float64)
    entropy[valid] = (
        (np.log(p0[valid]) - h_cum[valid] / p0[valid])
        + (np.log(p1[valid]) - (h_total - h_cum[valid]) / p1[valid])
    )
    t = int(np.argmax(entropy))

    mask = ((gray > t) & fov_b).astype(np.uint8) * 255
    return mask, t


def apply_threshold_fov(gray: np.ndarray, fov: np.ndarray, method: str) -> tuple[np.ndarray, int]:
    if method == "otsu":
        return threshold_otsu_fov(gray, fov)
    if method == "kapur":
        return threshold_kapur_fov(gray, fov)
    raise ValueError(f"Método de umbralización no soportado: {method}")


def postprocess_mask(
    binary_mask: np.ndarray,
    fov: np.ndarray,
    min_area: int = 30,
    morph_open_ksize: int = 0,
    fov_erode_px: int = 2,
) -> np.ndarray:
    mask = ((binary_mask > 127) if binary_mask.dtype != bool else binary_mask).astype(np.uint8) * 255

    if morph_open_ksize >= 2:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_ksize, morph_open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    fov_use = fov.astype(np.uint8)
    if fov_erode_px > 0:
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fov_use = cv2.erode(fov_use, k_erode, iterations=fov_erode_px)

    mask = np.where(fov_use > 0, mask, 0).astype(np.uint8)

    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask, dtype=np.uint8)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == label_id] = 255
        mask = cleaned

    return mask


def compute_pre_threshold_stages(
    bgr: np.ndarray,
    fov: np.ndarray,
    config: BrazoAConfig,
) -> dict[str, np.ndarray]:
    fov_b = fov.astype(bool)
    green = extract_green_channel(bgr)
    inverted = invert_grayscale(green)
    padded = (
        pad_fov_border(inverted, fov_b, iterations=config.pad_iterations)
        if config.pad_fov
        else inverted.copy()
    )
    clahe = apply_clahe(padded, clip_limit=config.clip_limit, tile_grid_size=config.tile_grid_size)
    gaussian = apply_gaussian_blur(clahe, ksize=config.gaussian_ksize, sigma=config.gaussian_sigma)
    tophat = apply_white_tophat(gaussian, ksize=config.tophat_ksize, shape=config.tophat_shape)
    tophat_fov = np.where(fov_b, tophat, 0).astype(np.uint8)

    return {
        "01_green": green,
        "02_invert": inverted,
        "03_padded_fov": padded,
        "04_clahe": clahe,
        "05_gaussian": gaussian,
        "06_tophat": tophat_fov,
    }


def run_brazo_a(
    bgr: np.ndarray,
    fov: np.ndarray,
    config: BrazoAConfig,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str]]:
    t0 = time.perf_counter()
    stages = compute_pre_threshold_stages(bgr, fov, config)
    thresh_mask, threshold_value = apply_threshold_fov(
        stages["06_tophat"], fov, config.threshold_method
    )
    final_mask = postprocess_mask(
        thresh_mask,
        fov,
        min_area=config.min_area,
        morph_open_ksize=config.morph_open_ksize,
        fov_erode_px=config.fov_erode_px,
    )
    cpu_time_ms = (time.perf_counter() - t0) * 1000.0

    stages["07_threshold"] = thresh_mask
    stages["08_final_mask"] = final_mask

    info: dict[str, float | int | str] = {
        "threshold_method": config.threshold_method,
        "threshold_value": threshold_value,
        "cpu_time_ms": cpu_time_ms,
    }
    return stages, info
