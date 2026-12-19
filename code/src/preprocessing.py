import cv2
import numpy as np


def extract_green_channel(bgr: np.ndarray) -> np.ndarray:
    return bgr[:, :, 1].copy()


def invert_grayscale(gray: np.ndarray) -> np.ndarray:
    return (255 - gray).astype(np.uint8)


def pad_fov_border(gray: np.ndarray, fov: np.ndarray, iterations: int = 20) -> np.ndarray:
    padded = gray.astype(np.float32)
    mask = fov.astype(bool).copy()
    k_dil = np.ones((3, 3), dtype=np.uint8)
    k_avg = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)

    for _ in range(iterations):
        dilated = cv2.dilate(mask.astype(np.uint8), k_dil) > 0
        ring = dilated & (~mask)
        if not ring.any():
            break
        sum_vals = cv2.filter2D(padded * mask, -1, k_avg, borderType=cv2.BORDER_CONSTANT)
        cnt_vals = cv2.filter2D(mask.astype(np.float32), -1, k_avg, borderType=cv2.BORDER_CONSTANT)
        padded[ring] = sum_vals[ring] / np.maximum(cnt_vals[ring], 1.0)
        mask = dilated

    return np.clip(np.rint(padded), 0, 255).astype(np.uint8)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    return clahe.apply(gray)


def apply_gaussian_blur(gray: np.ndarray, ksize: int = 3, sigma: float = 0.8) -> np.ndarray:
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"gaussian ksize debe ser impar y >= 1, recibido: {ksize}")
    if ksize == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (ksize, ksize), sigma)


def apply_white_tophat(gray: np.ndarray, ksize: int = 15, shape: str = "ellipse") -> np.ndarray:
    if shape == "ellipse":
        morph_shape = cv2.MORPH_ELLIPSE
    elif shape == "rect":
        morph_shape = cv2.MORPH_RECT
    else:
        raise ValueError(f"tophat_shape no soportada: {shape}")
    kernel = cv2.getStructuringElement(morph_shape, (ksize, ksize))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


def preprocess_for_brazo_c(
    bgr: np.ndarray,
    fov: np.ndarray | None = None,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    pad_fov: bool = True,
    pad_iterations: int = 20,
) -> np.ndarray:
    green = extract_green_channel(bgr)
    if fov is not None and pad_fov:
        green = pad_fov_border(green, fov, iterations=pad_iterations)
    enhanced = apply_clahe(green, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    if fov is not None:
        enhanced = np.where(fov.astype(bool), enhanced, 0).astype(np.uint8)
    return enhanced
