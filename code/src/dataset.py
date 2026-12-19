from dataclasses import dataclass
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.classic_pdi import compute_pre_threshold_stages
from src.config import BrazoAConfig, GLOBAL_SEED
from src.data_io import estimate_stare_fov, get_samples, load_binary_mask, load_image_bgr
from src.preprocessing import preprocess_for_brazo_c


@dataclass
class AugmentationConfig:
    """Configuración de aumento de datos geométrico y fotométrico para los Brazos B y C."""

    enable: bool = True
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    rot90_prob: float = 0.75
    rotate_prob: float = 0.7
    max_rotate_deg: float = 30.0
    contrast_prob: float = 0.8
    # Permite bajar (0.75x) y subir (1.30x) el contraste simulando distintas cámaras/iluminación.
    contrast_range: tuple[float, float] = (0.75, 1.30)
    brightness_range: tuple[float, float] = (-0.08, 0.08)
    gamma_prob: float = 0.5
    gamma_range: tuple[float, float] = (0.80, 1.25)


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    """Fija las semillas de Python, NumPy y PyTorch para reproducibilidad entre Brazos B y C."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_model_input(
    bgr: np.ndarray,
    fov: np.ndarray,
    mode: str,
    pdi_config: BrazoAConfig | None = None,
) -> np.ndarray:
    """Prepara la imagen normalizada [0, 1] en formato HWC según el brazo experimental."""
    cfg = pdi_config or BrazoAConfig()
    if mode == "raw":
        # Brazo B: imagen RGB original sin realce clásico (OpenCV lee en orden BGR).
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb
    if mode == "clahe":
        # Brazo C: canal verde con padding FOV + CLAHE calibrado (1 canal).
        enhanced = preprocess_for_brazo_c(
            bgr,
            fov=fov,
            clip_limit=cfg.clip_limit,
            tile_grid_size=cfg.tile_grid_size,
            pad_fov=cfg.pad_fov,
            pad_iterations=cfg.pad_iterations,
        )
        return (enhanced.astype(np.float32) / 255.0)[..., None]
    if mode == "tophat":
        # Variante opcional: alimenta la red directamente con la respuesta White Top-Hat.
        tophat = compute_pre_threshold_stages(bgr, fov, cfg)["06_tophat"]
        return (tophat.astype(np.float32) / 255.0)[..., None]
    raise ValueError(f"Modo de entrada no soportado: {mode}. Usa 'raw', 'clahe' o 'tophat'.")


def _crop_with_padding(
    arr: np.ndarray,
    cy: int,
    cx: int,
    win_size: int,
    is_mask: bool,
) -> np.ndarray:
    """Recorta una ventana cuadrada centrada en (cy, cx) rellenando si toca los bordes."""
    half = win_size // 2
    y0, y1 = cy - half, cy - half + win_size
    x0, x1 = cx - half, cx - half + win_size
    h, w = arr.shape[:2]

    pad_top = max(0, -y0)
    pad_left = max(0, -x0)
    pad_bottom = max(0, y1 - h)
    pad_right = max(0, x1 - w)

    sub = arr[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if pad_top or pad_left or pad_bottom or pad_right:
        # Máscaras se rellenan con 0; la imagen usa reflexión para evitar bordes artificiales duros.
        border = cv2.BORDER_CONSTANT if is_mask else cv2.BORDER_REFLECT_101
        sub = cv2.copyMakeBorder(sub, pad_top, pad_bottom, pad_left, pad_right, border, value=0)
        # OpenCV elimina la dimensión del canal cuando HWC tiene 1 solo canal; se restaura aquí.
        if not is_mask and arr.ndim == 3 and arr.shape[2] == 1 and sub.ndim == 2:
            sub = sub[..., None]
    return sub


def apply_contrast_brightness_gamma(
    img_hwc: np.ndarray,
    fov: np.ndarray,
    rng: np.random.Generator,
    aug: AugmentationConfig,
) -> np.ndarray:
    """Aplica variaciones de contraste, brillo y gamma únicamente dentro del FOV."""
    out = img_hwc.copy()
    fov_b = fov > 0.5
    if not fov_b.any():
        return out

    if rng.random() < aug.contrast_prob:
        alpha = float(rng.uniform(*aug.contrast_range))
        beta = float(rng.uniform(*aug.brightness_range))
        # Escalamos alrededor de la media del FOV para subir/bajar contraste sin desplazar tonos.
        mean_val = out[fov_b].mean(axis=0, keepdims=True)
        out = (out - mean_val) * alpha + mean_val + beta

    if rng.random() < aug.gamma_prob:
        gamma = float(rng.uniform(*aug.gamma_range))
        out = np.power(np.clip(out, 0.0, 1.0), gamma)

    out = np.clip(out, 0.0, 1.0)
    # Mantiene estrictamente en cero la región exterior al campo de visión.
    out[~fov_b] = 0.0
    return out.astype(np.float32)


def extract_augmented_patch(
    img_hwc: np.ndarray,
    gt: np.ndarray,
    fov: np.ndarray,
    cy: int,
    cx: int,
    patch_size: int,
    rng: np.random.Generator,
    aug: AugmentationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae un parche centrado en (cy, cx) y aplica rotaciones, volteos y ajustes de contraste."""
    if not aug.enable:
        p_img = _crop_with_padding(img_hwc, cy, cx, patch_size, is_mask=False)
        p_gt = _crop_with_padding(gt, cy, cx, patch_size, is_mask=True)
        p_fov = _crop_with_padding(fov, cy, cx, patch_size, is_mask=True)
        return p_img.astype(np.float32), p_gt.astype(np.float32), p_fov.astype(np.float32)

    do_rotate = rng.random() < aug.rotate_prob and aug.max_rotate_deg > 0.0
    if do_rotate:
        # Recortamos una ventana ampliada (sqrt(2)*patch_size) antes de rotar para evitar
        # triángulos negros en las esquinas cuando luego se recorta el parche central.
        win_size = int(math.ceil(patch_size * math.sqrt(2.0))) + 4
        if win_size % 2 != 0:
            win_size += 1
        w_img = _crop_with_padding(img_hwc, cy, cx, win_size, is_mask=False)
        w_gt = _crop_with_padding(gt, cy, cx, win_size, is_mask=True)
        w_fov = _crop_with_padding(fov, cy, cx, win_size, is_mask=True)

        angle = float(rng.uniform(-aug.max_rotate_deg, aug.max_rotate_deg))
        center = (win_size / 2.0, win_size / 2.0)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Imagen con interpolación bilineal suave; máscaras con INTER_NEAREST para mantenerlas {0, 1}.
        w_img_rot = cv2.warpAffine(
            w_img, mat, (win_size, win_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        if img_hwc.shape[2] == 1 and w_img_rot.ndim == 2:
            w_img_rot = w_img_rot[..., None]
        w_gt_rot = cv2.warpAffine(
            w_gt, mat, (win_size, win_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        w_fov_rot = cv2.warpAffine(
            w_fov, mat, (win_size, win_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

        off = (win_size - patch_size) // 2
        p_img = w_img_rot[off : off + patch_size, off : off + patch_size]
        p_gt = w_gt_rot[off : off + patch_size, off : off + patch_size]
        p_fov = w_fov_rot[off : off + patch_size, off : off + patch_size]
    else:
        p_img = _crop_with_padding(img_hwc, cy, cx, patch_size, is_mask=False)
        p_gt = _crop_with_padding(gt, cy, cx, patch_size, is_mask=True)
        p_fov = _crop_with_padding(fov, cy, cx, patch_size, is_mask=True)

    # Rotaciones exactas de 90/180/270 grados (sin interpolación ni pérdida de nitidez).
    if rng.random() < aug.rot90_prob:
        k = int(rng.integers(1, 4))
        p_img = np.rot90(p_img, k=k, axes=(0, 1))
        p_gt = np.rot90(p_gt, k=k, axes=(0, 1))
        p_fov = np.rot90(p_fov, k=k, axes=(0, 1))

    if rng.random() < aug.hflip_prob:
        p_img = np.flip(p_img, axis=1)
        p_gt = np.flip(p_gt, axis=1)
        p_fov = np.flip(p_fov, axis=1)

    if rng.random() < aug.vflip_prob:
        p_img = np.flip(p_img, axis=0)
        p_gt = np.flip(p_gt, axis=0)
        p_fov = np.flip(p_fov, axis=0)

    # np.rot90 / np.flip pueden dejar strides negativos; ascontiguousarray evita errores al convertir a Tensor.
    p_img = np.ascontiguousarray(p_img, dtype=np.float32)
    p_gt = np.ascontiguousarray(p_gt, dtype=np.float32)
    p_fov = np.ascontiguousarray(p_fov, dtype=np.float32)

    p_img = apply_contrast_brightness_gamma(p_img, p_fov, rng, aug)
    return p_img, p_gt, p_fov


class RetinalPatchDataset(Dataset):
    """Dataset de parches aleatorios en memoria para entrenar Brazos B y C sin fuga de datos."""

    def __init__(
        self,
        split: str = "drive_train_16",
        mode: str = "raw",
        patch_size: int = 64,
        patches_per_image: int = 400,
        vessel_center_prob: float = 0.5,
        aug: AugmentationConfig | None = None,
        pdi_config: BrazoAConfig | None = None,
        seed: int = GLOBAL_SEED,
        allow_blind_eval: bool = False,
    ) -> None:
        super().__init__()
        self.split = split
        self.mode = mode
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        # Balancea el muestreo: la mitad de los parches se centran en píxeles de vaso reales
        # para que la red vea suficientes capilares finos en cada época.
        self.vessel_center_prob = vessel_center_prob
        self.aug = aug if aug is not None else AugmentationConfig()
        self.base_seed = seed

        # get_samples bloquea automáticamente drive_test y stare_* salvo que allow_blind_eval=True.
        samples = get_samples(split, allow_blind_eval=allow_blind_eval)
        self.sample_ids = [s.sample_id for s in samples]
        self._items: list[dict[str, np.ndarray]] = []

        # Precargamos las 16 imágenes en RAM (~30 MB) para que el DataLoader no dependa del disco.
        for s in samples:
            if s.gt_path is None:
                raise ValueError(f"La muestra {s.sample_id} no tiene máscara Ground Truth.")
            bgr = load_image_bgr(s.image_path)
            fov = load_binary_mask(s.fov_path) if s.fov_path else estimate_stare_fov(bgr)
            gt = load_binary_mask(s.gt_path) & fov

            img_hwc = prepare_model_input(bgr, fov, mode=mode, pdi_config=pdi_config)
            fov_coords = np.argwhere(fov)
            vessel_coords = np.argwhere(gt)
            self._items.append(
                {
                    "img": img_hwc,
                    "gt": gt.astype(np.uint8),
                    "fov": fov.astype(np.uint8),
                    "fov_coords": fov_coords,
                    "vessel_coords": vessel_coords,
                }
            )

    def __len__(self) -> int:
        return len(self._items) * self.patches_per_image

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_idx = idx // self.patches_per_image
        item = self._items[img_idx]

        # Generador determinista pero distinto en cada época/worker usando el estado RNG de PyTorch.
        seed_offset = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rng = np.random.default_rng((self.base_seed + idx * 1009 + seed_offset) & 0xFFFFFFFF)

        use_vessel = rng.random() < self.vessel_center_prob and len(item["vessel_coords"]) > 0
        coords = item["vessel_coords"] if use_vessel else item["fov_coords"]
        cy, cx = coords[int(rng.integers(0, len(coords)))]

        p_img, p_gt, p_fov = extract_augmented_patch(
            item["img"],
            item["gt"],
            item["fov"],
            int(cy),
            int(cx),
            self.patch_size,
            rng,
            self.aug,
        )

        # Transpone HWC -> CHW como espera PyTorch y añade la dimensión de canal (1, H, W) a las máscaras.
        img_t = torch.from_numpy(p_img.transpose(2, 0, 1))
        gt_t = torch.from_numpy(p_gt[None, ...])
        fov_t = torch.from_numpy(p_fov[None, ...])
        return img_t, gt_t, fov_t
