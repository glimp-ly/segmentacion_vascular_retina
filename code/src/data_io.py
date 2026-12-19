from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import DRIVE_DIR, DRIVE_TRAIN_IDS, DRIVE_VAL_IDS, STARE_DIR

LOCKED_SPLITS = {"drive_test", "stare_ah", "stare_vk"}


@dataclass(frozen=True)
class RetinalSample:
    sample_id: str
    dataset: str
    split: str
    image_path: Path
    fov_path: Path | None
    gt_path: Path | None
    gt2_path: Path | None = None


def load_image_bgr(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Imagen no encontrada: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo decodificar la imagen: {path}")
    return img


def load_binary_mask(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Máscara no encontrada: {path}")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"No se pudo decodificar la máscara: {path}")
    return mask > 127


def estimate_stare_fov(bgr: np.ndarray) -> np.ndarray:
    red = bgr[:, :, 2]
    binary = (red > 20).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary.astype(bool)
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fov = (labels == largest_label).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, kernel)
    return fov > 0


def _drive_training_sample(img_id: int, split_name: str) -> RetinalSample:
    return RetinalSample(
        sample_id=f"{img_id:02d}_training",
        dataset="DRIVE",
        split=split_name,
        image_path=DRIVE_DIR / "training" / "images" / f"{img_id:02d}_training.tif",
        fov_path=DRIVE_DIR / "training" / "mask" / f"{img_id:02d}_training_mask.gif",
        gt_path=DRIVE_DIR / "training" / "1st_manual" / f"{img_id:02d}_manual1.gif",
    )


def get_samples(split: str, allow_blind_eval: bool = False) -> list[RetinalSample]:
    if split in LOCKED_SPLITS and not allow_blind_eval:
        raise PermissionError(
            "Split bloqueado para evitar fuga de datos durante selección de parámetros. "
            "Pasa allow_blind_eval=True solo en evaluación final."
        )

    if split == "drive_training":
        return [_drive_training_sample(i, split) for i in range(21, 41)]
    if split == "drive_train_16":
        return [_drive_training_sample(i, split) for i in DRIVE_TRAIN_IDS]
    if split == "drive_val_4":
        return [_drive_training_sample(i, split) for i in DRIVE_VAL_IDS]
    if split == "drive_test":
        return [
            RetinalSample(
                sample_id=f"{i:02d}_test",
                dataset="DRIVE",
                split=split,
                image_path=DRIVE_DIR / "test" / "images" / f"{i:02d}_test.tif",
                fov_path=DRIVE_DIR / "test" / "mask" / f"{i:02d}_test_mask.gif",
                gt_path=DRIVE_DIR / "test" / "1st_manual" / f"{i:02d}_manual1.gif",
                gt2_path=DRIVE_DIR / "test" / "2nd_manual" / f"{i:02d}_manual2.gif",
            )
            for i in range(1, 21)
        ]
    if split in {"stare_ah", "stare_vk"}:
        label_dir = "labels-ah" if split == "stare_ah" else "labels-vk"
        label_suffix = ".ah.ppm" if split == "stare_ah" else ".vk.ppm"
        img_paths = sorted((STARE_DIR / "images").glob("*.ppm"))
        return [
            RetinalSample(
                sample_id=p.stem,
                dataset="STARE",
                split=split,
                image_path=p,
                fov_path=None,
                gt_path=STARE_DIR / label_dir / f"{p.stem}{label_suffix}",
            )
            for p in img_paths
        ]

    raise ValueError(f"Split desconocido: {split}")
