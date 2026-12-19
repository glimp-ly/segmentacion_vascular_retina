import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

# Permite ejecutar este script desde cualquier carpeta importando módulos de code/src/.
CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import GLOBAL_SEED, RESULTS_DIR
from src.data_io import get_samples, load_binary_mask, load_image_bgr
from src.dataset import (
    AugmentationConfig,
    RetinalPatchDataset,
    apply_contrast_brightness_gamma,
    extract_augmented_patch,
    prepare_model_input,
    seed_everything,
)
from src.losses import BCEDiceLoss
from src.unet_light import (
    MiniUNet,
    count_parameters,
    extract_ordered_patches,
    reconstruct_from_patches,
)


def _to_bgr_u8(img_hwc: np.ndarray) -> np.ndarray:
    """Convierte un parche float32 [0, 1] (RGB o gris) a uint8 BGR para guardarlo con OpenCV."""
    if img_hwc.shape[2] == 1:
        g = np.clip(np.rint(img_hwc[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    rgb = np.clip(np.rint(img_hwc * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _make_tile(label: str, img_hwc: np.ndarray, gt_hw: np.ndarray, scale: int = 3) -> np.ndarray:
    """Construye una tarjeta visual mostrando el parche junto a su máscara Ground Truth."""
    img_bgr = _to_bgr_u8(img_hwc)
    gt_u8 = np.clip(np.rint(gt_hw * 255.0), 0, 255).astype(np.uint8)
    gt_bgr = cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2BGR)
    sep = np.full((img_bgr.shape[0], 2, 3), 80, dtype=np.uint8)
    pair = np.hstack([img_bgr, sep, gt_bgr])
    # Escalamos con INTER_NEAREST para inspeccionar nítidamente cada píxel de los capilares.
    pair = cv2.resize(pair, (pair.shape[1] * scale, pair.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    header = np.zeros((28, pair.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([header, pair])


def _deterministic_rot_patch(
    img_hwc: np.ndarray,
    gt: np.ndarray,
    fov: np.ndarray,
    cy: int,
    cx: int,
    patch_size: int,
    angle_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica una rotación exacta (sin azar) para previsualizar visualmente el alineamiento."""
    win_size = int(math.ceil(patch_size * math.sqrt(2.0))) + 4
    if win_size % 2 != 0:
        win_size += 1
    half = win_size // 2
    sub_img = img_hwc[cy - half : cy + half, cx - half : cx + half]
    sub_gt = gt[cy - half : cy + half, cx - half : cx + half]
    sub_fov = fov[cy - half : cy + half, cx - half : cx + half]

    mat = cv2.getRotationMatrix2D((win_size / 2.0, win_size / 2.0), angle_deg, 1.0)
    rot_img = cv2.warpAffine(sub_img, mat, (win_size, win_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if img_hwc.shape[2] == 1 and rot_img.ndim == 2:
        rot_img = rot_img[..., None]
    rot_gt = cv2.warpAffine(sub_gt, mat, (win_size, win_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rot_fov = cv2.warpAffine(sub_fov, mat, (win_size, win_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    off = (win_size - patch_size) // 2
    return (
        rot_img[off : off + patch_size, off : off + patch_size].astype(np.float32),
        rot_gt[off : off + patch_size, off : off + patch_size].astype(np.float32),
        rot_fov[off : off + patch_size, off : off + patch_size].astype(np.float32),
    )


def save_preview_strip(mode: str, out_path: Path, patch_size: int = 64) -> None:
    """Genera una cuadrícula comparativa (2x4) de los aumentos aplicados a la muestra 22_training."""
    sample = next(s for s in get_samples("drive_train_16") if s.sample_id == "22_training")
    bgr = load_image_bgr(sample.image_path)
    fov = load_binary_mask(sample.fov_path)
    gt = load_binary_mask(sample.gt_path) & fov
    img_hwc = prepare_model_input(bgr, fov, mode=mode)

    # Selecciona un vaso interior alejado del borde del FOV para que se aprecien bien las rotaciones.
    h, w = gt.shape
    ys, xs = np.where(gt[120 : h - 120, 120 : w - 120])
    idx = len(ys) // 2
    cy, cx = int(ys[idx] + 120), int(xs[idx] + 120)

    no_aug = AugmentationConfig(enable=False)
    p_orig, g_orig, f_orig = extract_augmented_patch(img_hwc, gt.astype(np.uint8), fov.astype(np.uint8), cy, cx, patch_size, np.random.default_rng(0), no_aug)
    p_p25, g_p25, _ = _deterministic_rot_patch(img_hwc, gt.astype(np.uint8), fov.astype(np.uint8), cy, cx, patch_size, 25.0)
    p_m25, g_m25, _ = _deterministic_rot_patch(img_hwc, gt.astype(np.uint8), fov.astype(np.uint8), cy, cx, patch_size, -25.0)
    p_r90 = np.rot90(p_orig, k=1, axes=(0, 1))
    g_r90 = np.rot90(g_orig, k=1, axes=(0, 1))

    # Aislamos solo contraste alto (1.30x) y bajo (0.75x) para comprobar visualmente su efecto.
    high_c_aug = AugmentationConfig(enable=True, contrast_prob=1.0, contrast_range=(1.30, 1.30), brightness_range=(0.0, 0.0), gamma_prob=0.0)
    low_c_aug = AugmentationConfig(enable=True, contrast_prob=1.0, contrast_range=(0.75, 0.75), brightness_range=(0.0, 0.0), gamma_prob=0.0)
    p_hi = apply_contrast_brightness_gamma(p_orig, f_orig, np.random.default_rng(1), high_c_aug)
    p_lo = apply_contrast_brightness_gamma(p_orig, f_orig, np.random.default_rng(2), low_c_aug)

    rand_aug = AugmentationConfig(enable=True)
    p_rn1, g_rn1, _ = extract_augmented_patch(img_hwc, gt.astype(np.uint8), fov.astype(np.uint8), cy, cx, patch_size, np.random.default_rng(11), rand_aug)
    p_rn2, g_rn2, _ = extract_augmented_patch(img_hwc, gt.astype(np.uint8), fov.astype(np.uint8), cy, cx, patch_size, np.random.default_rng(22), rand_aug)

    tiles = [
        _make_tile(f"{mode}: original", p_orig, g_orig),
        _make_tile("rot +25 deg", p_p25, g_p25),
        _make_tile("rot -25 deg", p_m25, g_m25),
        _make_tile("rot 90 deg", p_r90, g_r90),
        _make_tile("contraste 1.30x", p_hi, g_orig),
        _make_tile("contraste 0.75x", p_lo, g_orig),
        _make_tile("random aug #1", p_rn1, g_rn1),
        _make_tile("random aug #2", p_rn2, g_rn2),
    ]

    row1 = np.hstack(tiles[:4])
    row2 = np.hstack(tiles[4:])
    grid = np.vstack([row1, row2])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    seed_everything(GLOBAL_SEED)

    print("=== 1. Verificación de partición y bloqueo anti-leakage ===")
    tr_ids = {s.sample_id for s in get_samples("drive_train_16")}
    va_ids = {s.sample_id for s in get_samples("drive_val_4")}
    assert len(tr_ids) == 16 and len(va_ids) == 4
    assert tr_ids.isdisjoint(va_ids), "Fuga de datos entre train y val!"
    try:
        RetinalPatchDataset(split="drive_test", mode="raw")
        raise AssertionError("drive_test NO fue bloqueado!")
    except PermissionError:
        print("  [OK] train_16 (16) y val_4 (4) disjuntos; drive_test bloqueado.")

    print("\n=== 2. Verificación de MiniUNet y BCEDiceLoss (CPU + CUDA) ===")
    print(f"  PyTorch: {torch.__version__} | CUDA disponible: {torch.cuda.is_available()}")
    devices = ["cpu"]
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  GPU: {gpu_name}")
        devices.append("cuda")

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    for arm, in_ch in (("Brazo B (RGB)", 3), ("Brazo C (CLAHE)", 1)):
        model = MiniUNet(in_channels=in_ch, out_channels=1, base_filters=24, dropout=0.1)
        n_params = count_parameters(model)
        assert n_params < 2_000_000, f"{arm} supera 2M parámetros: {n_params}"
        print(f"  {arm}: {n_params:,} parámetros entrenables (< 2M OK)")

        for dev in devices:
            # Ejecuta un paso forward + pérdida + backward real para asegurar gradientes válidos.
            m = MiniUNet(in_channels=in_ch, out_channels=1, base_filters=24, dropout=0.1).to(dev)
            x = torch.rand(4, in_ch, 64, 64, device=dev)
            y = (torch.rand(4, 1, 64, 64, device=dev) > 0.85).float()
            fov = torch.ones(4, 1, 64, 64, device=dev)
            m.zero_grad()
            logits = m(x)
            assert logits.shape == (4, 1, 64, 64)
            loss = criterion(logits, y, fov)
            assert torch.isfinite(loss), f"Loss no finita en {arm} / {dev}"
            loss.backward()
            grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
            assert grad_norm > 0.0 and math.isfinite(grad_norm)
            print(f"    [{dev.upper()}] logits={tuple(logits.shape)} loss={loss.item():.4f} grad_sum={grad_norm:.4f} OK")

    print("\n=== 3. Verificación sliding-window (extract -> reconstruct) ===")
    synth = np.random.default_rng(GLOBAL_SEED).random((1, 584, 565), dtype=np.float32)
    patches, coords, padded_shape = extract_ordered_patches(synth, patch_size=64, stride=32)
    recon = reconstruct_from_patches(patches, coords, padded_shape, orig_shape=(584, 565))
    max_err = float(np.max(np.abs(recon - synth[0])))
    assert max_err < 1e-6, f"Error de reconstrucción demasiado alto: {max_err}"
    print(f"  [OK] {len(patches)} parches -> reconstrucción (584, 565), max_err={max_err:.2e}")

    print("\n=== 4. Verificación de RetinalPatchDataset y aumentos ===")
    for mode, expected_c in (("raw", 3), ("clahe", 1)):
        ds = RetinalPatchDataset(split="drive_train_16", mode=mode, patch_size=64, patches_per_image=400, seed=GLOBAL_SEED)
        assert len(ds) == 16 * 400
        means, stds = [], []
        for idx in range(0, 200, 10):
            img_t, gt_t, fov_t = ds[idx]
            assert img_t.shape == (expected_c, 64, 64) and gt_t.shape == (1, 64, 64) and fov_t.shape == (1, 64, 64)
            assert img_t.dtype == torch.float32 and float(img_t.min()) >= 0.0 and float(img_t.max()) <= 1.0
            assert set(torch.unique(gt_t).tolist()).issubset({0.0, 1.0})
            assert set(torch.unique(fov_t).tolist()).issubset({0.0, 1.0})
            means.append(float(img_t.mean()))
            stds.append(float(img_t.std()))
        print(
            f"  [OK] mode={mode:5s} len={len(ds)} shape=({expected_c},64,64) "
            f"mean_range=[{min(means):.3f},{max(means):.3f}] std_range=[{min(stds):.3f},{max(stds):.3f}]"
        )

    print("\n=== 5. Generando previsualizaciones de aumentos (muestra 22_training) ===")
    preview_dir = RESULTS_DIR / "brazo_BC_preview"
    for mode in ("raw", "clahe"):
        out_file = preview_dir / f"aug_preview_{mode}.png"
        save_preview_strip(mode, out_file)
        print(f"  [OK] {out_file}")

    print("\n[OK] Todas las verificaciones de Mini-U-Net y Dataset pasaron correctamente.")


if __name__ == "__main__":
    main()
