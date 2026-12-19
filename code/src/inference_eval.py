import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import BrazoAConfig
from src.data_io import RetinalSample, estimate_stare_fov, load_binary_mask, load_image_bgr
from src.dataset import prepare_model_input
from src.metrics import aggregate_metrics, compute_segmentation_metrics, make_error_map
from src.unet_light import extract_ordered_patches, reconstruct_from_patches

METRIC_KEYS = ("dice", "jaccard", "sensitivity", "specificity", "accuracy")


def _compute_prob_bce_dice_loss(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    fov_mask: np.ndarray,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    smooth: float = 1.0,
) -> float:
    """Calcula la pérdida BCE + Dice en imagen completa a partir del mapa de probabilidades.

    Se evalúa estrictamente dentro del FOV para que sea consistente con BCEDiceLoss usada
    durante el entrenamiento sobre parches.
    """
    fov = fov_mask.astype(bool)
    p = np.clip(prob_map[fov].astype(np.float64), 1e-6, 1.0 - 1e-6)
    g = gt_mask[fov].astype(np.float64)

    bce = float(-np.mean(g * np.log(p) + (1.0 - g) * np.log(1.0 - p)))
    inter = float(np.sum(p * g))
    denom = float(np.sum(p) + np.sum(g))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return float(bce_weight * bce + dice_weight * (1.0 - dice))


def predict_full_image(
    model: nn.Module,
    img_hwc: np.ndarray,
    fov: np.ndarray,
    device: torch.device,
    patch_size: int = 64,
    stride: int = 32,
    batch_size: int = 64,
) -> tuple[np.ndarray, float]:
    """Ejecuta inferencia por ventana deslizante y reconstruye el mapa de probabilidad completo."""
    model.eval()
    img_chw = img_hwc.transpose(2, 0, 1).astype(np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    patches, coords, padded_shape = extract_ordered_patches(
        img_chw, patch_size=patch_size, stride=stride
    )
    prob_chunks: list[np.ndarray] = []

    # inference_mode desactiva el grafo de gradientes y reduce uso de memoria/tiempo.
    with torch.inference_mode():
        for start in range(0, len(patches), batch_size):
            batch_np = patches[start : start + batch_size]
            batch_t = torch.from_numpy(batch_np).to(device=device, non_blocking=(device.type == "cuda"))
            logits = model(batch_t)
            probs = torch.sigmoid(logits).cpu().numpy()
            prob_chunks.append(probs)

    all_probs = np.concatenate(prob_chunks, axis=0)
    prob_map = reconstruct_from_patches(
        all_probs,
        coords=coords,
        padded_shape=padded_shape,
        orig_shape=fov.shape,
    )
    # Fuerza a cero la probabilidad fuera del campo de visión (FOV).
    prob_map = np.where(fov.astype(bool), prob_map, 0.0).astype(np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return prob_map, elapsed_ms


def evaluate_model_on_split(
    model: nn.Module,
    samples: list[RetinalSample],
    mode: str,
    device: torch.device,
    pdi_config: BrazoAConfig | None = None,
    patch_size: int = 64,
    stride: int = 32,
    threshold: float = 0.5,
    batch_size: int = 64,
    save_dir: Path | None = None,
) -> tuple[list[dict[str, float | str]], dict]:
    """Evalúa un modelo sobre un conjunto de imágenes completas y guarda mapas/métricas opcionales."""
    model.eval()
    rows: list[dict[str, float | str]] = []

    if save_dir is not None:
        save_dir = Path(save_dir)
        (save_dir / "pred_masks").mkdir(parents=True, exist_ok=True)
        (save_dir / "prob_maps").mkdir(parents=True, exist_ok=True)
        (save_dir / "error_maps").mkdir(parents=True, exist_ok=True)

    for sample in samples:
        bgr = load_image_bgr(sample.image_path)
        fov = load_binary_mask(sample.fov_path) if sample.fov_path else estimate_stare_fov(bgr)
        img_hwc = prepare_model_input(bgr, fov, mode=mode, pdi_config=pdi_config)

        prob_map, elapsed_ms = predict_full_image(
            model=model,
            img_hwc=img_hwc,
            fov=fov,
            device=device,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
        )
        pred_mask = ((prob_map >= threshold) & fov).astype(np.uint8) * 255

        row: dict[str, float | str] = {
            "sample_id": sample.sample_id,
            "infer_time_ms": float(elapsed_ms),
        }

        if sample.gt_path is not None:
            gt = load_binary_mask(sample.gt_path)
            metrics = compute_segmentation_metrics(pred_mask, gt, fov)
            val_loss = _compute_prob_bce_dice_loss(prob_map, gt, fov)
            row["val_loss"] = val_loss
            row.update(metrics)

            if save_dir is not None:
                err_map = make_error_map(pred_mask, gt, fov)
                cv2.imwrite(str(save_dir / "error_maps" / f"{sample.sample_id}.png"), err_map)

        if save_dir is not None:
            prob_u8 = np.clip(np.rint(prob_map * 255.0), 0, 255).astype(np.uint8)
            cv2.imwrite(str(save_dir / "prob_maps" / f"{sample.sample_id}.png"), prob_u8)
            cv2.imwrite(str(save_dir / "pred_masks" / f"{sample.sample_id}.png"), pred_mask)

        rows.append(row)

    summary_keys = ("val_loss",) + METRIC_KEYS + ("infer_time_ms",)
    summary = {
        "mode": mode,
        "threshold": threshold,
        "n_images": len(rows),
        "metrics": aggregate_metrics(rows, keys=summary_keys),
    }

    if save_dir is not None:
        csv_path = save_dir / "metrics_per_image.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        (save_dir / "metrics_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return rows, summary


def benchmark_cpu_inference(
    model: nn.Module,
    samples: list[RetinalSample],
    mode: str,
    pdi_config: BrazoAConfig | None = None,
    patch_size: int = 64,
    stride: int = 32,
    threshold: float = 0.5,
    batch_size: int = 64,
) -> dict[str, float]:
    """Mide la latencia total por imagen en CPU (preprocesamiento + red + reconstrucción).

    Permite comparar equitativamente el costo computacional de los Brazos B y C frente
    al Brazo A clásico en una misma CPU (análisis Green Computing).
    """
    cpu_device = torch.device("cpu")
    model_cpu = model.to(cpu_device).eval()

    # Una pasada de calentamiento (warmup) excluida de la medición para evitar sesgo inicial.
    warm_sample = samples[0]
    warm_bgr = load_image_bgr(warm_sample.image_path)
    warm_fov = (
        load_binary_mask(warm_sample.fov_path)
        if warm_sample.fov_path
        else estimate_stare_fov(warm_bgr)
    )
    warm_in = prepare_model_input(warm_bgr, warm_fov, mode=mode, pdi_config=pdi_config)
    predict_full_image(
        model_cpu, warm_in, warm_fov, cpu_device, patch_size=patch_size, stride=stride, batch_size=batch_size
    )

    times_ms: list[float] = []
    for sample in samples:
        bgr = load_image_bgr(sample.image_path)
        fov = load_binary_mask(sample.fov_path) if sample.fov_path else estimate_stare_fov(bgr)

        t0 = time.perf_counter()
        img_hwc = prepare_model_input(bgr, fov, mode=mode, pdi_config=pdi_config)
        prob_map, _ = predict_full_image(
            model_cpu,
            img_hwc,
            fov,
            cpu_device,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
        )
        _ = ((prob_map >= threshold) & fov).astype(np.uint8) * 255
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}
