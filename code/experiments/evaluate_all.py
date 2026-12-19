import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import matplotlib

# Backend sin interfaz gráfica para exportar figuras en servidores y terminales.
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

# Asegura que los módulos de code/src/ se resuelvan desde cualquier directorio de trabajo.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.classic_pdi import run_brazo_a
from src.config import BrazoAConfig, RESULTS_DIR
from src.data_io import RetinalSample, estimate_stare_fov, get_samples, load_binary_mask, load_image_bgr
from src.inference_eval import benchmark_cpu_inference, evaluate_model_on_split
from src.metrics import aggregate_metrics, compute_segmentation_metrics, make_error_map
from src.unet_light import MiniUNet, count_parameters

PROJECT_DIR = CODE_DIR.parent
FIGURES_DIR = PROJECT_DIR / "figures"
FINAL_EVAL_DIR = RESULTS_DIR / "final_eval"

BLIND_SPLITS = ("drive_test", "stare_ah", "stare_vk")
METRIC_KEYS = ("dice", "jaccard", "sensitivity", "specificity", "accuracy")

CLASSIC_ARMS: dict[str, Path] = {
    "brazo_A_otsu": RESULTS_DIR / "brazo_A" / "tuning" / "best_otsu_config.json",
    "brazo_A_kapur": RESULTS_DIR / "brazo_A" / "tuning" / "best_kapur_config.json",
}

NEURAL_ARMS: dict[str, Path] = {
    "brazo_B_raw": RESULTS_DIR / "brazo_B_raw" / "best_model.pth",
    "brazo_C_clahe": RESULTS_DIR / "brazo_C_clahe" / "best_model.pth",
    "brazo_C_tophat": RESULTS_DIR / "brazo_C_tophat" / "best_model.pth",
}

FIGURE_ARMS: tuple[tuple[str, str], ...] = (
    ("brazo_A_otsu", "Brazo A (Otsu)"),
    ("brazo_B_raw", "Brazo B (RGB)"),
    ("brazo_C_clahe", "Brazo C (CLAHE)"),
    ("brazo_C_tophat", "Brazo C (Top-Hat)"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluación final ciega unificada de los 5 modelos (Brazos A, B y C) "
            "en DRIVE/test, STARE (ah) y STARE (vk)."
        )
    )
    parser.add_argument(
        "--unlock-blind-eval",
        action="store_true",
        help="Requerido explícitamente para desbloquear DRIVE/test y STARE.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo de inferencia para los modelos neuronales.",
    )
    parser.add_argument(
        "--skip-cpu-bench",
        action="store_true",
        default=False,
        help="Omite la medición de latencia en CPU sobre las 20 imágenes de drive_test.",
    )
    return parser.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def _load_sample_fov(sample: RetinalSample, bgr: np.ndarray) -> np.ndarray:
    """Usa el FOV oficial en DRIVE y el estimador morfológico en STARE."""
    return load_binary_mask(sample.fov_path) if sample.fov_path else estimate_stare_fov(bgr)


def load_neural_arm(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[MiniUNet, dict, BrazoAConfig, int | None, int]:
    """Reconstruye MiniUNet y su configuración PDI desde un checkpoint entrenado."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint no encontrado: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    # train.py no persiste base_filters ni dropout en config.json; usa los defaults del experimento.
    model = MiniUNet(
        in_channels=cfg["in_channels"],
        out_channels=1,
        base_filters=cfg.get("base_filters", 24),
        dropout=cfg.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pdi_dict = dict(cfg["pdi_config"])
    pdi_dict["tile_grid_size"] = tuple(pdi_dict["tile_grid_size"])
    pdi_cfg = BrazoAConfig(**pdi_dict)

    return model, cfg, pdi_cfg, ckpt.get("epoch"), count_parameters(model)


def evaluate_classic_arm_on_split(
    arm_name: str,
    pdi_cfg: BrazoAConfig,
    samples: list[RetinalSample],
    save_dir: Path,
) -> tuple[list[dict[str, float | int | str]], dict]:
    """Evalúa un pipeline clásico (Brazo A) bajo la misma evaluación oficial dentro del FOV."""
    (save_dir / "pred_masks").mkdir(parents=True, exist_ok=True)
    (save_dir / "error_maps").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str]] = []
    for sample in samples:
        bgr = load_image_bgr(sample.image_path)
        fov = _load_sample_fov(sample, bgr)
        stages, info = run_brazo_a(bgr, fov, pdi_cfg)
        pred_mask = stages["08_final_mask"]

        row: dict[str, float | int | str] = {
            "sample_id": sample.sample_id,
            "threshold_value": int(info["threshold_value"]),
            "cpu_time_ms": float(info["cpu_time_ms"]),
        }
        if sample.gt_path is not None:
            gt = load_binary_mask(sample.gt_path)
            row.update(compute_segmentation_metrics(pred_mask, gt, fov))
            err_map = make_error_map(pred_mask, gt, fov)
            cv2.imwrite(str(save_dir / "error_maps" / f"{sample.sample_id}.png"), err_map)

        cv2.imwrite(str(save_dir / "pred_masks" / f"{sample.sample_id}.png"), pred_mask)
        rows.append(row)

    with (save_dir / "metrics_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "arm": arm_name,
        "mode": pdi_cfg.threshold_method,
        "n_images": len(rows),
        "metrics": aggregate_metrics(rows, keys=METRIC_KEYS + ("cpu_time_ms",)),
    }
    (save_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return rows, summary


def benchmark_classic_cpu_inference(
    pdi_cfg: BrazoAConfig,
    samples: list[RetinalSample],
) -> dict[str, float]:
    """Mide latencia CPU extremo a extremo del Brazo A (1 imagen de warmup excluida)."""
    warm_bgr = load_image_bgr(samples[0].image_path)
    warm_fov = _load_sample_fov(samples[0], warm_bgr)
    run_brazo_a(warm_bgr, warm_fov, pdi_cfg)

    times_ms: list[float] = []
    for sample in samples:
        bgr = load_image_bgr(sample.image_path)
        fov = _load_sample_fov(sample, bgr)
        t0 = time.perf_counter()
        run_brazo_a(bgr, fov, pdi_cfg)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def compute_observer_reference(
    primary_samples: list[RetinalSample],
    use_gt2: bool = True,
    secondary_samples: list[RetinalSample] | None = None,
) -> dict:
    """Calcula métricas de referencia inter-observador dentro del mismo FOV."""
    rows: list[dict[str, float]] = []
    pairs = (
        zip(primary_samples, primary_samples)
        if use_gt2
        else zip(primary_samples, secondary_samples or [])
    )
    for primary, secondary in pairs:
        ref_path = primary.gt2_path if use_gt2 else secondary.gt_path
        if primary.gt_path is None or ref_path is None:
            continue
        bgr = load_image_bgr(primary.image_path)
        fov = _load_sample_fov(primary, bgr)
        gt1 = load_binary_mask(primary.gt_path)
        gt2 = load_binary_mask(ref_path)
        rows.append(compute_segmentation_metrics(gt2, gt1, fov))

    return {
        "n_images": len(rows),
        "metrics": aggregate_metrics(rows, keys=METRIC_KEYS),
    }


def _select_representative_rows(
    ref_rows: list[dict[str, float | int | str]],
) -> list[tuple[str, str]]:
    """Selecciona retinas representativas (mejor, mediana y más difícil) según Dice."""
    sorted_rows = sorted(ref_rows, key=lambda r: float(r["dice"]))
    return [
        ("Mejor", str(sorted_rows[-1]["sample_id"])),
        ("Mediana", str(sorted_rows[len(sorted_rows) // 2]["sample_id"])),
        ("Más difícil", str(sorted_rows[0]["sample_id"])),
    ]


def build_qualitative_grid(
    split: str,
    samples: list[RetinalSample],
    dice_by_arm: dict[str, dict[str, float]],
    out_path: Path,
    title: str,
) -> None:
    """Exporta cuadrícula 3x6 de mapas de error (TP verde, FP rojo, FN azul)."""
    sample_map = {s.sample_id: s for s in samples}
    ref_rows = [{"sample_id": sid, "dice": d} for sid, d in dice_by_arm["brazo_A_otsu"].items()]
    selected = _select_representative_rows(ref_rows)

    fig, axes = plt.subplots(3, 6, figsize=(16.5, 8.6))
    for row_idx, (role, sample_id) in enumerate(selected):
        sample = sample_map[sample_id]
        bgr = load_image_bgr(sample.image_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fov = _load_sample_fov(sample, bgr)
        gt = (load_binary_mask(sample.gt_path) & fov).astype(np.uint8) * 255

        # Columna 0: Imagen original RGB.
        ax_rgb = axes[row_idx, 0]
        ax_rgb.imshow(rgb)
        ax_rgb.set_ylabel(f"{role}\n{sample_id}", fontsize=10, fontweight="bold")
        if row_idx == 0:
            ax_rgb.set_title("Original RGB", fontsize=11, fontweight="bold")

        # Columna 1: Máscara de referencia manual dentro del FOV.
        ax_gt = axes[row_idx, 1]
        ax_gt.imshow(gt, cmap="gray", vmin=0, vmax=255)
        if row_idx == 0:
            ax_gt.set_title("Ground Truth", fontsize=11, fontweight="bold")

        # Columnas 2-5: Mapas de error TP/FP/FN de los 4 modelos clave.
        for offset, (arm_name, col_label) in enumerate(FIGURE_ARMS):
            ax = axes[row_idx, 2 + offset]
            err_path = FINAL_EVAL_DIR / split / arm_name / "error_maps" / f"{sample_id}.png"
            err_bgr = load_image_bgr(err_path)
            err_rgb = cv2.cvtColor(err_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(err_rgb)

            dice_val = dice_by_arm[arm_name][sample_id]
            if row_idx == 0:
                ax.set_title(f"{col_label}\nDice = {dice_val:.4f}", fontsize=10, fontweight="bold")
            else:
                ax.set_title(f"Dice = {dice_val:.4f}", fontsize=10)

        for col_idx in range(6):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    legend_handles = [
        mpatches.Patch(color=(0.0, 220.0 / 255.0, 0.0), label="Verde = Acierto (TP)"),
        mpatches.Patch(color=(230.0 / 255.0, 0.0, 0.0), label="Rojo = Falso Positivo (FP)"),
        mpatches.Patch(color=(0.0, 80.0 / 255.0, 230.0 / 255.0), label="Azul = Vaso Omitido (FN)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.08, wspace=0.06, hspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _print_arm_metrics(arm_name: str, entry: dict) -> None:
    m = entry["metrics"]
    cpu = entry.get("cpu_benchmark_ms")
    cpu_str = f" | cpu={cpu['mean']:.1f}±{cpu['std']:.1f} ms" if cpu else ""
    print(
        f"  {arm_name:16s} | Dice={m['dice']['mean']:.4f}±{m['dice']['std']:.4f} "
        f"| IoU={m['jaccard']['mean']:.4f} | Sens={m['sensitivity']['mean']:.4f} "
        f"| Spec={m['specificity']['mean']:.4f} | Acc={m['accuracy']['mean']:.4f}{cpu_str}"
    )


def main() -> None:
    args = parse_args()

    # Barrera de seguridad anti-fuga: impide abrir splits de prueba sin autorización explícita.
    if not args.unlock_blind_eval:
        print(
            "ERROR: Evaluación ciega bloqueada. DRIVE/test y STARE están protegidos para evitar "
            "fuga de datos. Ejecuta nuevamente con --unlock-blind-eval únicamente para la "
            "evaluación final.",
            file=sys.stderr,
        )
        sys.exit(1)

    for arm_name, path in {**CLASSIC_ARMS, **NEURAL_ARMS}.items():
        if not path.exists():
            raise FileNotFoundError(f"Artefacto requerido faltante para {arm_name}: {path}")

    device = resolve_device(args.device)
    print(f"Dispositivo neuronal: {device} | CPU bench: {not args.skip_cpu_bench}")

    splits_data = {split: get_samples(split, allow_blind_eval=True) for split in BLIND_SPLITS}
    FINAL_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict] = {
        split: {
            "split": split,
            "n_images": len(samples),
            "device": str(device),
            "arms": {},
        }
        for split, samples in splits_data.items()
    }
    dice_maps: dict[str, dict[str, dict[str, float]]] = {split: {} for split in BLIND_SPLITS}

    # Referencia humana oficial en DRIVE/test (2do observador vs 1er observador).
    human_ref = compute_observer_reference(splits_data["drive_test"], use_gt2=True)
    human_ref["label"] = "human_2nd_observer"
    human_ref["comparison"] = "test/2nd_manual vs test/1st_manual"
    summaries["drive_test"]["human_reference"] = human_ref

    # Referencia inter-observador auxiliar en STARE (vk vs ah dentro del FOV estimado).
    stare_inter = compute_observer_reference(
        splits_data["stare_ah"],
        use_gt2=False,
        secondary_samples=splits_data["stare_vk"],
    )
    stare_inter["label"] = "stare_inter_observer"
    stare_inter["comparison"] = "labels-vk vs labels-ah"
    summaries["stare_ah"]["inter_observer_reference"] = stare_inter

    # 1. Evaluación de brazos clásicos (Brazo A: Otsu y Kapur).
    for arm_name, cfg_path in CLASSIC_ARMS.items():
        pdi_cfg = BrazoAConfig.from_json(cfg_path)
        cpu_bench: dict[str, float] | None = None
        if not args.skip_cpu_bench:
            cpu_bench = benchmark_classic_cpu_inference(pdi_cfg, splits_data["drive_test"])

        for split in BLIND_SPLITS:
            save_dir = FINAL_EVAL_DIR / split / arm_name
            rows, arm_summary = evaluate_classic_arm_on_split(
                arm_name=arm_name,
                pdi_cfg=pdi_cfg,
                samples=splits_data[split],
                save_dir=save_dir,
            )
            dice_maps[split][arm_name] = {str(r["sample_id"]): float(r["dice"]) for r in rows}

            entry: dict = {"metrics": arm_summary["metrics"]}
            if split == "drive_test" and cpu_bench is not None:
                entry["cpu_benchmark_ms"] = cpu_bench
                arm_summary["cpu_benchmark_ms"] = cpu_bench
                (save_dir / "metrics_summary.json").write_text(
                    json.dumps(arm_summary, indent=2), encoding="utf-8"
                )
            summaries[split]["arms"][arm_name] = entry

    # 2. Evaluación de brazos neuronales (Brazo B RGB, Brazo C CLAHE, Brazo C Top-Hat).
    for arm_name, ckpt_path in NEURAL_ARMS.items():
        model, cfg, pdi_cfg, best_epoch, n_params = load_neural_arm(ckpt_path, device)
        patch_size = cfg.get("patch_size", 64)
        stride = cfg.get("stride", 32)
        mode = cfg["mode"]

        drive_test_summary: dict | None = None
        for split in BLIND_SPLITS:
            save_dir = FINAL_EVAL_DIR / split / arm_name
            rows, arm_summary = evaluate_model_on_split(
                model=model,
                samples=splits_data[split],
                mode=mode,
                device=device,
                pdi_config=pdi_cfg,
                patch_size=patch_size,
                stride=stride,
                threshold=0.5,
                batch_size=64,
                save_dir=save_dir,
            )
            dice_maps[split][arm_name] = {str(r["sample_id"]): float(r["dice"]) for r in rows}

            arm_summary["arm"] = arm_name
            arm_summary["n_params"] = n_params
            arm_summary["best_epoch"] = best_epoch
            (save_dir / "metrics_summary.json").write_text(
                json.dumps(arm_summary, indent=2), encoding="utf-8"
            )

            summaries[split]["arms"][arm_name] = {
                "metrics": arm_summary["metrics"],
                "n_params": n_params,
                "best_epoch": best_epoch,
            }
            if split == "drive_test":
                drive_test_summary = arm_summary

        # El benchmark mueve el modelo a CPU, por eso se ejecuta tras evaluar todos los splits.
        if not args.skip_cpu_bench and drive_test_summary is not None:
            cpu_bench = benchmark_cpu_inference(
                model=model,
                samples=splits_data["drive_test"],
                mode=mode,
                pdi_config=pdi_cfg,
                patch_size=patch_size,
                stride=stride,
                threshold=0.5,
                batch_size=64,
            )
            drive_test_summary["cpu_benchmark_ms"] = cpu_bench
            (FINAL_EVAL_DIR / "drive_test" / arm_name / "metrics_summary.json").write_text(
                json.dumps(drive_test_summary, indent=2), encoding="utf-8"
            )
            summaries["drive_test"]["arms"][arm_name]["cpu_benchmark_ms"] = cpu_bench

    # 3. Exporta resúmenes consolidados e imprime tabla final.
    for split in BLIND_SPLITS:
        out_json = FINAL_EVAL_DIR / f"summary_{split}.json"
        out_json.write_text(json.dumps(summaries[split], indent=2), encoding="utf-8")
        print(f"\n[{split}] n={summaries[split]['n_images']} -> {out_json}")
        if split == "drive_test":
            hm = summaries[split]["human_reference"]["metrics"]
            print(
                f"  {'human_2nd_obs':16s} | Dice={hm['dice']['mean']:.4f}±{hm['dice']['std']:.4f} "
                f"| IoU={hm['jaccard']['mean']:.4f} | Sens={hm['sensitivity']['mean']:.4f} "
                f"| Spec={hm['specificity']['mean']:.4f} | Acc={hm['accuracy']['mean']:.4f}"
            )
        for arm_name, entry in summaries[split]["arms"].items():
            _print_arm_metrics(arm_name, entry)

    # 4. Figuras cualitativas comparativas (mejor, mediana y más difícil según Brazo A Otsu).
    fig2_path = FIGURES_DIR / "fig2_error_maps_drive_test.png"
    build_qualitative_grid(
        split="drive_test",
        samples=splits_data["drive_test"],
        dice_by_arm=dice_maps["drive_test"],
        out_path=fig2_path,
        title="DRIVE/test — Mapas de error representativos (ordenados por Dice de Brazo A Otsu)",
    )
    print(f"\n[OK] Figura guardada en {fig2_path}")

    fig3_path = FIGURES_DIR / "fig3_error_maps_stare.png"
    build_qualitative_grid(
        split="stare_ah",
        samples=splits_data["stare_ah"],
        dice_by_arm=dice_maps["stare_ah"],
        out_path=fig3_path,
        title="STARE (labels-ah, zero-shot) — Mapas de error representativos (por Dice de Brazo A Otsu)",
    )
    print(f"[OK] Figura guardada en {fig3_path}")


if __name__ == "__main__":
    main()
