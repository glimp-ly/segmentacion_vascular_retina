import argparse
import csv
import json
from pathlib import Path
import sys

import cv2

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.classic_pdi import run_brazo_a
from src.config import BrazoAConfig, GLOBAL_SEED, RESULTS_DIR
from src.data_io import estimate_stare_fov, get_samples, load_binary_mask, load_image_bgr
from src.metrics import aggregate_metrics, compute_segmentation_metrics, make_error_map

SPLIT_CHOICES = (
    "drive_training",
    "drive_train_16",
    "drive_val_4",
    "drive_test",
    "stare_ah",
    "stare_vk",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el pipeline completo del Brazo A (PDI clásico)."
    )
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="drive_training")
    parser.add_argument(
        "--unlock-blind-eval",
        action="store_true",
        help="Requerido para evaluar en drive_test o stare_* (solo evaluación final).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Archivo JSON de configuración.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--clip-limit", type=float, default=None)
    parser.add_argument("--tile-grid", type=int, default=None)
    parser.add_argument("--gaussian-ksize", type=int, default=None)
    parser.add_argument("--gaussian-sigma", type=float, default=None)
    parser.add_argument("--tophat-ksize", type=int, default=None)
    parser.add_argument("--tophat-shape", choices=("ellipse", "rect"), default=None)
    parser.add_argument("--threshold", choices=("otsu", "kapur"), default=None)
    parser.add_argument("--min-area", type=int, default=None)
    parser.add_argument("--morph-open", type=int, default=None)
    parser.add_argument("--fov-erode", type=int, default=None)
    parser.add_argument("--no-pad-fov", action="store_true")
    parser.add_argument("--no-save-stages", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BrazoAConfig:
    cfg = BrazoAConfig.from_json(args.config) if args.config else BrazoAConfig()
    if args.clip_limit is not None:
        cfg.clip_limit = args.clip_limit
    if args.tile_grid is not None:
        cfg.tile_grid_size = (args.tile_grid, args.tile_grid)
    if args.gaussian_ksize is not None:
        cfg.gaussian_ksize = args.gaussian_ksize
    if args.gaussian_sigma is not None:
        cfg.gaussian_sigma = args.gaussian_sigma
    if args.tophat_ksize is not None:
        cfg.tophat_ksize = args.tophat_ksize
    if args.tophat_shape is not None:
        cfg.tophat_shape = args.tophat_shape
    if args.threshold is not None:
        cfg.threshold_method = args.threshold
    if args.min_area is not None:
        cfg.min_area = args.min_area
    if args.morph_open is not None:
        cfg.morph_open_ksize = args.morph_open
    if args.fov_erode is not None:
        cfg.fov_erode_px = args.fov_erode
    if args.no_pad_fov:
        cfg.pad_fov = False
    return cfg


def default_run_name(cfg: BrazoAConfig) -> str:
    pad_tag = "pad" if cfg.pad_fov else "nopad"
    return (
        f"{cfg.threshold_method}_clip{cfg.clip_limit}_t{cfg.tile_grid_size[0]}"
        f"_th{cfg.tophat_ksize}_{pad_tag}"
    )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    samples = get_samples(args.split, allow_blind_eval=args.unlock_blind_eval)

    run_name = args.run_name or default_run_name(cfg)
    out_dir = RESULTS_DIR / "brazo_A" / run_name / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_name": run_name,
        "split": args.split,
        "seed": GLOBAL_SEED,
        "n_images": len(samples),
        "config": cfg.to_dict(),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    save_stages = not args.no_save_stages
    rows: list[dict[str, float | int | str]] = []

    for sample in samples:
        bgr = load_image_bgr(sample.image_path)
        fov = load_binary_mask(sample.fov_path) if sample.fov_path else estimate_stare_fov(bgr)
        stages, info = run_brazo_a(bgr, fov, cfg)

        row: dict[str, float | int | str] = {
            "sample_id": sample.sample_id,
            "threshold_value": int(info["threshold_value"]),
            "cpu_time_ms": float(info["cpu_time_ms"]),
        }

        if sample.gt_path is not None:
            gt = load_binary_mask(sample.gt_path)
            metrics = compute_segmentation_metrics(stages["08_final_mask"], gt, fov)
            row.update(metrics)
            if save_stages:
                err_dir = out_dir / "09_error_maps"
                err_dir.mkdir(parents=True, exist_ok=True)
                err_map = make_error_map(stages["08_final_mask"], gt, fov)
                cv2.imwrite(str(err_dir / f"{sample.sample_id}.png"), err_map)

        if save_stages:
            for stage_name, img in stages.items():
                stage_dir = out_dir / stage_name
                stage_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(stage_dir / f"{sample.sample_id}.png"), img)

        rows.append(row)

    csv_path = out_dir / "metrics_per_image.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = ("dice", "jaccard", "sensitivity", "specificity", "accuracy", "cpu_time_ms")
    summary = {
        "run_name": run_name,
        "split": args.split,
        "n_images": len(rows),
        "metrics": aggregate_metrics(rows, keys=metric_keys),
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[OK] Resultados guardados en {out_dir}")
    for key, stats in summary["metrics"].items():
        if key == "cpu_time_ms":
            print(f"  {key:12s}: {stats['mean']:.2f} +/- {stats['std']:.2f} ms")
        else:
            print(f"  {key:12s}: {stats['mean']:.4f} +/- {stats['std']:.4f}")


if __name__ == "__main__":
    main()
