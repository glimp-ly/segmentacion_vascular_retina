import csv
import itertools
import json
from pathlib import Path
import sys
import time

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.classic_pdi import (
    apply_threshold_fov,
    compute_pre_threshold_stages,
    postprocess_mask,
    run_brazo_a,
)
from src.config import BrazoAConfig, DRIVE_TRAIN_IDS, DRIVE_VAL_IDS, GLOBAL_SEED, RESULTS_DIR
from src.data_io import get_samples, load_binary_mask, load_image_bgr
from src.metrics import aggregate_metrics, compute_segmentation_metrics

TRAIN_SET = {f"{i:02d}_training" for i in DRIVE_TRAIN_IDS}
VAL_SET = {f"{i:02d}_training" for i in DRIVE_VAL_IDS}
METRIC_KEYS = ("dice", "jaccard", "sensitivity", "specificity", "accuracy")


def evaluate_legacy_baseline(
    loaded: list[tuple[str, object, object, object]],
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for method in ("otsu", "kapur"):
        cfg = BrazoAConfig(
            pad_fov=False,
            clip_limit=6.0,
            tile_grid_size=(16, 16),
            gaussian_ksize=3,
            gaussian_sigma=0.8,
            tophat_ksize=15,
            tophat_shape="ellipse",
            threshold_method=method,
            min_area=0,
            morph_open_ksize=0,
            fov_erode_px=0,
        )
        rows_all, rows_tr, rows_val = [], [], []
        for sid, bgr, fov, gt in loaded:
            stages, info = run_brazo_a(bgr, fov, cfg)
            m = compute_segmentation_metrics(stages["08_final_mask"], gt, fov)
            m["cpu_time_ms"] = float(info["cpu_time_ms"])
            rows_all.append(m)
            (rows_tr if sid in TRAIN_SET else rows_val).append(m)

        results[f"legacy_{method}"] = {
            "config": cfg.to_dict(),
            "all_20": aggregate_metrics(rows_all, METRIC_KEYS + ("cpu_time_ms",)),
            "train_16": aggregate_metrics(rows_tr, METRIC_KEYS),
            "val_4": aggregate_metrics(rows_val, METRIC_KEYS),
        }
    return results


def main() -> None:
    t_start = time.perf_counter()
    # Regla metodológica: SOLO DRIVE/training se usa para selección de parámetros.
    samples = get_samples("drive_training", allow_blind_eval=False)
    loaded = [
        (
            s.sample_id,
            load_image_bgr(s.image_path),
            load_binary_mask(s.fov_path),
            load_binary_mask(s.gt_path),
        )
        for s in samples
    ]

    out_dir = RESULTS_DIR / "brazo_A" / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cargadas {len(loaded)} imágenes de DRIVE/training (seed={GLOBAL_SEED}).")
    print("Evaluando baseline legado (sin padding FOV, clip=6.0, tile=16x16, sin post-proc)...")
    baseline = evaluate_legacy_baseline(loaded)
    for name, data in baseline.items():
        d_all = data["all_20"]["dice"]["mean"]
        d_tr = data["train_16"]["dice"]["mean"]
        d_val = data["val_4"]["dice"]["mean"]
        print(f"  {name:14s} -> all_20 Dice={d_all:.4f} | train_16={d_tr:.4f} | val_4={d_val:.4f}")

    clip_limits = (2.0, 4.0, 6.0, 8.0)
    tile_grids = ((8, 8), (16, 16))
    gaussian_sigmas = (0.6, 0.8)
    tophat_ksizes = (9, 11, 15, 19)
    thresholds = ("otsu", "kapur")
    min_areas = (0, 20, 40, 80)
    fov_erodes = (0, 2)

    grid_rows: list[dict] = []
    best_by_method: dict[str, tuple[float, dict, BrazoAConfig]] = {}

    pre_combos = list(itertools.product(clip_limits, tile_grids, gaussian_sigmas, tophat_ksizes))
    print(f"\nExplorando {len(pre_combos)} combinaciones pre-umbral x {len(thresholds)*len(min_areas)*len(fov_erodes)} post-umbral...")

    for clip_limit, tile_grid, sigma, th_ksize in pre_combos:
        pre_cfg = BrazoAConfig(
            pad_fov=True,
            pad_iterations=20,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid,
            gaussian_ksize=3,
            gaussian_sigma=sigma,
            tophat_ksize=th_ksize,
            tophat_shape="ellipse",
        )
        tophats = [
            (sid, compute_pre_threshold_stages(bgr, fov, pre_cfg)["06_tophat"], fov, gt)
            for sid, bgr, fov, gt in loaded
        ]

        for method in thresholds:
            thresh_masks = [
                (sid, apply_threshold_fov(th, fov, method)[0], fov, gt)
                for sid, th, fov, gt in tophats
            ]
            for min_area, fov_erode in itertools.product(min_areas, fov_erodes):
                rows_all, rows_tr, rows_val = [], [], []
                for sid, tmask, fov, gt in thresh_masks:
                    final = postprocess_mask(
                        tmask,
                        fov,
                        min_area=min_area,
                        morph_open_ksize=0,
                        fov_erode_px=fov_erode,
                    )
                    m = compute_segmentation_metrics(final, gt, fov)
                    rows_all.append(m)
                    (rows_tr if sid in TRAIN_SET else rows_val).append(m)

                agg_all = aggregate_metrics(rows_all, METRIC_KEYS)
                agg_tr = aggregate_metrics(rows_tr, METRIC_KEYS)
                agg_val = aggregate_metrics(rows_val, METRIC_KEYS)

                record = {
                    "threshold_method": method,
                    "pad_fov": True,
                    "pad_iterations": 20,
                    "clip_limit": clip_limit,
                    "tile_grid": tile_grid[0],
                    "gaussian_ksize": 3,
                    "gaussian_sigma": sigma,
                    "tophat_ksize": th_ksize,
                    "min_area": min_area,
                    "fov_erode_px": fov_erode,
                    "all_20_dice": agg_all["dice"]["mean"],
                    "all_20_dice_std": agg_all["dice"]["std"],
                    "all_20_jaccard": agg_all["jaccard"]["mean"],
                    "all_20_sens": agg_all["sensitivity"]["mean"],
                    "all_20_spec": agg_all["specificity"]["mean"],
                    "train_16_dice": agg_tr["dice"]["mean"],
                    "val_4_dice": agg_val["dice"]["mean"],
                }
                grid_rows.append(record)

                score = agg_all["dice"]["mean"]
                if method not in best_by_method or score > best_by_method[method][0]:
                    best_cfg = BrazoAConfig(
                        pad_fov=True,
                        pad_iterations=20,
                        clip_limit=clip_limit,
                        tile_grid_size=tile_grid,
                        gaussian_ksize=3,
                        gaussian_sigma=sigma,
                        tophat_ksize=th_ksize,
                        tophat_shape="ellipse",
                        threshold_method=method,
                        min_area=min_area,
                        morph_open_ksize=0,
                        fov_erode_px=fov_erode,
                    )
                    best_by_method[method] = (
                        score,
                        {"all_20": agg_all, "train_16": agg_tr, "val_4": agg_val},
                        best_cfg,
                    )

    grid_rows.sort(key=lambda r: r["all_20_dice"], reverse=True)
    csv_path = out_dir / "grid_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        writer.writeheader()
        writer.writerows(grid_rows)

    comparison = {
        "seed": GLOBAL_SEED,
        "split_used": "drive_training (DRIVE/test y STARE bloqueados)",
        "train_ids": list(DRIVE_TRAIN_IDS),
        "val_ids": list(DRIVE_VAL_IDS),
        "n_grid_configs": len(grid_rows),
        "baseline": baseline,
        "best": {},
    }

    print("\nMejores configuraciones encontradas (ranking por all_20 Dice en DRIVE/training):")
    for method in ("otsu", "kapur"):
        _, metrics_bundle, best_cfg = best_by_method[method]
        best_cfg.save_json(out_dir / f"best_{method}_config.json")
        comparison["best"][f"best_{method}"] = {
            "config": best_cfg.to_dict(),
            **metrics_bundle,
        }
        b_dice = baseline[f"legacy_{method}"]["all_20"]["dice"]["mean"]
        n_dice = metrics_bundle["all_20"]["dice"]["mean"]
        delta = (n_dice - b_dice) * 100.0
        print(
            f"  best_{method:5s}: all_20 Dice={n_dice:.4f} (Δ={delta:+.2f} pts vs legado) "
            f"| train_16={metrics_bundle['train_16']['dice']['mean']:.4f} "
            f"| val_4={metrics_bundle['val_4']['dice']['mean']:.4f}"
        )
        print(f"    -> {best_cfg.to_dict()}")

    (out_dir / "baseline_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    print(f"\n[OK] Tuning finalizado en {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
