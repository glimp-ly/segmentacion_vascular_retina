import numpy as np


def _to_bool(mask: np.ndarray) -> np.ndarray:
    if mask.dtype == bool:
        return mask
    return mask > 127


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    fov_mask: np.ndarray,
) -> dict[str, float]:
    fov = _to_bool(fov_mask)
    pred = _to_bool(pred_mask)[fov]
    gt = _to_bool(gt_mask)[fov]

    tp = int(np.sum(pred & gt))
    tn = int(np.sum((~pred) & (~gt)))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))

    dice_denom = 2 * tp + fp + fn
    iou_denom = tp + fp + fn
    sens_denom = tp + fn
    spec_denom = tn + fp
    total = tp + tn + fp + fn

    return {
        "dice": (2.0 * tp / dice_denom) if dice_denom > 0 else 0.0,
        "jaccard": (float(tp) / iou_denom) if iou_denom > 0 else 0.0,
        "sensitivity": (float(tp) / sens_denom) if sens_denom > 0 else 0.0,
        "specificity": (float(tn) / spec_denom) if spec_denom > 0 else 0.0,
        "accuracy": (float(tp + tn) / total) if total > 0 else 0.0,
    }


def aggregate_metrics(
    rows: list[dict[str, float]],
    keys: tuple[str, ...] = ("dice", "jaccard", "sensitivity", "specificity", "accuracy"),
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(r[key]) for r in rows if key in r]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
        }
    return summary


def make_error_map(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    fov_mask: np.ndarray,
) -> np.ndarray:
    fov = _to_bool(fov_mask)
    pred = _to_bool(pred_mask) & fov
    gt = _to_bool(gt_mask) & fov

    canvas = np.zeros((*fov.shape, 3), dtype=np.uint8)
    canvas[pred & gt] = (0, 220, 0)        # tp: verde
    canvas[pred & (~gt)] = (0, 0, 230)     # fp: rojo
    canvas[(~pred) & gt] = (230, 80, 0)    # fn: azul
    return canvas
