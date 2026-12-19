import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import BrazoAConfig, GLOBAL_SEED, RESULTS_DIR
from src.data_io import get_samples
from src.dataset import AugmentationConfig, RetinalPatchDataset, seed_everything
from src.inference_eval import benchmark_cpu_inference, evaluate_model_on_split
from src.losses import BCEDiceLoss
from src.unet_light import MiniUNet, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Script único y controlado para entrenar Brazo B (raw) y Brazo C (clahe/tophat)."
    )
    parser.add_argument("--mode", choices=("raw", "clahe", "tophat"), required=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--patches-per-image", type=int, default=400)
    parser.add_argument("--base-filters", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--clahe-tile", type=int, default=8)
    parser.add_argument("--seed", type=int, default=GLOBAL_SEED)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def _default_run_name(mode: str) -> str:
    if mode == "raw":
        return "brazo_B_raw"
    return f"brazo_C_{mode}"


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def _plot_training_curves(history: list[dict[str, float]], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_dice = [h["val_dice"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, tr_loss, label="Train Loss", linewidth=2)
    axes[0].plot(epochs, va_loss, label="Val Loss", linewidth=2)
    axes[0].set_title(f"{title} — Pérdida (BCE + Dice)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, va_dice, color="tab:green", label="Val Dice", linewidth=2)
    best_idx = int(np.argmax(va_dice))
    axes[1].scatter(
        [epochs[best_idx]],
        [va_dice[best_idx]],
        color="tab:red",
        zorder=5,
        label=f"Mejor: {va_dice[best_idx]:.4f} (ép. {int(epochs[best_idx])})",
    )
    axes[1].set_title(f"{title} — Coeficiente Dice (DRIVE val_4)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = _resolve_device(args.device)
    use_amp = device.type == "cuda"

    run_name = args.run_name or _default_run_name(args.mode)
    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pdi_cfg = BrazoAConfig(
        pad_fov=True,
        pad_iterations=20,
        clip_limit=args.clahe_clip,
        tile_grid_size=(args.clahe_tile, args.clahe_tile),
    )

    aug_cfg = AugmentationConfig(enable=True)
    train_ds = RetinalPatchDataset(
        split="drive_train_16",
        mode=args.mode,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        aug=aug_cfg,
        pdi_config=pdi_cfg,
        seed=args.seed,
        allow_blind_eval=False,
    )
    val_samples = get_samples("drive_val_4", allow_blind_eval=False)

    dl_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_worker_init_fn,
        generator=dl_gen,
        persistent_workers=(args.num_workers > 0),
    )

    in_channels = 3 if args.mode == "raw" else 1
    model = MiniUNet(
        in_channels=in_channels,
        out_channels=1,
        base_filters=args.base_filters,
        dropout=args.dropout,
    ).to(device)
    n_params = count_parameters(model)

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config_payload = {
        "run_name": run_name,
        "mode": args.mode,
        "in_channels": in_channels,
        "n_params": n_params,
        "seed": args.seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "use_amp": use_amp,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patch_size": args.patch_size,
        "stride": args.stride,
        "patches_per_image": args.patches_per_image,
        "train_samples": train_ds.sample_ids,
        "val_samples": [s.sample_id for s in val_samples],
        "pdi_config": pdi_cfg.to_dict(),
    }
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print(
        f"iniciando {run_name} | mode={args.mode} | params={n_params:,} | "
        f"device={device} | amp={use_amp} | epochs={args.epochs} | patches/ep={len(train_ds)}"
    )

    history: list[dict[str, float]] = []
    best_val_dice = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for img_t, gt_t, fov_t in train_loader:
            img_t = img_t.to(device=device, non_blocking=True)
            gt_t = gt_t.to(device=device, non_blocking=True)
            fov_t = fov_t.to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(img_t)
                loss = criterion(logits, gt_t, fov_t)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)

        _, val_summary = evaluate_model_on_split(
            model=model,
            samples=val_samples,
            mode=args.mode,
            device=device,
            pdi_config=pdi_cfg,
            patch_size=args.patch_size,
            stride=args.stride,
            threshold=0.5,
            batch_size=64,
            save_dir=None,
        )
        vm = val_summary["metrics"]
        val_dice = vm["dice"]["mean"]
        epoch_time = time.perf_counter() - t_ep
        current_lr = optimizer.param_groups[0]["lr"]

        rec = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val_loss": vm["val_loss"]["mean"],
            "val_dice": val_dice,
            "val_jaccard": vm["jaccard"]["mean"],
            "val_sensitivity": vm["sensitivity"]["mean"],
            "val_specificity": vm["specificity"]["mean"],
            "val_accuracy": vm["accuracy"]["mean"],
            "epoch_time_s": epoch_time,
        }
        history.append(rec)

        improved = ""
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config_payload,
                    "epoch": epoch,
                    "val_dice": best_val_dice,
                },
                out_dir / "best_model.pth",
            )
            improved = " *"

        print(
            f"ep {epoch:02d}/{args.epochs} | lr={current_lr:.2e} | "
            f"tr_loss={train_loss:.4f} | va_loss={rec['val_loss']:.4f} | "
            f"va_dice={val_dice:.4f} | va_sens={rec['val_sensitivity']:.4f} | "
            f"va_spec={rec['val_specificity']:.4f} | {epoch_time:.1f}s{improved}",
            flush=True,
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config_payload,
            "epoch": args.epochs,
            "val_dice": history[-1]["val_dice"],
        },
        out_dir / "last_model.pth",
    )

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    _plot_training_curves(history, out_dir / "training_curves.png", title=run_name)

    best_ckpt = torch.load(out_dir / "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    val_eval_dir = out_dir / "val_eval"
    _, best_summary = evaluate_model_on_split(
        model=model,
        samples=val_samples,
        mode=args.mode,
        device=device,
        pdi_config=pdi_cfg,
        patch_size=args.patch_size,
        stride=args.stride,
        threshold=0.5,
        batch_size=64,
        save_dir=val_eval_dir,
    )

    print("\nmidiendo tiempo promedio en cpu...")
    cpu_bench = benchmark_cpu_inference(
        model=model,
        samples=val_samples,
        mode=args.mode,
        pdi_config=pdi_cfg,
        patch_size=args.patch_size,
        stride=args.stride,
        threshold=0.5,
        batch_size=64,
    )
    best_summary["best_epoch"] = best_epoch
    best_summary["cpu_benchmark_ms"] = cpu_bench
    (val_eval_dir / "metrics_summary.json").write_text(
        json.dumps(best_summary, indent=2), encoding="utf-8"
    )

    print(f"\n{run_name} terminado | mejor epoca={best_epoch} | resultados en {out_dir}")
    for key in ("dice", "jaccard", "sensitivity", "specificity", "accuracy"):
        st = best_summary["metrics"][key]
        print(f"  {key:12s}: {st['mean']:.4f} +/- {st['std']:.4f}")
    print(f"  cpu_time_ms : {cpu_bench['mean']:.1f} +/- {cpu_bench['std']:.1f} ms")


if __name__ == "__main__":
    main()
