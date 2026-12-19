import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import RESULTS_DIR

# Referencia de Brazo A (best_otsu) sobre las mismas 4 imágenes de validación (drive_val_4).
BRAZO_A_VAL4_DICE = 0.7388


def _load_history(run_name: str) -> list[dict[str, float]]:
    path = RESULTS_DIR / run_name / "history.csv"
    with path.open("r", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main() -> None:
    hist_b = _load_history("brazo_B_raw")
    hist_c = _load_history("brazo_C_clahe")

    ep_b = [r["epoch"] for r in hist_b]
    ep_c = [r["epoch"] for r in hist_c]

    out_dir = RESULTS_DIR / "comparison_B_vs_C"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Panel 1: comparación de velocidad de convergencia (Loss de entrenamiento y validación).
    axes[0].plot(ep_b, [r["train_loss"] for r in hist_b], color="tab:blue", linestyle="--", alpha=0.8, label="Brazo B (RGB) - Train")
    axes[0].plot(ep_b, [r["val_loss"] for r in hist_b], color="tab:blue", linewidth=2, label="Brazo B (RGB) - Val")
    axes[0].plot(ep_c, [r["train_loss"] for r in hist_c], color="tab:orange", linestyle="--", alpha=0.8, label="Brazo C (CLAHE) - Train")
    axes[0].plot(ep_c, [r["val_loss"] for r in hist_c], color="tab:orange", linewidth=2, label="Brazo C (CLAHE) - Val")
    axes[0].set_title("Curvas de pérdida (BCE + Dice)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: comparación de Coeficiente Dice en validación frente a la línea base del Brazo A.
    axes[1].plot(ep_b, [r["val_dice"] for r in hist_b], color="tab:blue", linewidth=2, label="Brazo B (RGB)")
    axes[1].plot(ep_c, [r["val_dice"] for r in hist_c], color="tab:orange", linewidth=2, label="Brazo C (CLAHE)")
    axes[1].axhline(
        BRAZO_A_VAL4_DICE,
        color="tab:gray",
        linestyle=":",
        linewidth=1.8,
        label=f"Brazo A best_otsu ({BRAZO_A_VAL4_DICE:.4f})",
    )
    axes[1].set_title("Coeficiente Dice en validación (DRIVE val_4)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0.50, 0.90)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "training_curves_B_vs_C.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Gráfica comparativa guardada en {out_path}")


if __name__ == "__main__":
    main()
