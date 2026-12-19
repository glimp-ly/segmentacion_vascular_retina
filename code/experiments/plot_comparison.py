import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import RESULTS_DIR

# Referencia de Brazo A (best_otsu) sobre las mismas 4 imágenes de validación (drive_val_4).
BRAZO_A_VAL4_DICE = 0.7388

# Configuración visual de los tres experimentos neuronales (color y etiqueta de leyenda).
RUNS = [
    ("brazo_B_raw", "Brazo B (RGB)", "tab:blue"),
    ("brazo_C_clahe", "Brazo C (CLAHE)", "tab:orange"),
    ("brazo_C_tophat", "Brazo C (Top-Hat)", "tab:green"),
]


def _load_history(run_name: str) -> list[dict[str, float]]:
    # Lee el historial por época generado por train.py y convierte los valores a flotantes.
    path = RESULTS_DIR / run_name / "history.csv"
    with path.open("r", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def main() -> None:
    histories = [(label, color, _load_history(run_name)) for run_name, label, color in RUNS]

    # Directorios de salida: carpeta de comparación interna y carpeta de figuras del informe.
    comp_dir = RESULTS_DIR / "comparison_B_vs_C"
    comp_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = ROOT_DIR / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    # Panel 1: curvas de pérdida (BCE + Dice); trazo discontinuo para train y sólido para validación.
    for label, color, hist in histories:
        epochs = [r["epoch"] for r in hist]
        axes[0].plot(
            epochs,
            [r["train_loss"] for r in hist],
            color=color,
            linestyle="--",
            alpha=0.75,
            linewidth=1.5,
            label=f"{label} - Train",
        )
        axes[0].plot(
            epochs,
            [r["val_loss"] for r in hist],
            color=color,
            linewidth=2.0,
            label=f"{label} - Val",
        )
    axes[0].set_title("Curvas de pérdida (BCE + Dice)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, ncol=1, loc="upper right")

    # Panel 2: evolución del Coeficiente Dice en validación frente al umbral clásico (Brazo A).
    for label, color, hist in histories:
        epochs = [r["epoch"] for r in hist]
        axes[1].plot(
            epochs,
            [r["val_dice"] for r in hist],
            color=color,
            linewidth=2.0,
            label=label,
        )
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
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_paths = [
        comp_dir / "training_curves_B_vs_C.png",
        figures_dir / "fig1_training_curves.png",
    ]
    for out_path in out_paths:
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        print(f"[OK] Gráfica comparativa guardada en {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
