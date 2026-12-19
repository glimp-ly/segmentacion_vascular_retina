# Artículo Científico: Segmentación vascular retiniana

Estudio comparativo en 3 brazos sobre **DRIVE** y **STARE** (validación *cross-dataset*):
- **Brazo A:** Pipeline clásico de PDI (Canal verde → Inversión → Padding FOV → CLAHE → Gaussiano → White Top-Hat → Umbralización Otsu / Kapur dentro del FOV → Post-procesamiento morfológico).
- **Brazo B:** Mini-U-Net entrenada con imágenes RGB crudas.
- **Brazo C:** Mini-U-Net entrenada con imágenes preprocesadas mediante PDI clásico.

## Estructura principal

```text
code/
├── dataset/                    # Datasets base (ignorados en Git)
│   ├── DRIVE/                  # 140 archivos (training + test con 1st/2nd_manual)
│   └── STARE/                  # 20 imágenes + labels-ah + labels-vk
├── src/
│   ├── config.py               # Rutas, semilla global (42), split 16/4 y BrazoAConfig
│   ├── data_io.py              # Carga unificada y bloqueo de drive_test/stare
│   ├── preprocessing.py        # Primitivas PDI reutilizables (Brazo A y Brazo C)
│   ├── classic_pdi.py          # Pipeline Brazo A en memoria (Otsu/Kapur FOV + cronómetro CPU)
│   ├── metrics.py              # Dice, Jaccard, Sensibilidad, Especificidad y mapas de error
│   └── load_dataset.py         # Descarga idempotente de DRIVE y STARE completos
├── experiments/
│   ├── brazo_A/
│   │   ├── tune_params.py      # Búsqueda de hiperparámetros SOLO en DRIVE/training
│   │   └── run_pipeline.py     # Ejecución reproducible y exportación de etapas/métricas
│   └── brazo_B/
└── results/                    # Salidas organizadas por brazo/experimento/split
```

## Uso rápido

1. **Descargar datasets completos (DRIVE y STARE):**
   ```bash
   ./venv_cnn/bin/python code/src/load_dataset.py
   ```

2. **Elegir parámetros del Brazo A (exclusivamente sobre `DRIVE/training`):**
   ```bash
   ./venv_cnn/bin/python code/experiments/brazo_A/tune_params.py
   ```
   Los resultados quedan en `code/results/brazo_A/tuning/` (`grid_results.csv`, `baseline_comparison.json`, `best_otsu_config.json`, `best_kapur_config.json`).

3. **Ejecutar el Brazo A con una configuración guardada:**
   ```bash
   ./venv_cnn/bin/python code/experiments/brazo_A/run_pipeline.py \
     --config code/results/brazo_A/tuning/best_otsu_config.json \
     --run-name best_otsu \
     --split drive_training
   ```
   Las salidas se guardan organizadas en `code/results/brazo_A/<run_name>/<split>/` con `config.json`, `metrics_per_image.csv`, `metrics_summary.json` y carpetas numeradas (`01_green` .. `09_error_maps`).

> **Nota anti-fuga de datos:** `drive_test`, `stare_ah` y `stare_vk` están bloqueados por defecto en `data_io.py`. Solo se desbloquean en la evaluación final pasando `--unlock-blind-eval`.
