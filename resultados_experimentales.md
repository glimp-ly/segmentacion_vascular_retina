# Registro de Resultados Experimentales — Segmentación Vascular Retiniana

Documento vivo de trazabilidad científica para el estudio comparativo en **3 brazos**:
- **Brazo A:** Pipeline clásico de Procesamiento Digital de Imágenes (PDI, matemática pura sin entrenamiento).
- **Brazo B:** Arquitectura **Mini-U-Net** entrenada con imágenes **RGB crudas**.
- **Brazo C:** Arquitectura **Mini-U-Net** entrenada con imágenes **preprocesadas** (Canal Verde + Padding FOV + CLAHE calibrado).

> **Regla metodológica activa:** Todas las decisiones de diseño, ajuste de hiperparámetros y entrenamientos registrados hasta ahora se realizaron **exclusivamente sobre `DRIVE/training`**. Los conjuntos **`DRIVE/test`** y **`STARE`** permanecen bloqueados por código hasta la evaluación ciega final.

---

## 1. Entorno Computacional y Software

### Hardware
- **Sistema operativo:** Linux
- **CPU (perfilado *Green Computing*):** `AMD Ryzen AI 7 350 w/ Radeon 860M` (16 hilos)
- **GPU (entrenamiento):** `NVIDIA GeForce RTX 5070 Laptop GPU` (8151 MiB VRAM, driver `620.85.02`, CUDA UMD `13.5`)

### Entornos de ejecución
| Entorno | Uso principal | Versiones clave |
| :--- | :--- | :--- |
| **`dev-science`** (conda) | Entrenamiento, validación, curvas y *benchmark* CPU de **Brazos B y C** | Python `3.11.18`, PyTorch `2.11.0+cu128`, OpenCV `5.1.0.95`, NumPy `2.4.6`, Matplotlib `3.11.2`, SciPy `1.17.1` |
| **`venv_cnn`** (venv) | Descarga de datasets, pruebas y ajuste del **Brazo A** | Python `3.14.10`, OpenCV `5.1.0.95`, NumPy `2.5.5`, `requests`, `kagglehub` |

*(Nota: se reutilizó `dev-science` para los Brazos B y C porque ya disponía de PyTorch compilado con CUDA 12.8 y funcional en la GPU RTX 5070 Blackwell.)*

---

## 2. Datasets Base y Verificación de Autenticidad

La descarga reproducible e idempotente se realiza mediante `code/src/load_dataset.py`.

### DRIVE completo (`code/dataset/DRIVE/`, 140 archivos, `565 × 584` px)
- **Estructura:**
  - `training/`: `images/` (20 `.tif`), `mask/` (20 `.gif` FOV), `1st_manual/` (20 `.gif` Ground Truth).
  - `test/`: `images/` (20 `.tif`), `mask/` (20 `.gif` FOV), `1st_manual/` (20 `.gif`), `2nd_manual/` (20 `.gif`).
- **Verificación:**
  - **SHA-256 vs. copia previa de Kaggle:** `100/100` coincidencias exactas.
  - **Dimensiones y formato:** 40/40 imágenes `(584, 565, 3)` `uint8`; 80/80 máscaras `mask` y `1st_manual` estrictamente `{0, 255}`.
  - **Densidad vascular en FOV (40 imágenes):** mín `8.74%`, media **`12.63%`**, máx `16.78%` (`99.96%` de los vasos dentro del FOV).
  - **Benchmark inter-observador humano en `test` (`1st_manual` vs `2nd_manual`, dentro de FOV):**
    - Media por imagen: **Dice `0.7881`**, Acc `0.9473`, Sens `0.7760`, Spec `0.9725`.
    - Global acumulado: **Dice `0.7891`**, Acc `0.9473`, Sens `0.7746`, Spec `0.9725` *(coincide con Staal et al., 2004)*.
  - **Detalle técnico crítico:** las 20 máscaras `test/2nd_manual/*.gif` almacenan valores de paleta `[3, 253]`. Por ello, en `code/src/data_io.py` toda máscara binaria se carga aplicando `mask > 127` (nunca `> 0`).

### STARE oficial (`code/dataset/STARE/`, 60 archivos, `700 × 605` px)
- **Fuente primaria:** Clemson University (`http://cecas.clemson.edu/~ahoover/stare/probing/` — se utiliza HTTP porque su endpoint HTTPS presenta una cadena de certificados incompleta).
- **Estructura:** `images/` (20 `.ppm`: `im0001..im0324`), `labels-ah/` (20 `.ah.ppm`), `labels-vk/` (20 `.vk.ppm`).
- **Verificación:**
  - **SHA-256 vs. copia previa de Kaggle:** `20/20` coincidencias exactas.
  - **Dimensiones y formato:** 20/20 imágenes `(605, 700, 3)` `uint8`; 40/40 máscaras estrictamente `{0, 255}`.
  - **Densidad vascular (imagen completa):** AH media **`7.60%`** (`4.31%`–`10.21%`), VK media **`10.89%`** (`5.55%`–`15.28%`, mayor por incluir capilares más finos).
  - **Dice inter-observador (AH vs VK):** mín `0.6749`, media **`0.7401`**, máx `0.7966`.

---

## 3. Protocolo Metodológico y Control Anti-Fuga (*Data Leakage*)

Definido de forma centralizada en `code/src/config.py` y aplicado por `code/src/data_io.py`:

- **Semilla global fija:** `GLOBAL_SEED = 42`.
- **Partición estricta por imagen completa** (antes de extraer cualquier parche) sobre las 20 imágenes de `DRIVE/training`:
  - **`drive_train_16` (16 imágenes):** `[22, 23, 25, 26, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]`
  - **`drive_val_4` (4 imágenes):** `[21, 24, 28, 29]`
- **Bloqueo automático de evaluación ciega:** intentar acceder a `drive_test`, `stare_ah` o `stare_vk` lanza `PermissionError` salvo que se habilite explícitamente `allow_blind_eval=True` (`--unlock-blind-eval`) en la fase final.
- **Evaluación justa en FOV:** todas las métricas (Dice, Jaccard/IoU, Sensibilidad, Especificidad y Exactitud) se calculan píxel a píxel **únicamente dentro de la máscara FOV oficial sin erosionar**.

---

## 4. Brazo A — Pipeline Clásico de PDI (Matemática Pura)

### Cómo se aplicó (`code/src/classic_pdi.py` y `code/src/preprocessing.py`)
1. **`01_green`:** extracción del canal verde (`bgr[:, :, 1]`), donde la hemoglobina ofrece el mayor contraste frente al fondo retiniano.
2. **`02_invert`:** inversión `255 - G` para que los vasos pasen a ser estructuras brillantes sobre fondo oscuro.
3. **`03_padded_fov`:** extensión iterativa de intensidades hacia afuera del borde FOV (`20` iteraciones) para eliminar el salto brusco a blanco puro (`255`) que generaba halos brillantes en CLAHE y *Top-Hat*.
4. **`04_clahe`:** ecualización adaptativa de histograma limitada por contraste (`clipLimit`, `tileGridSize`).
5. **`05_gaussian`:** suavizado Gaussiano `3 × 3` para atenuar ruido de alta frecuencia.
6. **`06_tophat`:** transformación morfológica *White Top-Hat* con elemento estructurante elíptico, restringida al FOV.
7. **`07_threshold`:** comparación entre **Otsu** (minimización de varianza intraclase) y **Máxima Entropía de Kapur** (entropía de Shannon), ambos calculados **estrictamente sobre el histograma de `gray[fov]`**.
8. **`08_final_mask`:** post-procesamiento con eliminación opcional de componentes conexos de área menor a `min_area` y erosión opcional de la máscara predicha en el borde del FOV (`fov_erode_px`).

### Ajuste de hiperparámetros (`code/experiments/brazo_A/tune_params.py`)
Se evaluó el baseline legado (sin padding FOV) frente a una grilla de **1024 configuraciones** ejecutada **exclusivamente sobre `DRIVE/training`**:

| Configuración | Parámetros clave | Dice (`all_20`) | `train_16` | `val_4` | Jaccard | Sens. | Espec. | CPU ms (`all_20`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `legacy_otsu` | `pad_fov=False`, `clip=6.0`, `tile=16`, `σ=0.8`, `th=15`, `min_area=0`, `erode=0` | `0.7111 ± 0.0750` | `0.7021` | `0.7474` | `0.5564` | `0.7143` | `0.9563` | `2.76` |
| **`best_otsu`** | `pad_fov=True (20)`, `clip=6.0`, `tile=16`, `σ=0.6`, `th=9`, `min_area=40`, `erode=0` | **`0.7222 ± 0.0526`** (`+1.10` pts) | **`0.7180`** | `0.7388` | **`0.5676`** | `0.6711` | **`0.9737`** | `16.06` |
| `legacy_kapur` | `pad_fov=False`, `clip=6.0`, `tile=16`, `σ=0.8`, `th=15`, `min_area=0`, `erode=0` | `0.5444 ± 0.1554` | `0.5672` | `0.4530` | `0.3892` | `0.4129` | `0.9930` | `1.93` |
| **`best_kapur`** | `pad_fov=True (20)`, `clip=8.0`, `tile=16`, `σ=0.6`, `th=19`, `min_area=0`, `erode=2` | **`0.6123 ± 0.1283`** (`+6.80` pts) | **`0.6161`** | **`0.5971`** | **`0.4525`** | `0.5009` | **`0.9857`** | `13.48` |

*(Los valores por defecto de `BrazoAConfig` en `code/src/config.py` quedaron sincronizados con `best_otsu`.)*

### Análisis visual de errores del Brazo A (`09_error_maps/`)
1. **Falsos positivos por vasos coroideos (`23_training`, Dice `0.5546`, Spec `0.9060`):** en fondos atigrados (*tessellated fundus*), CLAHE `6.0` + *Top-Hat* elíptico amplifican vasos coroideos profundos, generando una nube roja en la zona inferior y superior izquierda.
2. **Retina patológica (`34_training`, Dice `0.5936`, Spec `0.9327`):** la atrofia peripapilar brillante y textura irregular producen manchas rojas en el fondo y cortes en los vasos que cruzan la lesión.
3. **Pérdida sistemática de capilares finos (`25_training`, Sens `0.5817`; `32_training`, Sens `0.6939`):** un único umbral global (Otsu `t ≈ 27–41`) sacrifica capilares de 1–2 px con respuesta baja (~15–30) para evitar inundar el fondo de ruido; además `min_area=40` descarta fragmentos cortos y el reflejo central de arterias gruesas deja surcos azules.
4. **Colapso de Kapur en histogramas muy sesgados (`21_training`, `t=116`, Dice `0.3281`, Sens `19.6%`):** maximizar la entropía de Shannon sobre el histograma de cola larga del *Top-Hat* coloca el umbral demasiado alto y borra la mayor parte del árbol vascular.

---

## 5. Brazos B y C — Mini-U-Net y Entrenamiento Controlado

Ambos brazos comparten exactamente el mismo script de entrenamiento (`code/experiments/train.py`), la misma arquitectura (`code/src/unet_light.py`), el mismo dataset con aumentos (`code/src/dataset.py`), la misma función de pérdida (`code/src/losses.py`), la misma semilla (`42`) y los mismos hiperparámetros. **Lo único que cambia es el preprocesamiento de la imagen de entrada.**

### Arquitectura `MiniUNet`
- Estructura codificador-decodificador en "U" de **3 niveles + *bottleneck***:
  - Canales: `in_channels → 24 → 48 → 96 → 192 (bottleneck) → 96 → 48 → 24 → 1`
  - Bloques `DoubleConv`: `(Conv2d 3×3, bias=False → BatchNorm2d → ReLU) × 2`
  - Regularización: `Dropout2d(p=0.1)` en el *bottleneck*
  - *Skip connections* concatenadas en los 3 niveles de subida (`ConvTranspose2d` `2×2, stride=2`) para preservar bordes de capilares de 1 px.
  - Cabeza `Conv2d 1×1` que entrega logits crudos.
- **Parámetros entrenables:**
  - **Brazo B (`in_channels=3`, RGB):** `1,084,681` parámetros (`< 2M`).
  - **Brazo C (`in_channels=1`, CLAHE):** `1,084,249` parámetros (`< 2M`).

### Entradas (*inputs*) y salida objetivo (*target/output*) con las que se entrenó
| Brazo | Run | Entrada (*input*) al modelo | Salida objetivo (*target*) |
| :--- | :--- | :--- | :--- |
| **Brazo B** | `brazo_B_raw` | Parche **RGB** `64 × 64 × 3` normalizado en `[0, 1]`, **sin realce clásico** (`mode="raw"`). | Máscara binaria manual **`1st_manual`** (`64 × 64 × 1` en `{0, 1}`, enmascarada al FOV). |
| **Brazo C** | `brazo_C_clahe` | Parche **1 canal** `64 × 64 × 1` normalizado en `[0, 1]`, obtenido mediante `preprocess_for_brazo_c`: **Canal Verde + Padding FOV (20 iter) + CLAHE calibrado (`clipLimit=2.0`, `tileGridSize=(8, 8)`)**. | Máscara binaria manual **`1st_manual`** (`64 × 64 × 1` en `{0, 1}`, enmascarada al FOV). |

### Estrategia de parches y aumento de datos (`code/src/dataset.py`)
Para compensar que `drive_train_16` solo tiene 16 imágenes completas:
- **`400` parches de `64 × 64` por imagen** → **`6,400` parches aumentados por época** (50% centrados en píxeles de vaso y 50% aleatorios dentro del FOV).
- **Aumentos geométricos:**
  - Rotación continua en `[-30°, +30°]` (`p=0.7`) sobre ventana ampliada (`ceil(64·√2)+4 = 96×96`) antes del recorte central para evitar esquinas negras; interpolación `INTER_LINEAR` en imagen e **`INTER_NEAREST` en máscaras** para mantenerlas estrictamente binarias `{0, 1}`.
  - Rotaciones exactas `90° / 180° / 270°` (`p=0.75`).
  - Volteo horizontal (`p=0.5`) y vertical (`p=0.5`).
- **Aumentos fotométricos (subir y bajar contraste):**
  - Contraste `alpha ∈ [0.75, 1.30]` alrededor de la media del FOV (`p=0.8`).
  - Brillo `beta ∈ [-0.08, +0.08]` (junto con contraste).
  - Corrección gamma `∈ [0.80, 1.25]` (`p=0.5`).
  - Pixels fuera del FOV forzados a `0.0`.
- **Verificación visual:** `code/results/brazo_BC_preview/aug_preview_raw.png` y `aug_preview_clahe.png` confirmaron alineación exacta de máscaras bajo rotaciones y variación realista de contraste.

### Configuración de entrenamiento e inferencia
- **Épocas:** `40` | **Batch size:** `32` | **Optimizador:** `AdamW (lr=1e-3, weight_decay=1e-4)`
- **Scheduler:** `CosineAnnealingLR (T_max=40, eta_min=1e-5)`
- **Función de pérdida:** `BCEDiceLoss (0.5 · BCE + 0.5 · DiceLoss, smooth=1.0)` restringida al FOV
- **Precisión mixta:** AMP en `NVIDIA GeForce RTX 5070 Laptop GPU` (~`2.2 s/época`, ~`2 min` por brazo)
- **Inferencia en imagen completa (`code/src/inference_eval.py`):** ventana deslizante `patch_size=64, stride=32` (`306` parches por imagen de `584 × 565`), promediando probabilidades en zonas solapadas (error de identidad verificado: `0.00e+00`) y binarizando en umbral `0.5`.
- **Criterio de selección de checkpoint:** mejor `val_dice` sobre `drive_val_4` (`best_model.pth`).

### Dinámica de convergencia (Brazo B vs. Brazo C)
- **Época 1:** Brazo C (CLAHE) arrancó en `va_dice = 0.7967` frente a `0.7774` del Brazo B (RGB) (**`+1.93` pts** de ventaja inicial).
- **Época 5:** Brazo C alcanzó `0.8223` frente a `0.8178` del Brazo B.
- **Mejor época:** Brazo C convergió antes (**época `31`**) que Brazo B (**época `34`**).
- **Estabilidad:** sin sobreajuste visible en ninguno de los dos brazos (la pérdida de validación desciende suavemente por debajo de la de entrenamiento debido al aumento agresivo de rotación/contraste aplicado en train).

---

## 6. Comparativa Cuantitativa Unificada (`drive_val_4`, n = 4 imágenes no vistas)

Imágenes evaluadas: `21_training`, `24_training`, `28_training`, `29_training` (métricas calculadas estrictamente dentro del FOV oficial).

### Resumen global (media ± desviación estándar)
| Brazo / Método | Mejor ép. | Dice | Jaccard (IoU) | Sensibilidad | Especificidad | Exactitud | Latencia CPU | Latencia GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brazo A:** `best_kapur` | — | `0.5971 ± 0.1559` | `0.4415 ± 0.1424` | `0.4717 ± 0.1612` | **`0.9907 ± 0.0061`** | `0.9228 ± 0.0101` | **`14.52 ± 2.96 ms`** | — |
| **Brazo A:** `best_otsu` | — | `0.7388 ± 0.0102` | `0.5859 ± 0.0130` | `0.6529 ± 0.0418` | `0.9835 ± 0.0041` | `0.9379 ± 0.0089` | `18.87 ± 7.54 ms` | — |
| **Brazo B:** `brazo_B_raw` (RGB) | `34` | `0.8298 ± 0.0132` | `0.7093 ± 0.0193` | `0.8052 ± 0.0448` | `0.9801 ± 0.0030` | **`0.9557 ± 0.0061`** | `1944.6 ± 10.7 ms` | `52.76 ± 1.15 ms` |
| **Brazo C:** `brazo_C_clahe` (CLAHE) | `31` | **`0.8304 ± 0.0114`** | **`0.7101 ± 0.0165`** | **`0.8237 ± 0.0379`** | `0.9762 ± 0.0030` | `0.9549 ± 0.0056` | `1930.2 ± 1.2 ms` | **`50.47 ± 0.81 ms`** |

*(Nota: la latencia CPU del Brazo A corresponde al pipeline completo en memoria; la de los Brazos B y C se midió extremo a extremo en CPU con `benchmark_cpu_inference` tras 1 imagen de calentamiento: preprocesamiento + extracción de 306 parches + forward pass + reconstrucción + umbralización.)*

### Desglose por imagen en `drive_val_4`
| Imagen | Método | Dice | Jaccard | Sensibilidad | Especificidad | Exactitud |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `21_training` | Brazo A (`best_otsu`) | `0.7564` | `0.6083` | `0.7214` | `0.9772` | `0.9492` |
| `21_training` | Brazo A (`best_kapur`) | `0.3281` | `0.1962` | `0.1965` | `0.9998` | `0.9121` |
| `21_training` | Brazo B (RGB) | **`0.8474`** | **`0.7353`** | `0.8826` | `0.9754` | **`0.9653`** |
| `21_training` | Brazo C (CLAHE) | `0.8424` | `0.7277` | **`0.8866`** | `0.9732` | `0.9637` |
| `24_training` | Brazo A (`best_otsu`) | `0.7328` | `0.5782` | `0.6106` | `0.9887` | `0.9253` |
| `24_training` | Brazo A (`best_kapur`) | `0.6729` | `0.5071` | `0.5282` | `0.9916` | `0.9138` |
| `24_training` | Brazo B (RGB) | `0.8357` | `0.7178` | `0.7751` | `0.9839` | **`0.9489`** |
| `24_training` | Brazo C (CLAHE) | **`0.8360`** | **`0.7181`** | **`0.7852`** | `0.9812` | `0.9483` |
| `28_training` | Brazo A (`best_otsu`) | `0.7321` | `0.5774` | `0.6305` | `0.9848` | `0.9346` |
| `28_training` | Brazo A (`best_kapur`) | `0.7078` | `0.5477` | `0.6044` | `0.9829` | `0.9293` |
| `28_training` | Brazo B (RGB) | `0.8241` | `0.7008` | `0.7844` | `0.9803` | `0.9525` |
| `28_training` | Brazo C (CLAHE) | **`0.8314`** | **`0.7115`** | **`0.8149`** | `0.9760` | **`0.9532`** |
| `29_training` | Brazo A (`best_otsu`) | `0.7338` | `0.5795` | `0.6493` | `0.9833` | `0.9425` |
| `29_training` | Brazo A (`best_kapur`) | `0.6798` | `0.5149` | `0.5577` | `0.9884` | `0.9359` |
| `29_training` | Brazo B (RGB) | **`0.8120`** | **`0.6835`** | `0.7786` | `0.9807` | **`0.9560`** |
| `29_training` | Brazo C (CLAHE) | `0.8119` | `0.6833` | **`0.8083`** | `0.9746` | `0.9543` |

### Lectura científica de los hallazgos (validación interna)
1. **PDI clásico vs. Mini-U-Net:** pasar de filtros matemáticos fijos (`best_otsu`) a la Mini-U-Net aporta **`+9.10` a `+9.16` pts en Dice** y **`+15.23` a `+17.08` pts en Sensibilidad**, recuperando en los *error maps* la mayoría de los capilares finos periféricos que el umbral global omitía (verde en lugar de azul).
2. **Estudio de ablación (Brazo B vs. Brazo C):**
   - En Dice global prácticamente empatan (`0.8298` vs `0.8304`, diferencia de `+0.06` pts).
   - **El valor real de CLAHE aparece en tres dimensiones:** (a) **convergencia más rápida** (época 1: `+1.93` pts; mejor época `31` vs `34`), (b) **mayor Sensibilidad en las 4/4 imágenes de validación** (`+1.85` pts de media: `0.8237` vs `0.8052`), y (c) **menor desviación estándar** (`0.0114` vs `0.0132`). A cambio, el Brazo B conserva `+0.39` pts en Especificidad (`0.9801` vs `0.9762`).
3. **Costo-beneficio (*Green Computing*):** en CPU sin aceleración gráfica, la Mini-U-Net requiere **~1.93–1.94 s/imagen**, aproximadamente **102×–103× más lenta** que el Brazo A `best_otsu` (`18.87 ms` en `val_4`, `16.06 ms` en `all_20`), lo cual equivale a **~0.21 s de CPU adicionales por cada punto porcentual de Dice ganado** respecto a Otsu.

---

## 7. Artefactos Generados y Próximos Pasos

### Rutas de salidas (ignoradas en Git por `.gitignore`)
- **Brazo A (tuning y corridas):**
  - `code/results/brazo_A/tuning/` (`grid_results.csv`, `baseline_comparison.json`, `best_otsu_config.json`, `best_kapur_config.json`)
  - `code/results/brazo_A/best_otsu/drive_training/` (`01_green/` .. `09_error_maps/`, `config.json`, `metrics_per_image.csv`, `metrics_summary.json`)
  - `code/results/brazo_A/best_kapur/drive_training/`
- **Vistas previas de aumentos:** `code/results/brazo_BC_preview/` (`aug_preview_raw.png`, `aug_preview_clahe.png`)
- **Brazo B (RGB):** `code/results/brazo_B_raw/` (`best_model.pth`, `last_model.pth`, `config.json`, `history.csv`, `training_curves.png`, `val_eval/`)
- **Brazo C (CLAHE):** `code/results/brazo_C_clahe/` (`best_model.pth`, `last_model.pth`, `config.json`, `history.csv`, `training_curves.png`, `val_eval/`)
- **Comparativa gráfica B vs. C:** `code/results/comparison_B_vs_C/training_curves_B_vs_C.png`

### Pendientes (se añadirán a este documento al ejecutarse)
- [ ] *(Opcional)* Entrenar variante **Brazo C (`--mode tophat`)** y comparar frente a `raw` y `clahe`.
- [ ] **Evaluación ciega final en `DRIVE/test` ($n = 20$)** desbloqueando `--unlock-blind-eval` (Tabla 1 del artículo).
- [ ] **Evaluación *cross-dataset zero-shot* en `STARE` ($n = 20$)** frente a `labels-ah` y `labels-vk` sin reentrenamiento (Tabla 2 del artículo).
- [ ] Integración de cifras definitivas y figuras en `borrador_art_culo_cient_fico_segmentaci_n_vascular_retiniana.tex`.
