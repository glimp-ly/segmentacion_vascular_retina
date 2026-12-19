# Registro de Resultados Experimentales — Segmentación Vascular Retiniana

Documento vivo de trazabilidad científica para el estudio comparativo en **3 brazos**:
- **Brazo A:** Pipeline clásico de Procesamiento Digital de Imágenes (PDI, matemática pura sin entrenamiento).
- **Brazo B:** Arquitectura **Mini-U-Net** entrenada con imágenes **RGB crudas**.
- **Brazo C:** Arquitectura **Mini-U-Net** entrenada con imágenes **preprocesadas** (variante principal: Canal Verde + Padding FOV + CLAHE calibrado; variante morfológica: salida *White Top-Hat* de Brazo A).

> **Regla metodológica aplicada:** Todas las decisiones de diseño, ajuste de hiperparámetros y entrenamientos se realizaron **exclusivamente sobre `DRIVE/training`**. Los conjuntos **`DRIVE/test`** y **`STARE`** permanecieron bloqueados por código hasta la evaluación ciega final (*single-shot*, `--unlock-blind-eval`).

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
  - **Brazo C (`in_channels=1`, CLAHE y Top-Hat):** `1,084,249` parámetros (`< 2M`).

### Entradas (*inputs*) y salida objetivo (*target/output*) con las que se entrenó
| Brazo | Run | Entrada (*input*) al modelo | Salida objetivo (*target*) |
| :--- | :--- | :--- | :--- |
| **Brazo B** | `brazo_B_raw` | Parche **RGB** `64 × 64 × 3` normalizado en `[0, 1]`, **sin realce clásico** (`mode="raw"`). | Máscara binaria manual **`1st_manual`** (`64 × 64 × 1` en `{0, 1}`, enmascarada al FOV). |
| **Brazo C** | `brazo_C_clahe` | Parche **1 canal** `64 × 64 × 1` normalizado en `[0, 1]`, obtenido mediante `preprocess_for_brazo_c`: **Canal Verde + Padding FOV (20 iter) + CLAHE calibrado (`clipLimit=2.0`, `tileGridSize=(8, 8)`)**. | Máscara binaria manual **`1st_manual`** (`64 × 64 × 1` en `{0, 1}`, enmascarada al FOV). |
| **Brazo C** *(variante)* | `brazo_C_tophat` | Parche **1 canal** `64 × 64 × 1` normalizado en `[0, 1]`, etapa `06_tophat` de `compute_pre_threshold_stages` (`mode="tophat"` con `pdi_config` de `best_otsu`: **Canal Verde invertido + Padding FOV (20 iter) + CLAHE (`clipLimit=6.0`, `tile=(16, 16)`) + Gaussiano `3×3` (`σ=0.6`) + *White Top-Hat* elíptico `9×9`**). | Máscara binaria manual **`1st_manual`** (`64 × 64 × 1` en `{0, 1}`, enmascarada al FOV). |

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

### Dinámica de convergencia (Brazo B vs. variantes de Brazo C)
| Run | `val_dice` época 1 | `val_dice` época 5 | Mejor época | Mejor `val_dice` (`drive_val_4`) |
| :--- | :---: | :---: | :---: | :---: |
| **`brazo_B_raw` (RGB)** | `0.7774` | `0.8178` | `34` | `0.8298` |
| **`brazo_C_clahe` (CLAHE)** | **`0.7967`** (`+1.93` pts vs RGB) | **`0.8223`** | `31` | **`0.8304`** |
| **`brazo_C_tophat` (Top-Hat)** | `0.7891` (`+1.16` pts vs RGB) | `0.8148` | **`24`** | `0.8250` |

- **Velocidad inicial y estabilidad:** ambas variantes preprocesadas arrancan por delante de RGB en la época 1 (`+1.93` pts con CLAHE y `+1.16` pts con Top-Hat) y alcanzan su mejor punto de validación antes (`31` y `24` frente a `34`). Sin sobreajuste visible en ninguno de los tres brazos (la pérdida de validación desciende suavemente por debajo de la de entrenamiento debido al aumento agresivo de rotación/contraste aplicado en train). Curvas comparativas en `figures/fig1_training_curves.png`.

---

## 6. Comparativa Cuantitativa Unificada (`drive_val_4`, n = 4 imágenes no vistas)

Imágenes evaluadas: `21_training`, `24_training`, `28_training`, `29_training` (métricas calculadas estrictamente dentro del FOV oficial).

### Resumen global (media ± desviación estándar)
| Brazo / Método | Mejor ép. | Dice | Jaccard (IoU) | Sensibilidad | Especificidad | Exactitud | Latencia CPU | Latencia GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brazo A:** `best_kapur` | — | `0.5971 ± 0.1559` | `0.4415 ± 0.1424` | `0.4717 ± 0.1612` | **`0.9907 ± 0.0061`** | `0.9228 ± 0.0101` | **`14.52 ± 2.96 ms`** | — |
| **Brazo A:** `best_otsu` | — | `0.7388 ± 0.0102` | `0.5859 ± 0.0130` | `0.6529 ± 0.0418` | `0.9835 ± 0.0041` | `0.9379 ± 0.0089` | `18.87 ± 7.54 ms` | — |
| **Brazo B:** `brazo_B_raw` (RGB) | `34` | `0.8298 ± 0.0132` | `0.7093 ± 0.0193` | `0.8052 ± 0.0448` | `0.9801 ± 0.0030` | **`0.9557 ± 0.0061`** | `1944.6 ± 10.7 ms` | `52.76 ± 1.15 ms` |
| **Brazo C:** `brazo_C_clahe` (CLAHE) | `31` | **`0.8304 ± 0.0114`** | **`0.7101 ± 0.0165`** | `0.8237 ± 0.0379` | `0.9762 ± 0.0030` | `0.9549 ± 0.0056` | `1930.2 ± 1.2 ms` | **`50.47 ± 0.81 ms`** |
| **Brazo C:** `brazo_C_tophat` (Top-Hat) | `24` | `0.8250 ± 0.0099` | `0.7022 ± 0.0143` | **`0.8273 ± 0.0341`** | `0.9734 ± 0.0030` | `0.9530 ± 0.0048` | `1974.9 ± 22.3 ms` | `50.55 ± 0.35 ms` |

*(Nota: la latencia CPU de los Brazos B y C en esta tabla proviene del `benchmark_cpu_inference` ejecutado al final de `train.py` con `persistent_workers` aún activos en segundo plano. En la medición aislada sobre `DRIVE/test` de la Sección 7, sin workers de DataLoader compitiendo por CPU, la latencia baja a `564.8–571.5 ms`.)*

### Desglose por imagen en `drive_val_4`
| Imagen | Método | Dice | Jaccard | Sensibilidad | Especificidad | Exactitud |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `21_training` | Brazo A (`best_otsu`) | `0.7564` | `0.6083` | `0.7214` | `0.9772` | `0.9492` |
| `21_training` | Brazo A (`best_kapur`) | `0.3281` | `0.1962` | `0.1965` | `0.9998` | `0.9121` |
| `21_training` | Brazo B (RGB) | **`0.8474`** | **`0.7353`** | `0.8826` | `0.9754` | **`0.9653`** |
| `21_training` | Brazo C (CLAHE) | `0.8424` | `0.7277` | **`0.8866`** | `0.9732` | `0.9637` |
| `21_training` | Brazo C (Top-Hat) | `0.8303` | `0.7099` | `0.8844` | `0.9698` | `0.9605` |
| `24_training` | Brazo A (`best_otsu`) | `0.7328` | `0.5782` | `0.6106` | `0.9887` | `0.9253` |
| `24_training` | Brazo A (`best_kapur`) | `0.6729` | `0.5071` | `0.5282` | `0.9916` | `0.9138` |
| `24_training` | Brazo B (RGB) | `0.8357` | `0.7178` | `0.7751` | `0.9839` | **`0.9489`** |
| `24_training` | Brazo C (CLAHE) | **`0.8360`** | **`0.7181`** | `0.7852` | `0.9812` | `0.9483` |
| `24_training` | Brazo C (Top-Hat) | `0.8349` | `0.7166` | **`0.7946`** | `0.9781` | `0.9473` |
| `28_training` | Brazo A (`best_otsu`) | `0.7321` | `0.5774` | `0.6305` | `0.9848` | `0.9346` |
| `28_training` | Brazo A (`best_kapur`) | `0.7078` | `0.5477` | `0.6044` | `0.9829` | `0.9293` |
| `28_training` | Brazo B (RGB) | `0.8241` | `0.7008` | `0.7844` | `0.9803` | `0.9525` |
| `28_training` | Brazo C (CLAHE) | **`0.8314`** | **`0.7115`** | `0.8149` | `0.9760` | **`0.9532`** |
| `28_training` | Brazo C (Top-Hat) | `0.8260` | `0.7036` | **`0.8187`** | `0.9730` | `0.9511` |
| `29_training` | Brazo A (`best_otsu`) | `0.7338` | `0.5795` | `0.6493` | `0.9833` | `0.9425` |
| `29_training` | Brazo A (`best_kapur`) | `0.6798` | `0.5149` | `0.5577` | `0.9884` | `0.9359` |
| `29_training` | Brazo B (RGB) | **`0.8120`** | **`0.6835`** | `0.7786` | `0.9807` | **`0.9560`** |
| `29_training` | Brazo C (CLAHE) | `0.8119` | `0.6833` | `0.8083` | `0.9746` | `0.9543` |
| `29_training` | Brazo C (Top-Hat) | `0.8087` | `0.6789` | **`0.8113`** | `0.9729` | `0.9532` |

### Lectura científica de los hallazgos (validación interna)
1. **PDI clásico vs. Mini-U-Net:** pasar de filtros matemáticos fijos (`best_otsu`) a la Mini-U-Net aporta **`+8.62` a `+9.16` pts en Dice** y **`+15.23` a `+17.44` pts en Sensibilidad**, recuperando en los *error maps* la mayoría de los capilares finos periféricos que el umbral global omitía (verde en lugar de azul).
2. **Estudio de ablación (Brazo B vs. Brazo C CLAHE vs. Brazo C Top-Hat):**
   - En Dice global `raw` (`0.8298`) y `clahe` (`0.8304`) prácticamente empatan (`+0.06` pts), mientras `tophat` (`0.8250`) cede `-0.48` pts frente a RGB porque su entrada morfológica agresiva elimina contexto tonal del disco óptico y fondo.
   - **El valor de CLAHE y Top-Hat aparece en tres dimensiones:** (a) **convergencia más rápida** (época 1: `+1.93` y `+1.16` pts; mejor época `31` y `24` vs `34`), (b) **mayor Sensibilidad en las 4/4 imágenes de validación** (`0.8237` CLAHE y `0.8273` Top-Hat vs `0.8052` RGB), y (c) **menor desviación estándar** (`0.0114` CLAHE y `0.0099` Top-Hat vs `0.0132` RGB). A cambio, el Brazo B conserva mayor Especificidad (`0.9801` vs `0.9762` y `0.9734`).
3. **Costo-beneficio (*Green Computing*):** medido al cierre de `train.py` (con workers activos), la Mini-U-Net marcaba `~1.93–1.97 s/imagen` (`~102×–105×` Brazo A). La medición aislada sin workers sobre `DRIVE/test` (Sección 7) ofrece la cifra justa de despliegue en CPU (`~565–572 ms`, `~44×` Otsu).

---

## 7. Evaluación Ciega Final en `DRIVE/test` ($n = 20$)

Ejecutada una única vez con `code/experiments/evaluate_all.py --unlock-blind-eval`, usando los pesos congelados seleccionados sobre `drive_val_4` y métricas estrictamente dentro del FOV oficial (`1st_manual` como Ground Truth).

### Tabla 1 — Desempeño global en `DRIVE/test` (media ± desviación estándar)
| Método / Brazo | Dice | Jaccard (IoU) | Sensibilidad | Especificidad | Exactitud | CPU ms (`cpu_benchmark`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`human_2nd_obs`** *(ref. humana)* | `0.7881 ± 0.0200` | `0.6508 ± 0.0274` | `0.7760 ± 0.0579` | `0.9725 ± 0.0081` | `0.9473 ± 0.0047` | — |
| **Brazo A:** `brazo_A_kapur` | `0.6144 ± 0.1819` | `0.4640 ± 0.1585` | `0.5076 ± 0.1836` | **`0.9884 ± 0.0075`** | `0.9273 ± 0.0193` | **`12.19 ± 0.19 ms`** |
| **Brazo A:** `brazo_A_otsu` | `0.7468 ± 0.0258` | `0.5966 ± 0.0341` | `0.6804 ± 0.0505` | `0.9800 ± 0.0059` | `0.9416 ± 0.0069` | `12.89 ± 0.42 ms` |
| **Brazo B:** `brazo_B_raw` (RGB) | `0.8243 ± 0.0168` | `0.7015 ± 0.0244` | `0.8204 ± 0.0579` | `0.9760 ± 0.0070` | **`0.9558 ± 0.0044`** | `571.51 ± 35.10 ms` |
| **Brazo C:** `brazo_C_clahe` (CLAHE) | **`0.8252 ± 0.0139`** | **`0.7026 ± 0.0204`** | `0.8338 ± 0.0494` | `0.9734 ± 0.0062` | `0.9553 ± 0.0040` | `564.82 ± 30.30 ms` |
| **Brazo C:** `brazo_C_tophat` (Top-Hat) | `0.8191 ± 0.0130` | `0.6938 ± 0.0187` | **`0.8350 ± 0.0467`** | `0.9709 ± 0.0067` | `0.9533 ± 0.0037` | `567.91 ± 29.45 ms` |

> **Nota metodológica sobre latencia CPU (y GPU):** En el *benchmark* independiente sobre las 20 imágenes de `DRIVE/test` (`evaluate_all.py`), los Brazos B y C promediaron **`564.82–571.51 ms/imagen`**, frente a los **`1930–1975 ms`** reportados dentro de `train.py`. La diferencia responde a que `train.py` mantiene vivos procesos `persistent_workers` del `DataLoader` que compiten por hilos de CPU durante la medición final, mientras `evaluate_all.py` mide en CPU aislada. Así, la razón justa *Green Computing* es **`~43.8×–44.3×` más lenta en CPU** que el Brazo A `best_otsu` (`12.89 ms`), es decir, **`70.38–76.75 ms` de CPU adicionales por cada punto porcentual de Dice ganado**. En GPU, la inferencia fue de `50.56 ± 2.20 ms` (`clahe`), `50.51 ± 1.02 ms` (`tophat`) y `77.81 ± 111.36 ms` (`raw`; incluye inicialización CUDA en `01_test` de `563.17 ms`, en régimen estable $n = 19$: `52.27 ± 1.65 ms`).

### Hallazgos y mapas de error representativos (`figures/fig2_error_maps_drive_test.png`)
- **Dentro de dominio (`DRIVE/test`), RGB y CLAHE empatan en Dice:** `brazo_C_clahe` (`0.8252`) supera a `brazo_B_raw` (`0.8243`) por apenas **`+0.08` pts**, aunque mantiene **mayor Sensibilidad (`+1.35` pts)** y **menor varianza (`0.0139` vs `0.0168`)**. `brazo_C_tophat` queda `-0.53` pts detrás de RGB (`0.8191`), pero logra la mayor Sensibilidad (`0.8350`) y menor desviación (`0.0130`).
- **Las tres redes superan al segundo observador humano y al Brazo A:** frente a `human_2nd_obs` (`0.7881`), ganan `+3.10` (`tophat`), `+3.62` (`raw`) y `+3.71` (`clahe`) pts; frente a `best_otsu` (`0.7468`), ganan **`+7.23` a `+7.84` pts**.
- **Casos representativos (ordenados por Dice de `brazo_A_otsu`):**
  - **Mejor (`19_test`):** Otsu `0.8289` (Sens `0.8020`) vs. RGB `0.8559` (Sens `0.9340`), CLAHE `0.8562` (Sens `0.9275`) y Top-Hat `0.8436` (Sens `0.9244`). Las redes recuperan terminaciones capilares finas que Otsu omite en azul.
  - **Mediana (`17_test`):** Otsu `0.7424` (Sens `0.6916`) presenta cortes en ramas secundarias y falsos positivos puntuales en el fondo; RGB `0.8218`, CLAHE `0.8272` y Top-Hat `0.8151` limpian el fondo y completan la conectividad vascular.
  - **Más difícil (`13_test`):** bajo contraste generalizado; Otsu cae a `0.7194` (Sens `0.6188`) perdiendo tramos incluso cerca del disco óptico, mientras las tres redes sostienen `> 0.82` (RGB `0.8227`, CLAHE `0.8239`, Top-Hat `0.8226`).

---

## 8. Validación Externa *Cross-Dataset Zero-Shot* en `STARE` ($n = 20$)

Los cinco modelos congelados (entrenados exclusivamente en `DRIVE/training`) se evaluaron **sin reentrenamiento ni ajuste de umbral** sobre las 20 imágenes de `STARE` (`700 × 605` px, mayor resolución, distinta cámara y alta prevalencia de patologías retinianas), frente a ambos anotadores expertos (`labels-ah` y `labels-vk`).

### Tabla 2A — `STARE` vs. `labels-ah` (A. Hoover, media ± desviación estándar)
| Método / Brazo | Dice | Jaccard (IoU) | Sensibilidad | Especificidad | Exactitud | CPU ms | GPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stare_inter_observer`** *(`vk` vs `ah`)* | `0.7401 ± 0.0371` | `0.5887 ± 0.0465` | `0.8951 ± 0.1057` | `0.9435 ± 0.0226` | `0.9397 ± 0.0145` | — | — |
| **Brazo A:** `brazo_A_kapur` | `0.6584 ± 0.0874` | `0.4965 ± 0.0900` | `0.6475 ± 0.1241` | **`0.9678 ± 0.0119`** | `0.9376 ± 0.0128` | **`15.52 ± 0.82`** | — |
| **Brazo A:** `brazo_A_otsu` | `0.6671 ± 0.0680` | `0.5043 ± 0.0748` | `0.7026 ± 0.0678` | `0.9579 ± 0.0174` | `0.9328 ± 0.0170` | `19.55 ± 2.10` | — |
| **Brazo B:** `brazo_B_raw` (RGB) | `0.7636 ± 0.0944` | `0.6257 ± 0.1078` | `0.8244 ± 0.1633` | `0.9668 ± 0.0140` | `0.9544 ± 0.0092` | — | `65.52 ± 1.04` |
| **Brazo C:** `brazo_C_clahe` (CLAHE) | **`0.7939 ± 0.0369`** | **`0.6598 ± 0.0487`** | `0.8854 ± 0.0951` | `0.9636 ± 0.0132` | **`0.9564 ± 0.0090`** | — | `62.70 ± 0.96` |
| **Brazo C:** `brazo_C_tophat` (Top-Hat) | `0.7830 ± 0.0248` | `0.6441 ± 0.0336` | **`0.8930 ± 0.0664`** | `0.9588 ± 0.0131` | `0.9526 ± 0.0094` | — | **`62.67 ± 0.84`** |

### Tabla 2B — `STARE` vs. `labels-vk` (V. Kouznetsova, media ± desviación estándar)
| Método / Brazo | Dice | Jaccard (IoU) | Sensibilidad | Especificidad | Exactitud | CPU ms | GPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brazo A:** `brazo_A_kapur` | `0.6231 ± 0.0872` | `0.4582 ± 0.0895` | `0.5227 ± 0.0770` | `0.9786 ± 0.0110` | `0.9172 ± 0.0168` | **`15.68 ± 0.78`** | — |
| **Brazo A:** `brazo_A_otsu` | `0.6466 ± 0.0710` | `0.4817 ± 0.0746` | `0.5843 ± 0.0544` | `0.9702 ± 0.0230` | `0.9152 ± 0.0185` | `19.33 ± 1.83` | — |
| **Brazo B:** `brazo_B_raw` (RGB) | `0.7254 ± 0.1153` | `0.5803 ± 0.1238` | `0.6660 ± 0.1359` | `0.9796 ± 0.0111` | `0.9374 ± 0.0143` | — | `65.04 ± 0.81` |
| **Brazo C:** `brazo_C_clahe` (CLAHE) | **`0.7813 ± 0.0726`** | **`0.6467 ± 0.0937`** | `0.7377 ± 0.0893` | **`0.9806 ± 0.0115`** | **`0.9468 ± 0.0133`** | — | **`62.57 ± 0.84`** |
| **Brazo C:** `brazo_C_tophat` (Top-Hat) | `0.7793 ± 0.0612` | `0.6424 ± 0.0801` | **`0.7501 ± 0.0703`** | `0.9767 ± 0.0110` | `0.9449 ± 0.0123` | — | `62.90 ± 1.07` |

*(Nota: la referencia inter-observador `vk vs ah` se reporta una sola vez en la Tabla 2A dado que Dice y Jaccard son simétricos.)*

### Descubrimiento científico principal: normalización de dominio por PDI clásico
Mientras que en `DRIVE/test` (misma cámara e iluminación que entrenamiento) RGB y CLAHE empatan (`0.8243` vs `0.8252`), **bajo cambio de dominio severo (`STARE`), CLAHE y Top-Hat actúan como normalizadores de dominio** y resuelven la fragilidad cromática de la CNN cruda:
1. **Superioridad amplia en ambos anotadores:**
   - En **`labels-ah`:** `brazo_C_clahe` supera a `brazo_B_raw` por **`+3.04` pts** (`0.7939` vs `0.7636`; `+3.03` pts sobre cifras redondeadas a 4 dec.) y `brazo_C_tophat` por **`+1.95` pts** (`0.7830` vs `0.7636`). Ambas superan ampliamente la concordancia inter-observador (`0.7401`, `+5.39` y `+4.30` pts) y a `best_otsu` (`0.6671`, hasta **`+12.68` pts**).
   - En **`labels-vk`:** la brecha se duplica porque `labels-vk` exige capilares más finos — `clahe` supera a `raw` por **`+5.59` pts** (`0.7813` vs `0.7254`) y `tophat` por **`+5.38` pts** (`0.7793` vs `0.7254`), superando a `best_otsu` (`0.6466`) por **`+13.47` y `+13.27` pts**.
2. **Colapso drástico de la varianza:** en `labels-ah`, la desviación estándar cae **`60.9%`** con CLAHE (`0.0944 → 0.0369`, `2.56×` menor) y **`73.8%`** con Top-Hat (`0.0944 → 0.0248`, `3.81×` menor). En `labels-vk`, baja `37.0%` (`0.1153 → 0.0726`) y `47.0%` (`0.1153 → 0.0612`).
3. **Menor caída *in-domain → cross-dataset*:** al pasar de `DRIVE/test` a `STARE (ah)`, `best_otsu` cae `-7.97` pts y `brazo_B_raw` cae `-6.08` pts, frente a solo **`-3.12` pts (`clahe`)** y **`-3.61` pts (`tophat`)**.
4. **Evidencia visual en `figures/fig3_error_maps_stare.png` (`labels-ah`, ordenados por Dice de `brazo_A_otsu`):**
   - **Mejor (`im0255`):** fondo limpio de alto contraste; las tres redes rinden casi a la par (RGB `0.8566`, CLAHE `0.8526`, Top-Hat `0.8401`) frente a Otsu `0.7893`.
   - **Mediana (`im0005`):** patología/hemorragia en el disco óptico; Otsu (`0.6856`) se llena de falsos positivos en la región central, mientras las redes (RGB `0.7945`, CLAHE `0.7962`, Top-Hat `0.7809`) limpian el fondo aunque marcan parcialmente la hemorragia como vaso.
   - **Más difícil (`im0324`):** fuerte desviación cromática amarillo-naranja de muy bajo contraste — caso emblema del estudio. **RGB colapsa a `0.4497` (Sens `0.3293`)**, incluso por debajo de Otsu (`0.5178`), mientras **CLAHE rescata la estructura hasta `0.6725` (Sens `0.6006`, `+22.28` pts vs RGB)** y **Top-Hat alcanza `0.7247` (Sens `0.7446`, `+27.50` pts vs RGB)** gracias a su invarianza frente al sesgo de color y la iluminación no uniforme. *(Un patrón análogo se observa en `im0319`: RGB `0.5772` vs CLAHE `0.7749` y Top-Hat `0.7549`; y en `im0004`: RGB `0.6665` vs CLAHE `0.7536` y Top-Hat `0.7760`.)*

---

## 9. Artefactos Generados y Estado Final

### Rutas de salidas
- **Brazo A (tuning y corridas en `DRIVE/training`):**
  - `code/results/brazo_A/tuning/` (`grid_results.csv`, `baseline_comparison.json`, `best_otsu_config.json`, `best_kapur_config.json`)
  - `code/results/brazo_A/best_otsu/drive_training/` (`01_green/` .. `09_error_maps/`, `config.json`, `metrics_per_image.csv`, `metrics_summary.json`)
  - `code/results/brazo_A/best_kapur/drive_training/`
- **Vistas previas de aumentos:** `code/results/brazo_BC_preview/` (`aug_preview_raw.png`, `aug_preview_clahe.png`)
- **Brazos neuronales (checkpoints, logs y validación en `drive_val_4`):**
  - `code/results/brazo_B_raw/` (`best_model.pth`, `last_model.pth`, `config.json`, `history.csv`, `training_curves.png`, `val_eval/`)
  - `code/results/brazo_C_clahe/` (`best_model.pth`, `last_model.pth`, `config.json`, `history.csv`, `training_curves.png`, `val_eval/`)
  - `code/results/brazo_C_tophat/` (`best_model.pth`, `last_model.pth`, `config.json`, `history.csv`, `training_curves.png`, `val_eval/`)
- **Comparativa gráfica B vs. C:** `code/results/comparison_B_vs_C/training_curves_B_vs_C.png`
- **Evaluación ciega final (`DRIVE/test`, `STARE ah`, `STARE vk`):**
  - `code/results/final_eval/` (`summary_drive_test.json`, `summary_stare_ah.json`, `summary_stare_vk.json`, subcarpetas `drive_test/`, `stare_ah/`, `stare_vk/` con `metrics_per_image.csv` por brazo)
- **Figuras finales del artículo (`figures/`):**
  - `figures/fig1_training_curves.png` (curvas de pérdida y `val_dice` de los 3 brazos neuronales)
  - `figures/fig2_error_maps_drive_test.png` (mapas de error `19_test`, `17_test`, `13_test`)
  - `figures/fig3_error_maps_stare.png` (mapas de error `im0255`, `im0005`, `im0324` en `STARE labels-ah`)

### Estado del checklist experimental
- [x] *(Opcional)* Entrenar variante **Brazo C (`--mode tophat`)** y comparar frente a `raw` y `clahe`.
- [x] **Evaluación ciega final en `DRIVE/test` ($n = 20$)** desbloqueando `--unlock-blind-eval` (Tabla 1 del artículo).
- [x] **Evaluación *cross-dataset zero-shot* en `STARE` ($n = 20$)** frente a `labels-ah` y `labels-vk` sin reentrenamiento (Tablas 2A y 2B del artículo).
- [x] Integración de cifras definitivas y figuras en `borrador_art_culo_cient_fico_segmentaci_n_vascular_retiniana.tex`.
