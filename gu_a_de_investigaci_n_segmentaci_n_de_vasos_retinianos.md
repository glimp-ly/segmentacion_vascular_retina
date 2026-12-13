# Propuesta de Investigación: Segmentación Automatizada de Vasos Sanguíneos Retinianos

**Curso:** Procesamiento Digital de Imágenes (PDI)  
**Entregable final:** Código reproducible en Python + Artículo Científico (formato IMRaD)  
**Datasets:** DRIVE (entrenamiento y prueba principal) y STARE (validación externa *cross-dataset*)

---

## 1. ¿De qué trata la investigación? (La idea central)

El análisis del árbol vascular en fotografías de fondo de ojo es fundamental para el diagnóstico temprano de enfermedades como la retinopatía diabética, el glaucoma y la hipertensión. Hacer este trazado de forma manual toma mucho tiempo y depende del ojo de cada oftalmólogo.

Nuestro proyecto consiste en **diseñar, implementar y comparar científicamente** cómo se comportan las técnicas clásicas de Procesamiento Digital de Imágenes frente a una Red Neuronal Convolucional (CNN) ligera para segmentar (aislar en blanco y negro) estos vasos sanguíneos.

En lugar de quedarnos en un ejercicio básico de laboratorio, plantearemos un **estudio comparativo controlado** que responda preguntas reales de ingeniería y medicina: *¿cuánto mejora realmente una CNN frente a filtros matemáticos clásicos?, ¿sirve de algo aplicar preprocesamiento clásico antes de una CNN?, y ¿qué tan costoso es computacionalmente cada enfoque?*

---

## 2. ¿Qué exactamente planeamos crear? (Entregables)

Al finalizar el proyecto, el equipo habrá construido tres productos concretos:

1. **Un *pipeline* modular en Python:** Utilizando `OpenCV`, `scikit-image` y `PyTorch`, capaz de procesar imágenes de retina mediante tres enfoques distintos bajo las mismas reglas de evaluación.
2. **Un banco de evidencia experimental:** Tablas comparativas con métricas médicas estandarizadas, perfiles de tiempo de ejecución en CPU (costo computacional) y **mapas visuales de error** (superposiciones de colores que muestran aciertos, falsos positivos y capilares perdidos).
3. **Un artículo científico estructurado (IMRaD):** Redactado con rigor metodológico, justificando cada decisión técnica y discutiendo honestamente los aciertos y límites de cada enfoque.

---

## 3. Los 3 Procesos Experimentales (Brazos del Estudio)

Es importante aclarar al equipo que **no entrenaremos tres redes neuronales, sino solo dos**. El primer proceso es puramente matemático (sin entrenamiento), y el tercero reutiliza exactamente el mismo código de entrenamiento del segundo.

### Brazo A: Pipeline Clásico de PDI (Sin entrenamiento)
Es un flujo basado en reglas matemáticas fijas y procesamiento de señales. Corre muy rápido en cualquier CPU estándar y es 100% interpretable.
* **Pasos:**
  1. **Extracción del canal verde:** En fotos de retina RGB, el canal verde ofrece el mayor contraste natural entre la sangre y el fondo.
  2. **CLAHE:** Ecualización adaptativa de histograma para realzar capilares en zonas oscuras sin disparar el ruido.
  3. **Filtrado espacial y Morfología *Top-Hat*:** Aísla las estructuras finas y alargadas (vasos) eliminando variaciones lentas de iluminación.
  4. **Umbralización comparativa:** Contrastaremos el método de **Otsu** frente a **Máxima Entropía (Kapur)** para decidir qué píxeles son vaso y cuáles son fondo.
  5. **Post-procesamiento morfológico:** Limpieza de píxeles aislados (ruido residual).

### Brazo B: Mini-U-Net Base (Entrenamiento 1 - Imagen cruda)
Es nuestro modelo de *Deep Learning* puro, diseñado para ser ligero (menos de 2 millones de parámetros) y evitar memorizar los datos.
* **Pasos:**
  1. **Extracción de parches (*patches*):** Como DRIVE solo tiene 20 imágenes de entrenamiento ($565 \times 584$ píxeles), recortaremos miles de parches pequeños (ej. $64 \times 64$ píxeles) aplicando *data augmentation* (rotaciones y volteos).
  2. **Arquitectura Mini-U-Net:** Una red en forma de "U" con conexiones de salto (*skip connections*) que preservan los bordes finos de los vasos.
  3. **Entrada directa:** La red recibe los parches de la imagen original sin realce clásico previo.
  4. **Reconstrucción:** En la fase de prueba, los parches predichos se vuelven a unir para formar la máscara de la retina completa.

### Brazo C: Enfoque Híbrido (Entrenamiento 2 - PDI Clásico + Mini-U-Net)
Es exactamente el mismo código, la misma red y los mismos hiperparámetros del Brazo B, pero activando nuestro preprocesamiento clásico antes de extraer los parches.
* **Pasos:**
  1. Aplicamos **Canal Verde + CLAHE calibrado** a las imágenes.
  2. Extraemos los parches y entrenamos la Mini-U-Net bajo exactamente las mismas condiciones que el Brazo B.
  3. Medimos si entregarle la imagen ya realzada a la red mejora la detección de capilares finos o acelera el aprendizaje.

---

## 4. ¿Dónde está nuestra innovación y valor científico?

En un curso universitario no vamos a inventar una arquitectura de *Deep Learning* que rompa el récord mundial en DRIVE. Nuestra innovación es **empírica y metodológica**, enfocada en cubrir tres vacíos reales que suelen ignorarse en trabajos similares:

1. **Estudio de ablación del preprocesamiento (Brazo B vs. Brazo C):** Muchos artículos aplican Canal Verde y CLAHE antes de una CNN por simple costumbre, sin probar si realmente ayuda o si un CLAHE mal calibrado arruina bordes finos. Nosotros lo demostraremos con datos bajo un experimento controlado.
2. **Análisis de costo-beneficio computacional (*Green Computing*):** No solo mediremos quién saca mejor puntaje, sino **cuánto tiempo de CPU y memoria cuesta cada punto porcentual de mejora**. Esto responde a una necesidad real: llevar diagnósticos a clínicas rurales o equipos portátiles sin GPU.
3. **Prueba de estrés *Cross-Dataset* (El diferenciador fuerte):** Entrenaremos nuestros modelos únicamente en **DRIVE** y los evaluaremos *sin reentrenar* (*zero-shot*) en el dataset público **STARE** (tomado con otra cámara y con más retinas enfermas). Esto medirá la capacidad real de generalización de cada brazo ante patologías no vistas.

---

## 5. Metodología: ¿Cómo lo vamos a desarrollar paso a paso?

Para que el artículo tenga validez científica, debemos seguir este orden estricto:

1. **Fase 1 - Preparación y partición estricta de datos:**
   * Descargar DRIVE (20 imágenes de entrenamiento y 20 de prueba) y STARE.
   * **Regla de oro anti-fuga de datos (*data leakage*):** De las 20 imágenes de entrenamiento de DRIVE, separaremos **16 imágenes completas para entrenamiento** y **4 imágenes completas para validación** *antes* de cortar ningún parche. Las 20 imágenes de prueba quedan bloqueadas hasta la evaluación final.
2. **Fase 2 - Desarrollo del Brazo A (PDI Clásico):**
   * Implementar el flujo en `OpenCV` y `scikit-image`.
   * Ajustar los parámetros de CLAHE, *Top-Hat* y comparar Otsu vs. Máxima Entropía usando solo las imágenes de entrenamiento/validación.
3. **Fase 3 - Extractor de parches y arquitectura Mini-U-Net:**
   * Crear el generador de parches en `PyTorch` con un parámetro para alternar entre modo crudo (Brazo B) y modo preprocesado (Brazo C).
   * Implementar la Mini-U-Net usando la función de pérdida combinada **BCE + Dice Loss** (vital porque casi el 90% de la imagen es fondo negro).
4. **Fase 4 - Entrenamiento controlado (Brazos B y C):**
   * Ejecutar ambos entrenamientos en GPU (Google Colab o Kaggle) fijando la misma semilla aleatoria (*random seed*), misma tasa de aprendizaje y mismo número de épocas.
5. **Fase 5 - Evaluación ciega y análisis cualitativo:**
   * Correr los 3 brazos sobre las 20 imágenes de prueba de DRIVE y sobre STARE.
   * Registrar todas las métricas de segmentación y el tiempo promedio por imagen en CPU.
   * Generar mapas de error visuales (ej. verde = acierto, rojo = falso positivo, azul = vaso omitido).
6. **Fase 6 - Redacción del artículo científico:**
   * Integrar tablas, curvas de entrenamiento, mapas de error y redactar las secciones Introducción, Metodología, Resultados y Discusión.

---

## 6. Métricas de Evaluación (Por qué no basta la Exactitud)

En una imagen de retina, entre el 85% y el 90% de los píxeles son fondo oscuro. Un algoritmo inútil que pinte todo de negro sacaría casi 90% de *Accuracy* (Exactitud). Por eso evaluaremos con métricas reales de segmentación médica, donde $VP$ son verdaderos positivos, $VN$ verdaderos negativos, $FP$ falsos positivos y $FN$ falsos negativos:

* **Coeficiente Dice (F1-Score):** Mide la superposición entre nuestra máscara y la del oftalmólogo (*Ground Truth*), ignorando el fondo negro:
  $$\text{Dice} = \frac{2 \cdot VP}{2 \cdot VP + FP + FN}$$
* **Índice de Jaccard (IoU):** Penaliza con mayor severidad los errores en los bordes de los vasos:
  $$\text{Jaccard} = \frac{VP}{VP + FP + FN}$$
* **Sensibilidad (*Recall*):** $\frac{VP}{VP + FN}$. Mide qué porcentaje de los vasos reales logramos detectar (clave para saber si estamos capturando capilares delgados).
* **Especificidad:** $\frac{VN}{VN + FP}$. Mide qué tan bien evitamos confundir el fondo, el disco óptico o lesiones con vasos sanguíneos.
* **Costo computacional:** Tiempo de inferencia por imagen en CPU (en milisegundos o segundos) y cantidad de parámetros del modelo.

---

## 7. Limitaciones y Riesgos que Debemos Cuidar

Tener claros estos puntos desde el inicio evitará errores metodológicos y nos dará material excelente para la sección de *Discusión* del artículo:

* **Fuga de datos (*Data Leakage*):** Nunca mezclar parches de una misma retina entre entrenamiento y validación, o las métricas saldrán falsamente infladas.
* **Desbalance de clases:** Si usamos solo entropía cruzada binaria (BCE) para entrenar la U-Net, la red tenderá a predecir todo como fondo. Debemos usar **BCE + Dice Loss**.
* **Falsos positivos en PDI clásico:** Otsu y *Top-Hat* suelen confundir los bordes del disco óptico o hemorragias con vasos sanguíneos.
* **Dependencia de GPU para entrenar:** Entrenar la Mini-U-Net en CPU será demasiado lento; usaremos Google Colab o Kaggle para el entrenamiento, pero mediremos el tiempo de prueba (inferencia) en una misma CPU para que la comparativa con el Brazo A sea justa.

---

## 8. Estructura de Trabajo y Repositorio Sugerido

Para trabajar en paralelo sin pisarnos el código, mantendremos esta estructura modular:

```text
retina-vessel-segmentation/
├── data/               # Datasets DRIVE y STARE (no subir datos pesados a Git)
├── src/
│   ├── classic_pdi.py      # Brazo A: Canal verde, CLAHE, Top-Hat, Otsu/Entropía
│   ├── preprocessing.py    # Funciones compartidas de realce y normalización
│   ├── dataset.py          # Corte de parches y data augmentation sin leakage
│   ├── unet_light.py       # Arquitectura Mini-U-Net en PyTorch
│   ├── losses_metrics.py   # BCE+Dice Loss y cálculo de Dice, Jaccard, Recall, Spec
│   └── inference_eval.py   # Reconstrucción de parches, cronómetro CPU y mapas de error
├── experiments/
│   ├── train.py            # Script único para entrenar Brazo B (--mode raw) y C (--mode clahe)
│   └── evaluate_all.py     # Evaluación final de los 3 brazos y exportación de tablas
└── results/            # Gráficas, pesos guardados (.pth) y tablas para el artículo
```

### Posible división inicial de tareas en el equipo
* **Módulo PDI Clásico:** Desarrollo, ajuste de parámetros y comparación Otsu vs. Máxima Entropía (Brazo A).
* **Módulo Deep Learning:** Preparación de parches sin *data leakage*, implementación de Mini-U-Net y entrenamientos en GPU (Brazos B y C).
* **Módulo Evaluación y Redacción Científica:** Scripts de métricas unificadas, generación de mapas de error, prueba *cross-dataset* en STARE, revisión bibliográfica y estructura del artículo IMRaD.