# Análisis Técnico y Roadmap / Technical Review & Roadmap

*Leer en [Español](#versión-en-español) | Read in [English](#english-version)*

Este documento acompaña al proyecto como revisión crítica de nivel *portfolio*:
identifica los puntos débiles, explica las correcciones aplicadas y propone una hoja
de ruta de mejora y escalabilidad.

---

## Versión en Español

### 1. El punto crítico: fuga de datos en la validación cruzada

**Síntoma.** El README original titulaba con un *F1-Score de 1.0 en validación cruzada*.
Un 1.0 perfecto en un problema de visión de 24 clases es, casi siempre, una señal de
alarma, no de éxito.

**Causa.** *Sign Language MNIST* se construyó **aumentando artificialmente ~1.700
fotografías originales** (rotaciones, cambios de brillo/contraste, recortes). El
resultado son miles de imágenes cuasi-duplicadas derivadas de la misma mano original.
`src/create_folds.py` reparte esas filas con un `StratifiedKFold` **aleatorio**, de modo
que casi cada imagen de validación tiene un gemelo casi idéntico en el conjunto de
entrenamiento. El modelo no generaliza: **memoriza** y luego reconoce copias. Esto es
un caso de manual de *data leakage*.

**Evidencia empírica** (reproducible con los scripts de este repo):

| Métrica                                   | Macro-F1 |
|-------------------------------------------|:--------:|
| CV aleatoria (3-fold) sobre `train`       | **1.0000** |
| Hold-out sobre `sign_mnist_test.csv`      | **0.8037** |

El salto de 1.00 → 0.80 es exactamente la brecha que la fuga oculta.

**Corrección aplicada.**
- Se documenta la fuga en el docstring de `src/create_folds.py`.
- La **métrica oficial** del proyecto pasa a ser el **Macro-F1 de test = 0.80** (hold-out
  independiente), no la CV. `src/predict_test.py` ahora imprime accuracy y macro-F1.
- El dataset no incluye un identificador de la imagen original, por lo que un `GroupKFold`
  sin fuga **no es posible** solo con los CSV. Se deja explícito como limitación conocida.

### 2. Puntos débiles de ingeniería (corregidos)

| Debilidad | Antes | Ahora |
|---|---|---|
| Inferencia duplicada | `predict_test.py` reimplementaba carga + transform | Módulo único `src/inference.py` reutilizado por CLI y web |
| Rutas frágiles | Rutas relativas al *cwd* en `config.py` | Ancladas al root con `pathlib` (`PROJECT_ROOT`) |
| Mapa etiqueta→letra | Solo en notebooks | Fuente única `config.LABELS` (24 clases, sin J/Z) |
| Sin tests ni CI | — | `pytest` (37 tests) + GitHub Actions (`ruff` + `pytest`) |
| Entornos incoherentes | `environment.yml` sin pinear vs `requirements` pineado | `scikit-learn==1.7.2` fijado (coincide con el `.bin` serializado) |
| Sin demo | Solo notebooks/CLI | App **Streamlit** interactiva (`app.py`) |

### 3. La trampa de distribución en la demo web

El modelo espera imágenes **28×28 en escala de grises, con la mano recortada y centrada**.
Una web que acepte *cualquier* foto rendirá mucho peor de lo que sugiere el 0.80: las fotos
reales tienen fondos, iluminación y encuadres distintos (*distribution shift*). Por eso la
interfaz:
- Ofrece una **galería del test set** (rinde como el 0.80 real).
- Permite **subir imágenes** con preprocesado honesto (gris → autocontraste → 28×28) y
  **avisa explícitamente** de la limitación.

### 4. Roadmap de mejora y escalabilidad

**Modelado**
- **CNN pequeña + data augmentation.** Una CNN de 2-3 bloques convolucionales suele llevar
  el macro-F1 de test de ~0.80 a **>0.95** y, con augmentation coherente con el dominio
  (traslaciones, iluminación), reduce el *shift* real.
- **Detección de duplicados** (hash perceptual / correlación) para cuantificar la redundancia
  y, si se consiguieran los originales, construir un `GroupKFold` honesto.

**Producto / despliegue**
- **Reconocimiento en vivo** con webcam + *MediaPipe Hands* para recortar y normalizar la
  mano antes de clasificar (ataca directamente el *distribution shift*).
- **Export a ONNX** para inferencia ultraligera y portable (web/edge).
- **Dockerfile** + despliegue en *Streamlit Community Cloud* / *Hugging Face Spaces*.

**MLOps**
- **Barrido de hiperparámetros reproducible** desde `src/` (hoy vive en el notebook 02).
- **Tracking de experimentos** (MLflow) y versionado de modelos.
- Sustituir `print` por `logging`.

---

## English Version

### 1. The critical issue: data leakage in cross-validation

**Symptom.** The original README headlined a *1.0 cross-validation F1-Score*. A perfect
1.0 on a 24-class vision task is almost always a red flag, not a win.

**Cause.** *Sign Language MNIST* was built by **heavily augmenting ~1,700 original
photographs** (rotations, brightness/contrast jitter, crops), producing thousands of
near-duplicate images from the same original hand. `src/create_folds.py` splits those rows
with a **random** `StratifiedKFold`, so almost every validation image has a near-identical
twin in the training set. The model doesn't generalise — it **memorises** and then
recognises copies. A textbook case of *data leakage*.

**Empirical evidence** (reproducible with this repo's scripts):

| Metric                                     | Macro-F1 |
|--------------------------------------------|:--------:|
| Random 3-fold CV on `train`                | **1.0000** |
| Hold-out on `sign_mnist_test.csv`          | **0.8037** |

The 1.00 → 0.80 drop is exactly the gap the leak hides.

**Fix applied.**
- The leak is documented in the docstring of `src/create_folds.py`.
- The project's **headline metric** is now the **hold-out test Macro-F1 = 0.80**, not CV.
  `src/predict_test.py` now prints accuracy and macro-F1.
- The dataset ships no original-image id, so a leak-free `GroupKFold` **is not possible**
  from the CSVs alone. This is stated as a known limitation.

### 2. Engineering weaknesses (fixed)

| Weakness | Before | Now |
|---|---|---|
| Duplicated inference | `predict_test.py` re-implemented load + transform | Single `src/inference.py` reused by CLI and web |
| Fragile paths | cwd-relative paths in `config.py` | Anchored to root via `pathlib` (`PROJECT_ROOT`) |
| Label→letter map | Only in notebooks | Single source `config.LABELS` (24 classes, no J/Z) |
| No tests / CI | — | `pytest` (37 tests) + GitHub Actions (`ruff` + `pytest`) |
| Inconsistent envs | unpinned `environment.yml` vs pinned `requirements` | `scikit-learn==1.7.2` pinned (matches the serialized `.bin`) |
| No demo | Notebooks/CLI only | Interactive **Streamlit** app (`app.py`) |

### 3. The distribution trap in the web demo

The model expects **28×28 grayscale, tightly-cropped, centered hands**. A web app that
accepts *any* photo will perform far worse than the 0.80 suggests: real photos have
different backgrounds, lighting and framing (*distribution shift*). The interface therefore:
- Offers a **test-set gallery** (performs at the honest ~0.80).
- Allows **image upload** with honest preprocessing (grayscale → autocontrast → 28×28) and
  an **explicit warning** about the limitation.

### 4. Improvement & scalability roadmap

**Modelling**
- **Small CNN + data augmentation.** A 2–3 block CNN typically lifts the test macro-F1 from
  ~0.80 to **>0.95**, and domain-consistent augmentation reduces real-world shift.
- **Duplicate detection** (perceptual hashing / correlation) to quantify redundancy and,
  given the originals, build an honest `GroupKFold`.

**Product / deployment**
- **Live webcam recognition** with *MediaPipe Hands* to crop/normalise the hand before
  classification — directly attacks the distribution shift.
- **ONNX export** for ultra-light, portable inference (web/edge).
- **Dockerfile** + deployment to *Streamlit Community Cloud* / *Hugging Face Spaces*.

**MLOps**
- **Reproducible hyperparameter sweep** from `src/` (currently lives in notebook 02).
- **Experiment tracking** (MLflow) and model versioning.
- Replace `print` with `logging`.
