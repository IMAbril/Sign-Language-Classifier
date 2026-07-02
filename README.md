# Sign Language MNIST Classifier 🤟 / Clasificador de Lenguaje de Señas

*Read this in [English](#english-version) | Leer en [Español](#versión-en-español)*

---

## English Version

### 📌 Project Overview

This project focuses on building a machine learning pipeline to classify American Sign Language (ASL) hand gestures using the **Sign Language MNIST** dataset. The goal is to translate 24 static alphabet gestures (excluding 'J' and 'Z') from 28x28 grayscale images into their corresponding text labels.

The project heavily emphasizes efficiency, exploring dimensionality reduction techniques to create a lightweight model suitable for real-time or edge-device deployment without sacrificing predictive power.

> 🌐 **Live demo (runs in your browser):** **https://imabril.github.io/Sign-Language-Classifier/** — no install required; the whole app runs client-side via [stlite](https://github.com/whitphx/stlite) (WebAssembly).
> 🔎 **Technical review:** see [`ANALYSIS.md`](ANALYSIS.md) for a critical write-up of the pipeline — including a **data-leakage** finding, engineering fixes, and a scalability roadmap.
> 🖥️ **Run locally:** `streamlit run app.py` to test the classifier on dataset samples or your own images (see [Web Demo](#-web-demo)).

### 📊 Dataset Download Instructions

Due to storage limits and best practices, the dataset is not included in this repository. To run this project, you must download the data manually:

1. Visit the [Sign Language MNIST dataset on Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist).
2. Download the archive and extract it.
3. Place the following files into the `input/` directory of this project:
* `sign_mnist_train.csv`
* `sign_mnist_test.csv`



### 🏗️ Project Structure

```text
.
├── app.py               # Interactive Streamlit web demo
├── ANALYSIS.md          # Technical review + roadmap (data leakage, fixes)
├── assets/samples/      # Bundled sample images (one per letter) for the demo
├── input/               # Raw data goes here (gitignored)
├── models/              # Serialized trained models (.bin)
├── notebooks/           # Jupyter notebooks with detailed analysis
│   ├── 01_EDA.ipynb
│   ├── 02_model-selection.ipynb
│   └── 03_evaluation-and-report.ipynb
├── report/              # Output predictions
├── scripts/             # Helper scripts (e.g. generate_samples.py)
├── src/                 # Python source code
│   ├── config.py        # Paths, label mapping, hyperparameters
│   ├── create_folds.py  # Stratified K-Fold generator (+ leakage notes)
│   ├── inference.py     # Shared load/transform/predict layer (CLI + web)
│   ├── image_utils.py   # Image preprocessing for uploads
│   ├── train.py         # Cross-validation training script
│   ├── train_final_model.py
│   └── predict_test.py
├── tests/               # Pytest suite
├── web/                 # stlite (in-browser) app source for GitHub Pages
│   ├── index.html
│   └── streamlit_app.py
├── .github/workflows/   # CI (ruff + pytest) and Pages deploy
├── environment.yml      # Conda environment file
└── requirements.txt     # Pip requirements file

```

### 🧠 Methodology & Results

1. **Exploratory Data Analysis (EDA) & PCA:**
* Images display high spatial redundancy. Backgrounds are mostly static, with the variance concentrated around the fingers.
* Principal Component Analysis (PCA) was used to compress the 784-pixel space. Retaining just **35 components** explained 85% of the variance while perfectly preserving morphological integrity.


2. **Model Selection:**
* Evaluated 5 baseline and non-linear models (Logistic Regression, k-NN, SVM, Random Forest, MLP) using Stratified 5-Fold Cross-Validation.
* **Selected Model:** Multi-Layer Perceptron (MLP) with a hidden layer of `(128,)`, with an extremely small memory footprint (~0.48 MB) and high inference speed (<0.2 ms per sample).
* ⚠️ **Honest metric:** the near-perfect cross-validation score is **inflated by data leakage** (the dataset is built from augmented near-duplicates split across folds). The trustworthy figure is the hold-out test score below. See [`ANALYSIS.md`](ANALYSIS.md).


3. **Final Evaluation:**
* Evaluated on an unseen hold-out test set, the final pipeline (Scaler + PCA + MLP) achieved an **Average Macro F1-Score of 0.80** (accuracy 0.82) — this is the project's headline metric.
* Error analysis revealed that the model struggles primarily with highly similar morphological gestures compressed into the latent space (e.g., K vs U, T vs X).



### 🚀 Setup & Execution

**1. Environment Setup**
You can use `conda` or `pip` to install the dependencies:

```bash
# Using Conda
conda env create -f environment.yml
conda activate signlang

# Using Pip
pip install -r requirements.txt

```

**2. Running the Pipeline**
*Generate stratified folds for validation:*

```bash
python -m src.create_folds

```

*Train the final production model on the entire training set:*

```bash
python -m src.train_final_model --model mlp

```

*Run predictions on the test set and evaluate:*

```bash
python -m src.predict_test --model_path models/final_mlp_n35.bin

```

### 🖥️ Web Demo

An interactive [Streamlit](https://streamlit.io/) app lets you test the classifier without any dataset:

```bash
streamlit run app.py
```

- **Dataset sample tab:** pick any of the 24 letters and see the prediction + top-5 confidence bars. Sample images are bundled in `assets/samples/`, so the demo works out of the box.
- **Upload tab:** upload your own image; it is converted to grayscale, autocontrasted and resized to 28×28 before classification. Note that real-world photos differ from the training distribution, so accuracy on arbitrary images is lower (see [`ANALYSIS.md`](ANALYSIS.md)).

#### 🌐 Live on GitHub Pages (no server, no install)

The same app is deployed to **GitHub Pages** at **https://imabril.github.io/Sign-Language-Classifier/**. GitHub Pages only serves static files, so the app runs **entirely in the browser** via [stlite](https://github.com/whitphx/stlite) (Streamlit compiled to WebAssembly/Pyodide). The trained pipeline is exported to plain NumPy weights (`scripts/export_model.py`), so the browser needs no scikit-learn.

Build and preview the static site locally:

```bash
python -m scripts.build_web _site      # assembles _site/ (HTML + weights + samples)
python -m http.server -d _site 8000    # open http://localhost:8000
```

Deployment is automated by `.github/workflows/deploy-pages.yml` on every push to `main`.
**One-time setup:** in the repository, go to *Settings → Pages → Build and deployment → Source: **GitHub Actions***.

> Alternative hosting (real server, faster first load): [Streamlit Community Cloud](https://streamlit.io/cloud) or [Hugging Face Spaces](https://huggingface.co/spaces) pointing at `app.py`.

### 🧪 Testing

```bash
pip install -r requirements.txt
pytest          # 37 unit tests (use only the committed model + bundled samples)
ruff check .    # lint
```

CI runs `ruff` + `pytest` on every push via GitHub Actions (`.github/workflows/ci.yml`).

---

## Versión en Español

### 📌 Resumen del Proyecto

Este proyecto se centra en la construcción de un pipeline de Machine Learning para clasificar gestos del Alfabeto Manual Americano (ASL) utilizando el dataset **Sign Language MNIST**. El objetivo es traducir 24 gestos estáticos del alfabeto (excluyendo la 'J' y la 'Z') a partir de imágenes en escala de grises de 28x28 píxeles.

El proyecto pone un fuerte énfasis en la eficiencia operativa, explorando técnicas de reducción de dimensionalidad para crear un modelo ligero, ideal para implementaciones en tiempo real o en dispositivos de bajos recursos, sin sacrificar la capacidad predictiva.

> 🌐 **Demo en vivo (corre en tu navegador):** **https://imabril.github.io/Sign-Language-Classifier/** — sin instalar nada; la app corre 100% en el cliente vía [stlite](https://github.com/whitphx/stlite) (WebAssembly).
> 🔎 **Revisión técnica:** consulta [`ANALYSIS.md`](ANALYSIS.md) para un análisis crítico del pipeline — incluye un hallazgo de **fuga de datos**, correcciones de ingeniería y una hoja de ruta de escalabilidad.
> 🖥️ **Ejecutar localmente:** `streamlit run app.py` para probar el clasificador con muestras del dataset o tus propias imágenes (ver [Demo Web](#-demo-web)).

### 📊 Instrucciones para Descargar los Datos

Debido a límites de almacenamiento y buenas prácticas, el conjunto de datos no está incluido en este repositorio. Para ejecutar este proyecto, debes descargar los datos manualmente:

1. Visita el [dataset Sign Language MNIST en Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist).
2. Descarga el archivo y extráelo.
3. Ubica los siguientes archivos dentro de la carpeta `input/` de este proyecto:
* `sign_mnist_train.csv`
* `sign_mnist_test.csv`



### 🏗️ Estructura del Proyecto

```text
.
├── app.py               # Demo web interactiva (Streamlit)
├── ANALYSIS.md          # Revisión técnica + roadmap (fuga de datos, correcciones)
├── assets/samples/      # Imágenes de ejemplo (una por letra) para la demo
├── input/               # Datos crudos (ignorado en git)
├── models/              # Modelos entrenados serializados (.bin)
├── notebooks/           # Notebooks de Jupyter con análisis detallado
│   ├── 01_EDA.ipynb
│   ├── 02_model-selection.ipynb
│   └── 03_evaluation-and-report.ipynb
├── report/              # Predicciones de salida
├── scripts/             # Scripts auxiliares (p. ej. generate_samples.py)
├── src/                 # Código fuente en Python
│   ├── config.py        # Rutas, mapeo de etiquetas, hiperparámetros
│   ├── create_folds.py  # Generador Stratified K-Fold (+ notas de fuga)
│   ├── inference.py     # Capa compartida load/transform/predict (CLI + web)
│   ├── image_utils.py   # Preprocesado de imágenes para subidas
│   ├── train.py         # Script de entrenamiento para validación cruzada
│   ├── train_final_model.py
│   └── predict_test.py
├── tests/               # Suite de Pytest
├── web/                 # Código de la app stlite (en el navegador) para Pages
│   ├── index.html
│   └── streamlit_app.py
├── .github/workflows/   # CI (ruff + pytest) y despliegue a Pages
├── environment.yml      # Archivo de entorno Conda
└── requirements.txt     # Archivo de dependencias Pip

```

### 🧠 Metodología y Resultados

1. **Análisis Exploratorio (EDA) y PCA:**
* Las imágenes presentan una alta redundancia espacial. Los fondos son estáticos, concentrándose la varianza en los dedos.
* Se utilizó Análisis de Componentes Principales (PCA) para comprimir el espacio de 784 píxeles. Retener solo **35 componentes** explicó el 85% de la varianza, preservando perfectamente la integridad morfológica.


2. **Selección de Modelo:**
* Se evaluaron 5 arquitecturas (Regresión Logística, k-NN, SVM, Random Forest, MLP) usando Stratified 5-Fold Cross-Validation.
* **Modelo Seleccionado:** Perceptrón Multicapa (MLP) con una capa oculta de `(128,)`, con una huella de memoria extremadamente baja (~0.48 MB) y alta velocidad de inferencia (<0.2 ms por muestra).
* ⚠️ **Métrica honesta:** el F1 casi perfecto en validación cruzada está **inflado por fuga de datos** (el dataset se genera con cuasi-duplicados aumentados repartidos entre folds). La cifra fiable es el resultado en test que aparece abajo. Ver [`ANALYSIS.md`](ANALYSIS.md).


3. **Evaluación Final:**
* Al evaluarse en el conjunto de prueba nunca visto (Hold-out), el pipeline final (Scaler + PCA + MLP) logró un **F1-Score Macro Promedio de 0.80** (accuracy 0.82) — esta es la métrica principal del proyecto.
* El análisis de errores reveló confusiones en gestos con morfologías muy similares que se solapan en el espacio latente (ej. K vs U, T vs X).



### 🚀 Configuración y Ejecución

**1. Preparar el Entorno**
Puedes usar `conda` o `pip` para instalar las dependencias:

```bash
# Usando Conda
conda env create -f environment.yml
conda activate signlang

# Usando Pip
pip install -r requirements.txt

```

**2. Ejecutar el Pipeline**
*Generar los particionamientos (folds) para la validación:*

```bash
python -m src.create_folds

```

*Entrenar el modelo final de producción usando todos los datos de entrenamiento:*

```bash
python -m src.train_final_model --model mlp

```

*Realizar predicciones sobre el conjunto de prueba y evaluar:*

```bash
python -m src.predict_test --model_path models/final_mlp_n35.bin

```

### 🖥️ Demo Web

Una app interactiva de [Streamlit](https://streamlit.io/) permite probar el clasificador sin necesidad del dataset:

```bash
streamlit run app.py
```

- **Pestaña de muestras:** elige cualquiera de las 24 letras y ve la predicción + barras de confianza (top-5). Las imágenes de ejemplo vienen incluidas en `assets/samples/`, así que la demo funciona sin descargar nada.
- **Pestaña de subida:** sube tu propia imagen; se convierte a escala de grises, se le aplica autocontraste y se redimensiona a 28×28 antes de clasificar. Ten en cuenta que las fotos reales difieren de la distribución de entrenamiento, por lo que la precisión sobre imágenes arbitrarias es menor (ver [`ANALYSIS.md`](ANALYSIS.md)).

#### 🌐 En vivo en GitHub Pages (sin servidor, sin instalar)

La misma app está desplegada en **GitHub Pages** en **https://imabril.github.io/Sign-Language-Classifier/**. Como GitHub Pages solo sirve ficheros estáticos, la app corre **enteramente en el navegador** mediante [stlite](https://github.com/whitphx/stlite) (Streamlit compilado a WebAssembly/Pyodide). El pipeline entrenado se exporta a pesos NumPy (`scripts/export_model.py`), así que el navegador no necesita scikit-learn.

Construir y previsualizar el sitio estático en local:

```bash
python -m scripts.build_web _site      # ensambla _site/ (HTML + pesos + muestras)
python -m http.server -d _site 8000    # abre http://localhost:8000
```

El despliegue está automatizado por `.github/workflows/deploy-pages.yml` en cada push a `main`.
**Configuración única:** en el repositorio, ve a *Settings → Pages → Build and deployment → Source: **GitHub Actions***.

> Hosting alternativo (servidor real, primera carga más rápida): [Streamlit Community Cloud](https://streamlit.io/cloud) o [Hugging Face Spaces](https://huggingface.co/spaces) apuntando a `app.py`.

### 🧪 Testing

```bash
pip install -r requirements.txt
pytest          # 37 tests unitarios (usan solo el modelo commiteado + muestras incluidas)
ruff check .    # linting
```

CI ejecuta `ruff` + `pytest` en cada push mediante GitHub Actions (`.github/workflows/ci.yml`).


