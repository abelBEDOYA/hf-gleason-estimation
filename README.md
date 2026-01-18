# HF Gleason Estimation

Este repositorio utiliza el modelo de deep learning [buseyaren/self-supervised-prostate-cancer](https://huggingface.co/buseyaren/self-supervised-prostate-cancer) de Hugging Face para la estimación del Gleason Score a partir de imágenes histológicas.

## Requisitos

- Python 3.10
- pip
- Dependencias (especificadas en `requirements.txt`):
  - `transformers==4.36.0`
  - `torch==2.0.0`
  - `Pillow==9.4.0`

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/tu-usuario/hf-gleason-estimation.git
   cd hf-gleason-estimation
   ```

2. (Opcional) Clona el repositorio del modelo de Hugging Face si quieres tener los archivos localmente:
   ```bash
   git clone https://huggingface.co/buseyaren/self-supervised-prostate-cancer
   ```

3. Crea y activa un entorno de Conda (recomendado con Python 3.10):
   ```bash
   conda create -n gleason python=3.10 -y
   conda activate gleason
   ```

4. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

## Uso

Para ejecutar la clasificación en una imagen (por defecto busca `example_tile.png` en la raíz del proyecto):

```bash
python classify_prostate.py
```

También puedes especificar la ruta de una imagen personalizada:

```bash
python classify_prostate.py path/to/your/image.png
```

## Modelo Utilizado

El modelo utilizado es un Vision Transformer (ViT) preentrenado de forma auto-supervisada para la clasificación de cáncer de próstata.
- **Model ID:** `buseyaren/self-supervised-prostate-cancer`
