from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = PROJECT_ROOT / "self-supervised-prostate-cancer" / "model-checkpoint-dinov1-mlp.pt"
DEFAULT_CONFIG = PROJECT_ROOT / "self-supervised-prostate-cancer" / "config.json"
DEFAULT_IMAGE = PROJECT_ROOT / "images" / "histology.png"


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone_state(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint: {ckpt_path}")

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    student = obj.get("student")
    if not isinstance(student, (dict, OrderedDict)):
        raise RuntimeError("Checkpoint sin clave 'student' con state_dict.")

    # Nos quedamos solo con el backbone DINO.
    state: Dict[str, torch.Tensor] = {}
    prefix = "module.backbone."
    for key, value in student.items():
        if key.startswith(prefix):
            state[key[len(prefix) :]] = value
    if not state:
        raise RuntimeError("No se encontraron pesos del backbone en el checkpoint.")
    return state


def build_backbone(state: Dict[str, torch.Tensor], device: torch.device):
    try:
        import timm
    except ImportError as err:  # pragma: no cover - depende del entorno
        raise SystemExit(
            "Falta 'timm'. Instala con: pip install timm\n"
            "Entorno sugerido: conda run -n gleason pip install timm"
        ) from err

    model = timm.create_model("vit_base_patch16_224", num_classes=0, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("Aviso: claves faltantes:", missing)
        print("Aviso: claves inesperadas:", unexpected)
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: Path, processor: AutoImageProcessor, device: torch.device) -> torch.Tensor:
    if not image_path.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {image_path}")
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    return inputs["pixel_values"].to(device)


def forward_embed(model: torch.nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        outputs = model(pixel_values)

    if isinstance(outputs, torch.Tensor):
        embedding = outputs
    elif isinstance(outputs, (tuple, list)) and outputs:
        embedding = outputs[0]
    else:  # pragma: no cover - ruta defensiva
        raise RuntimeError("Formato de salida no soportado para embeddings.")

    # Salida esperada: (batch, embed_dim). Tomamos el primero del batch.
    return embedding[0].detach().cpu()


def save_embedding(embedding: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, embedding.numpy())
    else:
        torch.save(embedding, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extrae embeddings CLS del backbone DINO ViT-B/16 usando el "
            "checkpoint auto-supervisado model-checkpoint-dinov1-mlp.pt."
        )
    )
    parser.add_argument("image", nargs="?", default=str(DEFAULT_IMAGE), help=f"Ruta a la imagen (por defecto {DEFAULT_IMAGE})")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Ruta al checkpoint DINO (.pt).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Ruta al config.json (para preprocesado).")
    parser.add_argument("--device", default="auto", help="cpu, cuda, cuda:0, mps... (auto intenta GPU).")
    parser.add_argument("--save", default="", help="Opcional: ruta para guardar el embedding (.pt o .npy).")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    device = pick_device(args.device)
    state = load_backbone_state(Path(args.ckpt))
    model = build_backbone(state, device)
    processor = AutoImageProcessor.from_pretrained(args.config)

    pixel_values = preprocess_image(Path(args.image), processor, device)
    print(pixel_values)
    print(type(pixel_values))
    print(pixel_values.shape)

    embedding = forward_embed(model, pixel_values)

    print(f"Embedding shape: {tuple(embedding.shape)} (ej. 768 dims para ViT-B/16)")
    if args.save:
        save_path = Path(args.save)
        save_embedding(embedding, save_path)
        print(f"Embedding guardado en: {save_path}")
        


if __name__ == "__main__":
    main()

