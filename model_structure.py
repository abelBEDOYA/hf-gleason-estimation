# save_vit_graph.py
from __future__ import annotations
from pathlib import Path

import torch
import timm
from torchview import draw_graph

def main() -> None:
    model = timm.create_model("vit_base_patch16_224", num_classes=0, pretrained=False)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)

    graph = draw_graph(model, input_data=dummy, expand_nested=True, roll=False, depth=5)

    out_dir = Path("images")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vit_base_patch16_224_graph"  # sin .png; render lo añade
    graph.visual_graph.render(out_path, format="png", cleanup=True)
    print(f"Grafo guardado en: {out_path}.png")

if __name__ == "__main__":
    main()