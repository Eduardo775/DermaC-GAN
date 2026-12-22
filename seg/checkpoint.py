"""Guardado y carga de checkpoints con sus metadatos (arquitectura, normalización, tamaño)."""
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

from .models import build_model

FORMAT_VERSION = 1


def save_checkpoint(path: Path, model: nn.Module, arch: str, normalization: Dict, image_size: int,
                    epoch: int, metrics: Dict, config: Dict) -> None:
    """Solo se guardan tipos simples para poder cargar con torch.load(weights_only=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convierte cualquier objeto no primitivo (Path, TorchVersion, ...) a texto.
    config = json.loads(json.dumps(config, default=str))
    normalization = json.loads(json.dumps(normalization, default=str))
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "arch": arch,
            "normalization": normalization,  # {"name", "mean", "std"}
            "image_size": int(image_size),
            "epoch": int(epoch),
            "metrics": {k: float(v) for k, v in metrics.items()},
            "config": config,
            "model_state": model.state_dict(),
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> Tuple[nn.Module, Dict]:
    """Reconstruye el modelo desde el checkpoint y lo deja en modo evaluación."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Versión de checkpoint no soportada: {ckpt.get('format_version')}")
    # El encoder no necesita pesos de ImageNet: se sobrescriben con los del checkpoint.
    model = build_model(ckpt["arch"], pretrained_encoder=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, meta
