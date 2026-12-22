"""Utilidades comunes: normalización, semillas, E/S, intervalos de confianza."""
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch

IMAGE_SIZE = 256  # resolución del plan experimental (256 x 256)

# --------------------------------------------------------------------------
# Contrato de normalización
# --------------------------------------------------------------------------
# Las imágenes se leen en RGB, se escalan a [0, 1] y después se normalizan:
#     x_norm = (x_01 - mean) / std
#
# "gan": mean = std = 0.5  ->  x_norm en [-1, 1], el mismo rango que produce
#        un generador con salida tanh. Así, el segmentador S puede recibir
#        directamente las imágenes sintéticas al calcular L_seg, sin
#        conversiones adicionales. Es la normalización por defecto de S.
# "imagenet": estadísticas de ImageNet, necesarias para el encoder
#        preentrenado del evaluador E (DeepLabV3+ con ResNet-50).
#
# La normalización usada se guarda en cada checkpoint y se lee de ahí al
# evaluar, predecir o usar S como supervisor, para que nunca se desincronice.
NORMALIZATIONS: Dict[str, Dict[str, List[float]]] = {
    "gan": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "imagenet": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}
DEFAULT_NORMALIZATION = {"resunetpp": "gan", "deeplabv3plus": "imagenet"}


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_ids(path: Path) -> List[str]:
    """Lee una lista de identificadores (uno por línea; ignora vacías y comentarios '#')."""
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                ids.append(line)
    return ids


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def bootstrap_ci(values: Iterable[float], n_resamples: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Dict[str, float]:
    """Media e intervalo de confianza percentil por bootstrap (remuestreo de imágenes)."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_resamples, v.size))
    means = v[idx].mean(axis=1)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(v.size),
    }


def resolve_device(requested: str = "auto") -> torch.device:
    """Prioridad en modo auto: CUDA (GPU NVIDIA) > MPS (Mac con Apple Silicon) > CPU."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def bf16_available(device: torch.device) -> bool:
    # bf16 solo en GPU NVIDIA compatibles. En MPS (Mac) y CPU se entrena en float32,
    # que es lo más estable y suficiente para un modelo de 4 M de parámetros.
    return device.type == "cuda" and torch.cuda.is_bf16_supported()
