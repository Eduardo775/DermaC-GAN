"""
Datos para DermaSPADE-ADA.

Cada muestra es un trío (imagen, máscara m, clase c):
  * imagen: PNG 256 x 256 preprocesado (el mismo preprocesamiento del bloque 1),
    convertido a RGB en [-1, 1];
  * máscara m: máscara binaria generada por S (corrida A3), {0, 1};
  * clase c: diagnóstico de HAM10000 (7 clases), leído de HAM10000_metadata.csv.

Mapa semántico (condicionamiento espacial y semántico a la vez):
  canal 0       = fondo (piel)
  canal 1 + k   = lesión de la clase k, k = 0..6 (orden de CLASSES)
Es decir, los píxeles de la lesión llevan la etiqueta de su diagnóstico.
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # orden fijo (alfabético)
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
SEMANTIC_NC = NUM_CLASSES + 1  # fondo + 7 clases de lesión
MEL = CLASS_INDEX["mel"]


def read_ids(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def read_metadata_dx(path: Path) -> Dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        dialect = csv.Sniffer().sniff(f.read(4096), delimiters=",\t")
        f.seek(0)
        return {r["image_id"].strip('"'): r["dx"].strip('"') for r in csv.DictReader(f, dialect=dialect)}


def read_split_ids(splits_csv: Path, split: str, dx: Optional[str] = None) -> List[str]:
    """IDs de una partición de splits/ham10000_lesion_seed0.csv (opcionalmente de una clase)."""
    with open(splits_csv, newline="", encoding="utf-8") as f:
        return sorted(r["image_id"] for r in csv.DictReader(f)
                      if r["split"] == split and (dx is None or r["dx"] == dx))


def make_label_map(mask: torch.Tensor, cls: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """
    mask: (N, 1, H, W) en {0, 1}; cls: (N,) índices 0..6.
    Devuelve el mapa one-hot (N, 1 + num_classes, H, W).
    """
    n, _, h, w = mask.shape
    label = torch.zeros(n, 1 + num_classes, h, w, device=mask.device, dtype=mask.dtype)
    label[:, 0:1] = 1.0 - mask
    idx = (1 + cls).view(n, 1, 1, 1).expand(n, 1, h, w)
    label.scatter_(1, idx, mask)
    return label


class LesionDataset(Dataset):
    """
    images_dir: carpeta con <id>.png (imágenes preprocesadas).
    masks_dir:  carpeta con <id>.png (máscaras de S, 0/255).
    mirror: reflejos horizontal/vertical y rotaciones de 90° aplicados igual a
            imagen y máscara (la dermatoscopia no tiene orientación canónica).
            Es aumento de datos estándar, independiente de ADA.
    """

    def __init__(self, ids: Sequence[str], images_dir: Path, masks_dir: Path, dx_map: Dict[str, str],
                 mirror: bool = True, fixed_class: Optional[int] = None):
        self.ids = list(ids)
        self.images_dir, self.masks_dir = Path(images_dir), Path(masks_dir)
        self.mirror = mirror
        missing = [i for i in self.ids if i not in dx_map]
        if missing and fixed_class is None:
            raise ValueError(f"{len(missing)} IDs sin diagnóstico en los metadatos (p. ej. {missing[:3]})")
        self.cls = [fixed_class if fixed_class is not None else CLASS_INDEX[dx_map[i]] for i in self.ids]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        sid = self.ids[i]
        img = cv2.imread(str(self.images_dir / f"{sid}.png"), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(self.masks_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            raise FileNotFoundError(f"No se encontró la imagen o la máscara de {sid}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 127.5 - 1.0
        m = torch.from_numpy((msk > 127).astype(np.float32))[None]
        if self.mirror:
            if torch.rand(()) < 0.5:
                x, m = x.flip(-1), m.flip(-1)
            if torch.rand(()) < 0.5:
                x, m = x.flip(-2), m.flip(-2)
            k = int(torch.randint(0, 4, ()))
            if k:
                x, m = torch.rot90(x, k, (-2, -1)), torch.rot90(m, k, (-2, -1))
        return x.contiguous(), m.contiguous(), torch.tensor(self.cls[i], dtype=torch.long), sid
