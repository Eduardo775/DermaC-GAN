"""
Conjunto de datos y aumentos.

Lee las imágenes ya preprocesadas (PNG 256 x 256) generadas por preprocess.py.
Los aumentos se aplican de forma sincronizada a imagen y máscara mediante
torchvision.transforms.v2 (tv_tensors): las transformaciones geométricas se
aplican a ambas (la máscara con interpolación de vecino más cercano) y las de
color solo a la imagen.
"""
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2


def build_train_transform() -> v2.Compose:
    """Aumentos geométricos y de color del plan (sección 4.2, corrida A1)."""
    return v2.Compose(
        [
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomApply(
                [v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1))],
                p=0.5,
            ),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        ]
    )


class SegmentationDataset(Dataset):
    """
    Devuelve (imagen normalizada float32 (3,H,W), máscara float32 (1,H,W) en {0,1}, id).
    Si with_masks=False, la máscara es un tensor vacío (para predicción).
    """

    def __init__(
        self,
        data_dir: Path,
        ids: Sequence[str],
        mean: Sequence[float],
        std: Sequence[float],
        train: bool = False,
        with_masks: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.ids: List[str] = list(ids)
        self.train = train
        self.with_masks = with_masks
        self.transform: Optional[v2.Compose] = build_train_transform() if train else None
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        missing = [i for i in self.ids if not (self.data_dir / "images" / f"{i}.png").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} imágenes no encontradas en {self.data_dir}/images, p. ej. {missing[:3]}")
        if with_masks:
            missing = [i for i in self.ids if not (self.data_dir / "masks" / f"{i}.png").exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} máscaras no encontradas, p. ej. {missing[:3]}")

    def __len__(self) -> int:
        return len(self.ids)

    def _read_image(self, sample_id: str) -> torch.Tensor:
        bgr = cv2.imread(str(self.data_dir / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)  # uint8 (3,H,W)

    def _read_mask(self, sample_id: str) -> torch.Tensor:
        m = cv2.imread(str(self.data_dir / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        return torch.from_numpy((m > 127).astype(np.uint8)).unsqueeze(0)  # uint8 (1,H,W) {0,1}

    def __getitem__(self, index: int):
        sample_id = self.ids[index]
        image = tv_tensors.Image(self._read_image(sample_id))
        mask = tv_tensors.Mask(self._read_mask(sample_id)) if self.with_masks else None

        if self.train:
            # Rotaciones de 90 grados (las lesiones no tienen orientación preferente),
            # con el generador de torch, que DataLoader siembra en cada worker.
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                image = tv_tensors.Image(torch.rot90(image, k, dims=(1, 2)))
                mask = tv_tensors.Mask(torch.rot90(mask, k, dims=(1, 2)))
            image, mask = self.transform(image, mask)

        x = image.as_subclass(torch.Tensor).float().div(255.0)
        x = (x - self.mean) / self.std
        if self.with_masks:
            y = mask.as_subclass(torch.Tensor).float()
        else:
            y = torch.empty(0)
        return x, y, sample_id
