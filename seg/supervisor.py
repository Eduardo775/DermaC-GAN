"""
Segmentador S congelado como supervisor del generador (pérdida L_seg).

Uso dentro del entrenamiento de DermaSPADE-ADA:

    from seg.supervisor import FrozenSegmenter, mask_consistency_loss

    S = FrozenSegmenter("runs/S_resunetpp/best.pt", device)   # una sola vez
    ...
    x_fake = G(z, m, c)                      # RGB en [-1, 1] (salida tanh)
    loss_seg = mask_consistency_loss(S, x_fake, m)    # m en {0,1}, (N,1,H,W)
    loss_G = loss_adv + lambda_seg * loss_seg

Garantías:
  * Los pesos de S no se actualizan (requires_grad=False) y S permanece SIEMPRE
    en modo evaluación (BatchNorm usa sus estadísticas fijas), aunque se llame
    a .train() sobre un módulo que lo contenga.
  * El gradiente SÍ fluye a través de S hacia x_fake y, por tanto, hacia G.
    No usar torch.no_grad() ni x_fake.detach() al calcular L_seg.
  * La normalización se toma del checkpoint: la entrada esperada es la imagen
    RGB en [-1, 1], tal como la produce el generador. Con la normalización
    "gan" (mean = std = 0.5) la conversión es la identidad.
  * L_seg = BCE(S(x_fake), m) se calcula sobre logits en float32: no se
    binariza ni se postprocesa la salida, porque eso cortaría el gradiente.
"""
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .checkpoint import load_model


class FrozenSegmenter(nn.Module):
    def __init__(self, checkpoint_path: Union[str, Path], device: Optional[torch.device] = None,
                 check_input_range: bool = False):
        super().__init__()
        device = device or torch.device("cpu")
        self.net, self.meta = load_model(Path(checkpoint_path), device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        norm = self.meta["normalization"]
        self.register_buffer("mean", torch.tensor(norm["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(norm["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1))
        self.image_size = int(self.meta["image_size"])
        self.check_input_range = check_input_range
        super().train(False)

    def train(self, mode: bool = True):
        # S nunca entra en modo entrenamiento.
        return super().train(False)

    def forward(self, x_gen: torch.Tensor) -> torch.Tensor:
        """x_gen: imágenes RGB en [-1, 1], forma (N, 3, H, W). Devuelve logits (N, 1, H, W)."""
        if x_gen.shape[1] != 3:
            raise ValueError(f"Se esperaban 3 canales RGB; se recibieron {x_gen.shape[1]}")
        if tuple(x_gen.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f"S se entrenó a {self.image_size}x{self.image_size}; se recibió {tuple(x_gen.shape[-2:])}")
        if self.check_input_range:
            lo, hi = float(x_gen.detach().min()), float(x_gen.detach().max())
            if lo < -1.05 or hi > 1.05:
                raise ValueError(f"Entrada fuera de [-1, 1] (min={lo:.3f}, max={hi:.3f})")
        x01 = (x_gen + 1.0) / 2.0
        x = (x01 - self.mean.to(x_gen.dtype)) / self.std.to(x_gen.dtype)
        return self.net(x)


def mask_consistency_loss(segmenter: FrozenSegmenter, x_fake: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L_seg = BCE(S(x_fake), m), sobre logits y en float32."""
    logits = segmenter(x_fake).float()
    return F.binary_cross_entropy_with_logits(logits, mask.float())
