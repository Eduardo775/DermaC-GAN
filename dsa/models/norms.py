"""
Normalización espacialmente adaptativa (SPADE).

Implementación propia basada en Park et al. (2019) y en la variante usada por
OASIS (Sushko et al., 2022): normalización sin parámetros (BatchNorm sin
afinidad) seguida de una modulación por píxel

    salida = norm(x) * (1 + gamma(seg)) + beta(seg)

donde gamma y beta se obtienen de una pequeña red convolucional aplicada al
mapa de condicionamiento `seg`, reescalado a la resolución de x. En
DermaSPADE-ADA, `seg` concatena el mapa semántico de 8 canales (fondo + lesión
de cada una de las 7 clases) con el ruido z replicado espacialmente.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SPADE(nn.Module):
    def __init__(self, norm_nc: int, label_nc: int, hidden: int = 128, kernel_size: int = 3):
        super().__init__()
        # BatchNorm sin parámetros afines: la afinidad la aporta la modulación.
        self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        pad = kernel_size // 2
        self.mlp_shared = nn.Sequential(nn.Conv2d(label_nc, hidden, kernel_size, padding=pad), nn.ReLU())
        self.mlp_gamma = nn.Conv2d(hidden, norm_nc, kernel_size, padding=pad)
        self.mlp_beta = nn.Conv2d(hidden, norm_nc, kernel_size, padding=pad)

    def forward(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        normalized = self.param_free_norm(x)
        seg = F.interpolate(seg, size=x.shape[2:], mode="nearest")
        actv = self.mlp_shared(seg)
        return normalized * (1 + self.mlp_gamma(actv)) + self.mlp_beta(actv)
