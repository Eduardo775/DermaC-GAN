"""
Generador G de DermaSPADE-ADA: SPADE solo decoder con ruido 3D.

Implementación propia basada en el generador de OASIS (Sushko et al., 2022),
que a su vez deriva de SPADE (Park et al., 2019):

  * No hay codificador: la entrada es el mapa semántico (8 canales) concatenado
    con el vector de ruido z (64 dimensiones) replicado en cada píxel ("ruido 3D").
  * Ese tensor se reduce a 8 x 8 y pasa por una convolución inicial; después,
    6 bloques residuales con SPADE y un sobremuestreo x2 entre bloques llevan la
    resolución de 8 x 8 a 256 x 256.
  * Cada bloque recibe el mapa semántico + z a resolución completa en todas sus
    normalizaciones SPADE, por lo que la geometría de la máscara se preserva en
    cada escala.
  * Convoluciones con normalización espectral; salida tanh en [-1, 1], el mismo
    rango que espera el segmentador S (contrato de normalización "gan").

Canales por bloque (ch = 64 en OASIS): [16, 16, 16, 8, 4, 2, 1] x ch.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from .norms import SPADE


class SPADEResBlock(nn.Module):
    def __init__(self, fin: int, fout: int, cond_nc: int, use_sn: bool = True):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)
        fmid = min(fin, fout)
        self.learned_shortcut = fin != fout
        self.conv_0 = sn(nn.Conv2d(fin, fmid, 3, padding=1))
        self.conv_1 = sn(nn.Conv2d(fmid, fout, 3, padding=1))
        self.norm_0 = SPADE(fin, cond_nc)
        self.norm_1 = SPADE(fmid, cond_nc)
        if self.learned_shortcut:
            self.conv_s = sn(nn.Conv2d(fin, fout, 1, bias=False))
            self.norm_s = SPADE(fin, cond_nc)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_s = self.conv_s(self.norm_s(x, cond)) if self.learned_shortcut else x
        dx = self.conv_0(self.act(self.norm_0(x, cond)))
        dx = self.conv_1(self.act(self.norm_1(dx, cond)))
        return x_s + dx


class Generator(nn.Module):
    def __init__(self, semantic_nc: int = 8, z_dim: int = 64, ch: int = 64, image_size: int = 256,
                 num_blocks: int = 6, use_sn: bool = True):
        super().__init__()
        self.semantic_nc, self.z_dim, self.num_blocks = semantic_nc, z_dim, num_blocks
        mult = [16, 16, 16, 8, 4, 2, 1]
        if num_blocks != len(mult) - 1:
            raise ValueError("Esta implementación usa 6 bloques (256 x 256), como OASIS.")
        self.channels = [m * ch for m in mult]
        self.init_size = image_size // (2 ** (num_blocks - 1))  # 256 -> 8
        cond_nc = semantic_nc + z_dim
        self.fc = nn.Conv2d(cond_nc, self.channels[0], 3, padding=1)
        self.body = nn.ModuleList(
            [SPADEResBlock(self.channels[i], self.channels[i + 1], cond_nc, use_sn) for i in range(num_blocks)]
        )
        self.conv_img = nn.Conv2d(self.channels[-1], 3, 3, padding=1)

    def forward(self, label: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """label: mapa semántico one-hot (N, 8, H, W). z: (N, z_dim) o None (se muestrea)."""
        n, _, h, w = label.shape
        if z is None:
            z = torch.randn(n, self.z_dim, device=label.device, dtype=label.dtype)
        z = z.to(label.dtype).view(n, self.z_dim, 1, 1).expand(n, self.z_dim, h, w)
        cond = torch.cat([z, label], dim=1)
        x = self.fc(F.interpolate(cond, size=(self.init_size, self.init_size), mode="nearest"))
        for i, block in enumerate(self.body):
            x = block(x, cond)
            if i < self.num_blocks - 1:
                x = F.interpolate(x, scale_factor=2, mode="nearest")
        return torch.tanh(self.conv_img(F.leaky_relu(x, 0.2)))
