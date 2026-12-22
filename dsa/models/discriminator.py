"""
Discriminador D de DermaSPADE-ADA: U-Net con salida N+1 por píxel.

Implementación propia basada en el discriminador de OASIS (Sushko et al., 2022):

  * Recibe SOLO la imagen (real o sintética), no la máscara.
  * Codificador de 6 bloques residuales con reducción x2 y decodificador de 6
    bloques con aumento x2 y conexiones de salto (U-Net).
  * Salida: N + 1 = 9 logits por píxel. El canal 0 es "falso"; los canales
    1..8 son las clases semánticas reales (fondo y lesión de cada una de las
    7 clases diagnósticas). Así D juzga, en cada píxel, si la imagen es real y
    a qué clase semántica pertenece, lo que da una retroalimentación densa.
  * Normalización espectral en todas las convoluciones.

Canales (cd = 64 en OASIS): [3, 2, 2, 4, 4, 8, 8] x cd  ->  [3, 128, 128, 256, 256, 512, 512].
"""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class ResBlockD(nn.Module):
    """Bloque residual de D. direction: -1 reduce x2, +1 aumenta x2."""

    def __init__(self, fin: int, fout: int, direction: int, first: bool = False, use_sn: bool = True):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)
        self.direction, self.first = direction, first
        self.learned_shortcut = fin != fout
        if first:
            self.conv1 = sn(nn.Conv2d(fin, fout, 3, 1, 1))
        elif direction > 0:
            self.conv1 = nn.Sequential(nn.LeakyReLU(0.2), nn.Upsample(scale_factor=2), sn(nn.Conv2d(fin, fout, 3, 1, 1)))
        else:
            self.conv1 = nn.Sequential(nn.LeakyReLU(0.2), sn(nn.Conv2d(fin, fout, 3, 1, 1)))
        self.conv2 = nn.Sequential(nn.LeakyReLU(0.2), sn(nn.Conv2d(fout, fout, 3, 1, 1)))
        if self.learned_shortcut:
            self.conv_s = sn(nn.Conv2d(fin, fout, 1, 1, 0))
        self.up = nn.Upsample(scale_factor=2)
        self.down = nn.AvgPool2d(2)

    def shortcut(self, x: torch.Tensor) -> torch.Tensor:
        if self.first:
            if self.direction < 0:
                x = self.down(x)
            return self.conv_s(x) if self.learned_shortcut else x
        if self.direction > 0:
            x = self.up(x)
        if self.learned_shortcut:
            x = self.conv_s(x)
        if self.direction < 0:
            x = self.down(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = self.conv2(self.conv1(x))
        if self.direction < 0:
            dx = self.down(dx)
        return self.shortcut(x) + dx


class Discriminator(nn.Module):
    def __init__(self, semantic_nc: int = 8, cd: int = 64, use_sn: bool = True):
        super().__init__()
        c = [3, 2 * cd, 2 * cd, 4 * cd, 4 * cd, 8 * cd, 8 * cd]
        self.channels = c
        n = len(c) - 1  # 6 bloques
        self.down = nn.ModuleList([ResBlockD(c[i], c[i + 1], -1, first=(i == 0), use_sn=use_sn) for i in range(n)])
        up = [ResBlockD(c[-1], c[-2], +1, use_sn=use_sn)]
        for i in range(1, n - 1):
            up.append(ResBlockD(2 * c[-1 - i], c[-2 - i], +1, use_sn=use_sn))
        up.append(ResBlockD(2 * c[1], cd, +1, use_sn=use_sn))
        self.up = nn.ModuleList(up)
        self.out = nn.Conv2d(cd, semantic_nc + 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
        x = self.up[0](x)
        for i in range(1, len(self.down)):
            x = self.up[i](torch.cat([skips[-i - 1], x], dim=1))
        return self.out(x)  # logits (N, 9, H, W)
