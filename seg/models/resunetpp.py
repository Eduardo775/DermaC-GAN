"""
ResUNet++ reimplementado para el segmentador S de DermaSPADE-ADA.

Arquitectura según:
    Jha, D., Smedsrud, P. H., Riegler, M. A., Johansen, D., de Lange, T.,
    Halvorsen, P., & Johansen, H. D. (2019). ResUNet++: An advanced
    architecture for medical image segmentation. IEEE International
    Symposium on Multimedia (ISM), 225-230.

Esta es una reimplementación propia (el repositorio de referencia de los
autores no incluye licencia). Conserva la misma configuración de canales
que la implementación de referencia en PyTorch (16-32-64-128, puente ASPP
de 256 canales), de modo que el número de parámetros es idéntico
(~4.06 M) y el comportamiento es equivalente.

Contrato de entrada/salida:
    entrada : tensor (N, 3, H, W) normalizado según el checkpoint
              (H y W múltiplos de 8; en el plan, 256 x 256)
    salida  : logits (N, 1, H, W). La probabilidad de lesión es sigmoid(logits).
              No se aplica sigmoide dentro del modelo: la pérdida usa
              BCEWithLogits, que es numéricamente estable y compatible con bf16.
"""
import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    """Recalibración por canal (squeeze-and-excitation)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, _, _ = x.shape
        w = self.fc(self.pool(x).view(n, c)).view(n, c, 1, 1)
        return x * w


class StemBlock(nn.Module):
    """Bloque inicial: conv-BN-ReLU-conv con atajo 1x1 y SE."""

    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, padding=0),
            nn.BatchNorm2d(out_c),
        )
        self.se = SqueezeExcitation(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.main(x) + self.shortcut(x))


class ResidualBlock(nn.Module):
    """Bloque residual con pre-activación (BN-ReLU-conv) x2, atajo 1x1 y SE."""

    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.BatchNorm2d(in_c),
            nn.ReLU(),
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, padding=0),
            nn.BatchNorm2d(out_c),
        )
        self.se = SqueezeExcitation(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.main(x) + self.shortcut(x))


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling: cuatro ramas dilatadas sumadas y conv 1x1."""

    def __init__(self, in_c: int, out_c: int, rates=(1, 6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_c, out_c, kernel_size=3, dilation=r, padding=r),
                    nn.BatchNorm2d(out_c),
                )
                for r in rates
            ]
        )
        self.project = nn.Conv2d(out_c, out_c, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.branches[0](x)
        for branch in self.branches[1:]:
            y = y + branch(x)
        return self.project(y)


class AttentionGate(nn.Module):
    """
    Compuerta de atención de ResUNet++.
    g: mapa del encoder (resolución doble que x); x: mapa profundo del decoder.
    """

    def __init__(self, g_c: int, x_c: int):
        super().__init__()
        self.g_path = nn.Sequential(
            nn.BatchNorm2d(g_c),
            nn.ReLU(),
            nn.Conv2d(g_c, x_c, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.x_path = nn.Sequential(
            nn.BatchNorm2d(x_c),
            nn.ReLU(),
            nn.Conv2d(x_c, x_c, kernel_size=3, padding=1),
        )
        self.gate = nn.Sequential(
            nn.BatchNorm2d(x_c),
            nn.ReLU(),
            nn.Conv2d(x_c, x_c, kernel_size=3, padding=1),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.gate(self.g_path(g) + self.x_path(x)) * x


class DecoderBlock(nn.Module):
    """Atención -> sobremuestreo x2 (vecino más cercano) -> concatenación -> bloque residual."""

    def __init__(self, skip_c: int, deep_c: int, out_c: int):
        super().__init__()
        self.attention = AttentionGate(skip_c, deep_c)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.residual = ResidualBlock(skip_c + deep_c, out_c, stride=1)

    def forward(self, skip: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        d = self.up(self.attention(skip, deep))
        d = torch.cat([d, skip], dim=1)
        return self.residual(d)


class ResUNetPlusPlus(nn.Module):
    """ResUNet++ con salida binaria (1 canal, logits)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        # Encoder
        self.enc1 = StemBlock(in_channels, 16, stride=1)
        self.enc2 = ResidualBlock(16, 32, stride=2)
        self.enc3 = ResidualBlock(32, 64, stride=2)
        self.enc4 = ResidualBlock(64, 128, stride=2)
        # Puente
        self.bridge = ASPP(128, 256)
        # Decoder
        self.dec1 = DecoderBlock(skip_c=64, deep_c=256, out_c=128)
        self.dec2 = DecoderBlock(skip_c=32, deep_c=128, out_c=64)
        self.dec3 = DecoderBlock(skip_c=16, deep_c=64, out_c=32)
        # Salida
        self.head_aspp = ASPP(32, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 8 or x.shape[-2] % 8:
            raise ValueError(f"H y W deben ser múltiplos de 8; se recibió {tuple(x.shape[-2:])}")
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bridge(e4)
        d1 = self.dec1(e3, b)
        d2 = self.dec2(e2, d1)
        d3 = self.dec3(e1, d2)
        return self.head(self.head_aspp(d3))
