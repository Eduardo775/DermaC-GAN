"""
ADA sincronizado sobre pares (imagen, mapa semántico).

Implementación propia, en PyTorch puro (sin kernels CUDA propios, para que
funcione igual en Windows, Linux y Mac), del pipeline "bgc" de StyleGAN2-ADA
(Karras et al., 2020):

  b (blit):     reflejo horizontal, rotaciones de 90°, traslación entera
  g (geom):     escala isotrópica, rotación arbitraria, escala anisotrópica,
                traslación fraccionaria
  c (color):    brillo, contraste, inversión de luma, rotación de tono, saturación

Diferencias deliberadas respecto al original:
  1. SINCRONÍA: cada transformación geométrica se aplica con los MISMOS
     parámetros a la imagen y a su mapa semántico (y a la máscara de
     LabelMix). El discriminador de OASIS predice una clase por píxel, así que
     la imagen y su mapa deben seguir alineados después del aumento.
     El color se aplica solo a la imagen.
  2. Muestreo: imagen con interpolación bilineal; mapa semántico con vecino
     más cercano (las etiquetas no se interpolan). Relleno por reflexión en
     ambos. El original usa un filtro wavelet antialias (upfirdn2d) que aquí
     se omite por simplicidad y portabilidad.
  3. Los parámetros se muestrean una vez (sample) y se aplican a varios
     tensores (apply_image / apply_label); así, en el paso de D, las imágenes
     reales, las sintéticas y las mezcladas de LabelMix reciben la misma
     transformación y siguen alineadas con su mapa.

La probabilidad global p se ajusta con la heurística de ADA (ver AdaController).
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


# ---- matrices homogéneas 2D (coordenadas en píxeles centradas) ----
def _eye(n, b, device):
    return torch.eye(n, device=device).unsqueeze(0).repeat(b, 1, 1)


def _translate(tx, ty):
    m = _eye(3, tx.shape[0], tx.device)
    m[:, 0, 2], m[:, 1, 2] = tx, ty
    return m


def _scale(sx, sy):
    m = _eye(3, sx.shape[0], sx.device)
    m[:, 0, 0], m[:, 1, 1] = sx, sy
    return m


def _rotate(theta):
    m = _eye(3, theta.shape[0], theta.device)
    c, s = torch.cos(theta), torch.sin(theta)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c, -s, s, c
    return m


@dataclass
class AugParams:
    G_inv: Optional[torch.Tensor]  # (N, 3, 3) píxel de salida -> píxel de entrada; None = identidad
    C: Optional[torch.Tensor]      # (N, 4, 4) transformación de color homogénea; None = identidad


class SyncAugmentPipe:
    def __init__(self, xflip=1, rotate90=1, xint=1, xint_max=0.125,
                 scale=1, rotate=1, aniso=1, xfrac=1, scale_std=0.2, rotate_max=1.0, aniso_std=0.2, xfrac_std=0.125,
                 brightness=1, contrast=1, lumaflip=1, hue=1, saturation=1,
                 brightness_std=0.2, contrast_std=0.5, hue_max=1.0, saturation_std=1.0):
        self.__dict__.update({k: float(v) for k, v in locals().items() if k != "self"})
        self.p = 0.0

    # --------------------------- muestreo ---------------------------
    @torch.no_grad()
    def sample(self, n: int, h: int, w: int, device) -> AugParams:
        p = float(self.p)
        if p <= 0:
            return AugParams(None, None)

        def gate(mult, shape=(n,)):
            return torch.rand(shape, device=device) < mult * p

        G = _eye(3, n, device)
        if self.xflip > 0:
            i = torch.floor(torch.rand(n, device=device) * 2)
            i = torch.where(gate(self.xflip), i, torch.zeros_like(i))
            G = G @ _scale(1 - 2 * i, torch.ones_like(i))
        if self.rotate90 > 0:
            i = torch.floor(torch.rand(n, device=device) * 4)
            i = torch.where(gate(self.rotate90), i, torch.zeros_like(i))
            G = G @ _rotate(math.pi / 2 * i)  # inversa de rotar -pi/2*i
        if self.xint > 0:
            t = (torch.rand(n, 2, device=device) * 2 - 1) * self.xint_max
            t = torch.where(gate(self.xint, (n, 1)), t, torch.zeros_like(t))
            G = G @ _translate(-torch.round(t[:, 0] * w), -torch.round(t[:, 1] * h))
        if self.scale > 0:
            s = torch.exp2(torch.randn(n, device=device) * self.scale_std)
            s = torch.where(gate(self.scale), s, torch.ones_like(s))
            G = G @ _scale(1 / s, 1 / s)
        p_rot = 1 - math.sqrt(max(0.0, 1 - self.rotate * p))
        if self.rotate > 0:
            th = (torch.rand(n, device=device) * 2 - 1) * math.pi * self.rotate_max
            th = torch.where(torch.rand(n, device=device) < p_rot, th, torch.zeros_like(th))
            G = G @ _rotate(th)
        if self.aniso > 0:
            s = torch.exp2(torch.randn(n, device=device) * self.aniso_std)
            s = torch.where(gate(self.aniso), s, torch.ones_like(s))
            G = G @ _scale(1 / s, s)
        if self.rotate > 0:
            th = (torch.rand(n, device=device) * 2 - 1) * math.pi * self.rotate_max
            th = torch.where(torch.rand(n, device=device) < p_rot, th, torch.zeros_like(th))
            G = G @ _rotate(th)
        if self.xfrac > 0:
            t = torch.randn(n, 2, device=device) * self.xfrac_std
            t = torch.where(gate(self.xfrac, (n, 1)), t, torch.zeros_like(t))
            G = G @ _translate(-t[:, 0] * w, -t[:, 1] * h)

        C = _eye(4, n, device)
        v = torch.tensor([1.0, 1.0, 1.0, 0.0], device=device) / math.sqrt(3)  # eje de luma
        vv = torch.outer(v, v)
        I4 = torch.eye(4, device=device)
        if self.brightness > 0:
            b = torch.randn(n, device=device) * self.brightness_std
            b = torch.where(gate(self.brightness), b, torch.zeros_like(b))
            T = _eye(4, n, device)
            T[:, 0, 3] = T[:, 1, 3] = T[:, 2, 3] = b
            C = T @ C
        if self.contrast > 0:
            c = torch.exp2(torch.randn(n, device=device) * self.contrast_std)
            c = torch.where(gate(self.contrast), c, torch.ones_like(c))
            S = _eye(4, n, device)
            S[:, 0, 0] = S[:, 1, 1] = S[:, 2, 2] = c
            C = S @ C
        if self.lumaflip > 0:
            i = torch.floor(torch.rand(n, 1, 1, device=device) * 2)
            i = torch.where(gate(self.lumaflip, (n, 1, 1)), i, torch.zeros_like(i))
            C = (I4 - 2 * vv * i) @ C
        if self.hue > 0:
            th = (torch.rand(n, device=device) * 2 - 1) * math.pi * self.hue_max
            th = torch.where(gate(self.hue), th, torch.zeros_like(th))
            C = _rotate3d(v[:3], th) @ C
        if self.saturation > 0:
            s = torch.exp2(torch.randn(n, 1, 1, device=device) * self.saturation_std)
            s = torch.where(gate(self.saturation, (n, 1, 1)), s, torch.ones_like(s))
            C = (vv + (I4 - vv) * s) @ C
        return AugParams(G, C)

    # --------------------------- aplicación ---------------------------
    @staticmethod
    def _grid(G_inv: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Convierte G_inv (píxeles centrados) a la rejilla normalizada de grid_sample (align_corners=False)."""
        n = G_inv.shape[0]
        to_px = _scale(torch.full((n,), w / 2.0, device=G_inv.device), torch.full((n,), h / 2.0, device=G_inv.device))
        to_norm = _scale(torch.full((n,), 2.0 / w, device=G_inv.device), torch.full((n,), 2.0 / h, device=G_inv.device))
        theta = (to_norm @ G_inv @ to_px)[:, :2, :]
        return F.affine_grid(theta, (n, 1, h, w), align_corners=False)

    def apply_image(self, x: torch.Tensor, params: AugParams) -> torch.Tensor:
        """Imagen en [-1, 1]: transformación geométrica (bilineal) y de color."""
        n, _, h, w = x.shape
        dtype = x.dtype
        x = x.float()  # el aumento se calcula en float32 (también bajo bf16)
        if params.G_inv is not None:
            grid = self._grid(params.G_inv.float(), h, w)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        if params.C is not None:
            C = params.C.float()
            x = (x.reshape(n, 3, h * w).transpose(1, 2) @ C[:, :3, :3].transpose(1, 2)
                 + C[:, :3, 3].unsqueeze(1)).transpose(1, 2).reshape(n, 3, h, w)
        return x.to(dtype)

    def apply_label(self, y: torch.Tensor, params: AugParams) -> torch.Tensor:
        """Mapa semántico one-hot o máscara: solo geometría, vecino más cercano."""
        if params.G_inv is None:
            return y
        n, _, h, w = y.shape
        grid = self._grid(params.G_inv.float(), h, w)
        return F.grid_sample(y.float(), grid, mode="nearest", padding_mode="reflection",
                             align_corners=False).to(y.dtype)


def _rotate3d(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotación 4x4 (homogénea) de ángulo theta alrededor de un eje unitario 3D."""
    n = theta.shape[0]
    ax, ay, az = axis
    s, c = torch.sin(theta), torch.cos(theta)
    cc = 1 - c
    R = _eye(4, n, theta.device)
    R[:, 0, 0] = ax * ax * cc + c
    R[:, 0, 1] = ax * ay * cc - az * s
    R[:, 0, 2] = ax * az * cc + ay * s
    R[:, 1, 0] = ay * ax * cc + az * s
    R[:, 1, 1] = ay * ay * cc + c
    R[:, 1, 2] = ay * az * cc - ax * s
    R[:, 2, 0] = az * ax * cc - ay * s
    R[:, 2, 1] = az * ay * cc + ax * s
    R[:, 2, 2] = az * az * cc + c
    return R


class AdaController:
    """
    Heurística de ADA: r_t = E[signo(D sobre reales aumentadas)]. Si r_t supera
    el objetivo (0.6), D se está sobreajustando y p aumenta; si no, disminuye.
    El ajuste es tal que p puede pasar de 0 a 1 en `ada_kimg` miles de imágenes.
    """

    def __init__(self, pipe: SyncAugmentPipe, target: float = 0.6, interval: int = 4, ada_kimg: float = 500.0,
                 batch_size: int = 8, enabled: bool = True):
        self.pipe, self.target, self.interval = pipe, target, interval
        self.step_size = batch_size * interval / (ada_kimg * 1000)
        self.enabled = enabled
        self._acc, self._cnt, self._it = 0.0, 0, 0
        self.last_rt = float("nan")

    def accumulate(self, signs: torch.Tensor) -> None:
        self._acc += float(signs.sum())
        self._cnt += signs.numel()

    def step(self) -> None:
        self._it += 1
        if not self.enabled or self._it % self.interval or self._cnt == 0:
            return
        self.last_rt = self._acc / self._cnt
        adjust = math.copysign(self.step_size, self.last_rt - self.target)
        self.pipe.p = min(1.0, max(0.0, self.pipe.p + adjust))
        self._acc, self._cnt = 0.0, 0
