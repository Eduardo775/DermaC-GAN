"""Modelos de DermaSPADE-ADA."""
import torch.nn as nn
from torch.nn import init

from .discriminator import Discriminator
from .generator import Generator


def init_weights(net: nn.Module, gain: float = 0.02) -> None:
    """
    Inicialización con el mismo efecto que la de OASIS.

    * Capas SIN normalización espectral (MLP de SPADE, fc, conv_img, salida de D):
      Xavier normal con gain 0.02 y sesgos a cero.
    * Capas CON normalización espectral: se conserva la inicialización por defecto
      de PyTorch del peso original (weight_orig); solo el sesgo va a cero. En OASIS
      la llamada a xavier_normal_ sobre estas capas actúa sobre el peso ya
      normalizado, que se recalcula en cada forward, así que no tiene efecto.
      Inicializar weight_orig con gain 0.02 (pesos diminutos) hace que unos pocos
      pasos de Adam cambien por completo su dirección dominante; la iteración de
      potencia de la normalización espectral no alcanza a seguirla, subestima la
      norma y D diverge en las primeras iteraciones.
    """
    for m in net.modules():
        name = m.__class__.__name__
        if "Conv" in name or "Linear" in name:
            if not hasattr(m, "weight_orig") and getattr(m, "weight", None) is not None:
                init.xavier_normal_(m.weight.data, gain=gain)
            if getattr(m, "bias", None) is not None:
                init.constant_(m.bias.data, 0.0)


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


__all__ = ["Generator", "Discriminator", "init_weights", "count_params"]
