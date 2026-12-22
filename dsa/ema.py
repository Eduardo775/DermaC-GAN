"""
Promedio móvil exponencial (EMA) de los pesos de G y recálculo de las
estadísticas de BatchNorm del modelo EMA (como en OASIS).

Las capas SPADE usan BatchNorm sin parámetros; sus medias y varianzas
acumuladas no se promedian bien con EMA, por lo que antes de generar, evaluar
o guardar se recalculan pasando lotes reales por el modelo EMA en modo
entrenamiento (sin gradientes).
"""
import copy

import torch
import torch.nn as nn


def make_ema(G: nn.Module) -> nn.Module:
    ema = copy.deepcopy(G)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema: nn.Module, G: nn.Module, decay: float) -> None:
    for pe, pg in zip(ema.parameters(), G.parameters()):
        pe.lerp_(pg.detach(), 1.0 - decay)
    # Buffers no BN (p. ej., vectores u/v de la normalización espectral): se copian.
    for (ne, be), (_, bg) in zip(ema.named_buffers(), G.named_buffers()):
        if "running_" not in ne and "num_batches_tracked" not in ne:
            be.copy_(bg)


@torch.no_grad()
def recompute_bn_stats(ema: nn.Module, label_batches, num_batches: int = 50) -> None:
    """Reinicia y recalcula las estadísticas de BatchNorm del modelo EMA con promedio acumulado."""
    bns = [m for m in ema.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # promedio acumulado exacto
    was_training = ema.training
    ema.train()
    for i, label in enumerate(label_batches):
        if i >= num_batches:
            break
        ema(label)
    for m, mom in zip(bns, saved):
        m.momentum = mom
    ema.train(was_training)
