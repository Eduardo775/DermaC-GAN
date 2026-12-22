"""
Pérdida de entrenamiento y métricas de evaluación.

Pérdida (plan, corrida A1): BCE + Dice.
  - BCE se calcula sobre logits (binary_cross_entropy_with_logits): estable y
    compatible con autocast bf16.
  - Dice suave por imagen, promediado en el lote.
  - Ambos términos se calculan en float32 aunque el modelo corra en bf16.

Métricas (plan, nivel 2 y validación de S/E):
  - IoU y Dice de la región de lesión, calculados POR IMAGEN tras binarizar la
    probabilidad con umbral 0.5, y promediados sobre las imágenes (mIoU, mDice).
  - El fondo no se promedia.
  - Si la predicción y la referencia están ambas vacías, IoU = Dice = 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        intersection = (probs * target).sum(dims)
        denominator = probs.sum(dims) + target.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce_weight * bce + self.dice_weight * (1.0 - dice).mean()


@torch.no_grad()
def per_image_iou_dice(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    """Devuelve dos tensores (N,) con IoU y Dice de la lesión por imagen."""
    # Se calcula en CPU: MPS (Mac) no admite float64.
    pred = (torch.sigmoid(logits.float()) > threshold).cpu()
    gt = (target > 0.5).cpu()
    dims = tuple(range(1, pred.ndim))
    inter = (pred & gt).sum(dims).double()
    p_sum = pred.sum(dims).double()
    g_sum = gt.sum(dims).double()
    union = p_sum + g_sum - inter
    both_empty = (p_sum + g_sum) == 0
    iou = torch.where(both_empty, torch.ones_like(inter), inter / union.clamp(min=1))
    dice = torch.where(both_empty, torch.ones_like(inter), 2 * inter / (p_sum + g_sum).clamp(min=1))
    return iou, dice
