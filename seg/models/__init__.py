"""Construcción de modelos de segmentación.

- "resunetpp"     : segmentador S (corrida A1). Se entrena desde cero.
- "deeplabv3plus" : evaluador independiente E (corrida A2), encoder ResNet-50
                    preentrenado en ImageNet. Requiere segmentation-models-pytorch.
"""
import torch.nn as nn

from .resunetpp import ResUNetPlusPlus

ARCHITECTURES = ("resunetpp", "deeplabv3plus")


def build_model(arch: str, pretrained_encoder: bool = True) -> nn.Module:
    """Devuelve un modelo con salida de 1 canal (logits)."""
    if arch == "resunetpp":
        return ResUNetPlusPlus(in_channels=3)
    if arch == "deeplabv3plus":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "La arquitectura 'deeplabv3plus' requiere segmentation-models-pytorch "
                "(pip install segmentation-models-pytorch)."
            ) from exc
        return smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet" if pretrained_encoder else None,
            in_channels=3,
            classes=1,
            activation=None,  # logits
        )
    raise ValueError(f"Arquitectura desconocida: {arch}. Opciones: {ARCHITECTURES}")
