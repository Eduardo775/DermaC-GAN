"""
Control de calidad de las máscaras generadas (corrida A3).

El plan indica revisar una muestra y descartar máscaras vacías, que cubren
toda la imagen o que siguen vello o viñeteado. Estas métricas marcan los
casos sospechosos para revisión; la decisión final de descartar es manual.
"""
from typing import Dict

import cv2
import numpy as np

QC_FIELDS = ["area_fraction", "n_components", "largest_component_share", "border_fraction",
             "uncertain_ratio", "flag_empty", "flag_full", "flag_fragmented", "flag_border",
             "flag_uncertain", "needs_review"]


def qc_metrics(prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Métricas de una máscara a partir de su mapa de probabilidad (H, W) en [0, 1]."""
    mask = (prob > threshold).astype(np.uint8)
    lesion_px = int(mask.sum())
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_labels > 1 else np.array([], dtype=np.int64)
    border = np.concatenate([mask[0, :], mask[-1, :], mask[1:-1, 0], mask[1:-1, -1]])
    uncertain_px = int(((prob > 0.3) & (prob < 0.7)).sum())
    return {
        "area_fraction": float(mask.mean()),
        "n_components": int(areas.size),
        "largest_component_share": float(areas.max() / areas.sum()) if areas.size else 0.0,
        "border_fraction": float(border.mean()),
        "uncertain_ratio": float(uncertain_px / max(lesion_px, 1)),
    }


def qc_flags(m: Dict[str, float], min_area: float, max_area: float, max_components: int,
             min_largest_share: float, max_border: float, max_uncertain: float) -> Dict[str, int]:
    flags = {
        "flag_empty": int(m["area_fraction"] < min_area),
        "flag_full": int(m["area_fraction"] > max_area),
        # Muchos fragmentos pequeños suelen indicar que la máscara sigue vello o ruido.
        "flag_fragmented": int(m["n_components"] > max_components and m["largest_component_share"] < min_largest_share),
        # Gran parte del borde marcado como lesión suele indicar viñeteado o esquinas oscuras.
        "flag_border": int(m["border_fraction"] > max_border),
        "flag_uncertain": int(m["uncertain_ratio"] > max_uncertain),
    }
    flags["needs_review"] = int(any(flags.values()))
    return flags


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Conserva solo la componente conexa más grande (opcional; no se usa por defecto)."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return mask.astype(np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)
