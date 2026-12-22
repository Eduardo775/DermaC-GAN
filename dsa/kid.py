"""
KID (Kernel Inception Distance; Bińkowski et al., 2018) para monitorear el
entrenamiento y elegir el checkpoint (plan, C1: menor KID en validación).

Rasgos: capa de pooling (2048-D) de Inception v3 de torchvision (pesos
IMAGENET1K_V1). Núcleo polinomial k(x, y) = (x·y / d + 1)^3 y estimador
insesgado de MMD^2 promediado sobre subconjuntos.

Nota: los valores absolutos difieren de los de implementaciones basadas en la
Inception de TensorFlow (p. ej., torch-fidelity). Para monitorear y comparar
checkpoints y variantes dentro de esta tesis basta con usar siempre la misma
implementación; las cifras finales de la fase C deben calcularse con una sola
implementación para todas las variantes.
"""
import numpy as np
import torch
import torch.nn.functional as F


class InceptionFeatures(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: RGB en [-1, 1]. Devuelve (N, 2048)."""
        x = (x.float() + 1) / 2
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


def kid(feat_real: np.ndarray, feat_fake: np.ndarray, num_subsets: int = 100, subset_size: int = 1000,
        seed: int = 0) -> tuple:
    """Devuelve (media, desviación estándar) de KID sobre subconjuntos."""
    rng = np.random.default_rng(seed)
    # float64: evita desbordes y los avisos espurios de matmul en float32 (Accelerate en macOS).
    feat_real, feat_fake = np.asarray(feat_real, np.float64), np.asarray(feat_fake, np.float64)
    n = min(len(feat_real), len(feat_fake), subset_size)
    if n < 2:
        raise ValueError(f"KID necesita al menos 2 imágenes por lado (hay {len(feat_real)} y {len(feat_fake)})")
    d = feat_real.shape[1]
    vals = []
    # En macOS (Accelerate) matmul puede emitir avisos espurios de división por cero/desbordamiento
    # aun en float64; se silencian y, en su lugar, se verifica explícitamente que todo sea finito.
    with np.errstate(all="ignore"):
        for _ in range(num_subsets):
            x = feat_real[rng.choice(len(feat_real), n, replace=False)]
            y = feat_fake[rng.choice(len(feat_fake), n, replace=False)]
            kxx = (x @ x.T / d + 1) ** 3
            kyy = (y @ y.T / d + 1) ** 3
            kxy = (x @ y.T / d + 1) ** 3
            m = n
            mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                   - 2 * kxy.mean())
            vals.append(mmd)
    if not np.all(np.isfinite(vals)):
        raise FloatingPointError("KID no finito: revise los rasgos de Inception")
    return float(np.mean(vals)), float(np.std(vals))
