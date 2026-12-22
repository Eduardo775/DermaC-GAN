"""
Pérdidas de DermaSPADE-ADA.

  L_D = L_adv(D) + R1 (diferido) + LabelMix
  L_G = L_adv(G) + lambda_seg * L_seg

Pérdida adversarial N+1 (OASIS, Sushko et al., 2022):
  D predice por píxel N + 1 = 9 clases: 0 = falso, 1..8 = clases semánticas.
  * Real:  cada píxel debe clasificarse en su clase semántica (1 + etiqueta).
  * Falso: cada píxel debe clasificarse como "falso" (0).
  * G: quiere que sus píxeles se clasifiquen en su clase semántica.
  Las pérdidas de "real" (en D y en G) se ponderan por clase con el inverso de
  la frecuencia de píxeles en el lote, para que la lesión (pocos píxeles) pese
  tanto como el fondo.

LabelMix (OASIS): se mezclan imagen real y sintética por regiones semánticas; D
debe producir, en cada región, la salida que dio a la imagen de la que proviene.

R1 (Mescheder et al., 2018), en forma diferida: cada `r1_interval` iteraciones
se penaliza ||grad_x r(x)||^2 sobre reales, multiplicado por el intervalo. Como
D da un mapa N+1, se usa como puntuación de realismo
    r(x) = media sobre píxeles de [ logsumexp(logits reales) - logit falso ],
es decir, el log-cociente de probabilidad "real vs. falso" de cada píxel.

L_seg (contribución de la tesis): BCE(S(x_sint), m) con S congelado. Se calcula
sobre la imagen sintética SIN aumentar; el gradiente atraviesa S hasta G.
"""
import torch
import torch.nn.functional as F


def class_balance_weights(label: torch.Tensor) -> torch.Tensor:
    """Mapa de pesos (N, H, W) por clase semántica, inverso de su frecuencia en el lote (OASIS)."""
    occ = label.sum(dim=(0, 2, 3))
    num_present = (occ > 0).sum()
    coef = torch.where(occ > 0, label.numel() / (num_present * label.shape[1] * occ.clamp(min=1)), torch.zeros_like(occ))
    return coef[label.argmax(dim=1)]


def n1_loss(logits: torch.Tensor, label: torch.Tensor, target_real: bool) -> torch.Tensor:
    logits = logits.float()
    if target_real:
        target = label.argmax(dim=1) + 1
        loss = F.cross_entropy(logits, target, reduction="none")
        return (loss * class_balance_weights(label.float())).mean()
    target = torch.zeros(logits.shape[0], logits.shape[2], logits.shape[3], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target)


def realness(logits: torch.Tensor) -> torch.Tensor:
    """Puntuación de realismo por imagen (N,): media de log p(real) - log p(falso)."""
    logits = logits.float()
    return (torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]).mean(dim=(1, 2))


def labelmix_masks(label: torch.Tensor) -> torch.Tensor:
    """Asigna al azar cada clase semántica presente a 'real' (1) o 'sintética' (0). (N, 1, H, W)."""
    target = label.argmax(dim=1, keepdim=True)
    out = torch.zeros_like(target, dtype=label.dtype)
    for c in torch.unique(target):
        out[target == c] = float(torch.randint(0, 2, (1,)))
    return out


def labelmix_loss(d_mixed: torch.Tensor, d_real: torch.Tensor, d_fake: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mixed_target = mask * d_real.float() + (1 - mask) * d_fake.float()
    return F.mse_loss(d_mixed.float(), mixed_target)


def r1_penalty(D, real_aug: torch.Tensor) -> torch.Tensor:
    """||grad_x r(x)||^2 promedio por imagen. Se calcula en float32."""
    x = real_aug.detach().float().requires_grad_(True)
    score = realness(D(x)).sum()
    (grad,) = torch.autograd.grad(score, x, create_graph=True)
    return grad.pow(2).sum(dim=(1, 2, 3)).mean()
