"""
Métricas y pruebas para el clasificador binario de la fase D (melanoma = 1).

Implementación propia, solo con NumPy:
  * AUC por rangos medios (equivale a la estadística de Mann-Whitney, con empates).
  * Umbral de Youden (máximo de sensibilidad + especificidad - 1).
  * Prueba de DeLong para dos AUC pareadas (DeLong, DeLong y Clarke-Pearson, 1988),
    con el cálculo rápido por rangos de Sun y Xu (2014).
  * McNemar exacta (binomial bilateral) para dos clasificadores sobre las mismas imágenes.
  * Corrección de Holm (1979) para comparaciones múltiples.
"""
import math
from typing import Dict, Sequence

import numpy as np


def midrank(x: np.ndarray) -> np.ndarray:
    """Rangos 1..n con el promedio de los rangos en los empates."""
    _, inv, counts = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    end = np.cumsum(counts).astype(np.float64)          # rango del último elemento de cada grupo
    return (end - (counts - 1) / 2.0)[inv.ravel()]


def _check(y: np.ndarray):
    y = np.asarray(y).astype(int)
    m, n = int((y == 1).sum()), int((y == 0).sum())
    if m == 0 or n == 0:
        raise ValueError("La AUC requiere al menos un positivo y un negativo")
    return y, m, n


def auc(y: Sequence[int], p: Sequence[float]) -> float:
    y, m, n = _check(np.asarray(y))
    r = midrank(np.asarray(p, dtype=np.float64))
    return float((r[y == 1].sum() - m * (m + 1) / 2.0) / (m * n))


def _delong_components(y: np.ndarray, preds: np.ndarray):
    """
    preds: (k, N). Devuelve las AUC (k,) y la matriz de covarianza (k, k) de DeLong.
    Sun y Xu (2014): V10 y V01 se obtienen con rangos dentro de cada clase y en el conjunto.
    """
    y, m, n = _check(y)
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    k = preds.shape[0]
    tx = np.stack([midrank(pos[i]) for i in range(k)])
    ty = np.stack([midrank(neg[i]) for i in range(k)])
    tz = np.stack([midrank(np.concatenate([pos[i], neg[i]])) for i in range(k)])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n          # componente estructural de cada positivo
    v10 = 1.0 - (tz[:, m:] - ty) / m    # componente estructural de cada negativo
    s01 = np.atleast_2d(np.cov(v01))
    s10 = np.atleast_2d(np.cov(v10))
    return aucs, s01 / m + s10 / n


def normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def delong_ci(y, p, alpha: float = 0.05) -> Dict[str, float]:
    """AUC con intervalo de confianza de DeLong (aproximación normal)."""
    aucs, cov = _delong_components(np.asarray(y), np.asarray(p, dtype=np.float64)[None])
    se = math.sqrt(max(float(cov[0, 0]), 0.0))
    z = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else _norm_ppf(1 - alpha / 2)
    a = float(aucs[0])
    return {"auc": a, "se": se, "lo": max(0.0, a - z * se), "hi": min(1.0, a + z * se)}


def delong_paired(y, p_a, p_b) -> Dict[str, float]:
    """Prueba de DeLong bilateral para AUC(a) - AUC(b) sobre las mismas imágenes."""
    preds = np.stack([np.asarray(p_a, dtype=np.float64), np.asarray(p_b, dtype=np.float64)])
    aucs, cov = _delong_components(np.asarray(y), preds)
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        z, p = (0.0, 1.0) if diff == 0 else (math.copysign(math.inf, diff), 0.0)
    else:
        z = diff / math.sqrt(var)
        p = normal_two_sided_p(z)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff,
            "se": math.sqrt(max(var, 0.0)), "z": z, "p": p}


def _norm_ppf(q: float) -> float:
    """Cuantil de la normal estándar por bisección sobre erfc (suficiente para IC)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(-mid / math.sqrt(2.0)) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def youden_threshold(y, p) -> float:
    """
    Umbral t que maximiza sensibilidad + especificidad - 1 con la regla «positivo si p >= t».
    En empates de J se elige el umbral más alto (más conservador en falsos positivos).
    """
    y, m, n = _check(np.asarray(y))
    p = np.asarray(p, dtype=np.float64)
    cand = np.unique(p)[::-1]                       # de mayor a menor
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    # último índice de cada valor distinto (todas las muestras con p >= t)
    last = np.searchsorted(-ps, -cand, side="right") - 1
    j = tp[last] / m - fp[last] / n
    return float(cand[int(np.argmax(j))])


def binary_metrics(y, p, thr: float) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    out = {"auc": auc(y, p), "sens": sens, "spec": spec, "bal_acc": 0.5 * (sens + spec),
           "prec": prec, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "thr": float(thr)}
    return out


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """
    McNemar exacta: b = aciertos solo de A, c = aciertos solo de B.
    p bilateral = min(1, 2 * P[X <= min(b, c)]), X ~ Binomial(b + c, 1/2).
    """
    a_ok, b_ok = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    nd = b + c
    if nd == 0:
        return {"only_a": b, "only_b": c, "p": 1.0}
    k = min(b, c)
    cdf = sum(math.comb(nd, i) for i in range(k + 1)) / 2.0 ** nd
    return {"only_a": b, "only_b": c, "p": float(min(1.0, 2.0 * cdf))}


def holm(pvals: Sequence[float], m_family: int = 0) -> np.ndarray:
    """
    Valores p ajustados por Holm. Si m_family > len(pvals), las pruebas que faltan
    cuentan como p = 1 (corrección conservadora mientras la familia está incompleta).
    """
    p = np.asarray(pvals, dtype=np.float64)
    k = len(p)
    m = max(k, m_family)
    full = np.concatenate([p, np.ones(m - k)])
    order = np.argsort(full, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * full[idx])
        adj[idx] = min(1.0, running)
    return adj[:k]
