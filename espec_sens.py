#!/usr/bin/env python3
"""Especificidad a sensibilidad fija para M_A (D5) y M_B (D3).

Para cada conjunto se toma la curva ROC del ensamble (media de las probabilidades de las
5 semillas) y se reporta la mayor especificidad entre los umbrales con sensibilidad >= objetivo.
IC 95 % por bootstrap estratificado pareado (2,000 remuestreos, mismos índices para ambos modelos).
También se reporta la diferencia por semilla (semilla k de D5 frente a semilla k de D3).

Uso: python espec_sens.py --runs runs_clf --out-dir runs_clf/analisis_espec_sens
"""
import argparse, json
from pathlib import Path
import csv
import numpy as np


def roc_curve(y, p):
    # Curva ROC con umbrales en cada valor distinto de p (equivalente a sklearn.metrics.roc_curve).
    o = np.argsort(-p, kind="mergesort"); y, p = y[o], p[o]
    cut = np.r_[np.where(np.diff(p))[0], len(p) - 1]
    tp = np.cumsum(y)[cut]; fp = (cut + 1) - tp
    tpr = np.r_[0, tp] / max(y.sum(), 1); fpr = np.r_[0, fp] / max((1 - y).sum(), 1)
    return fpr, tpr, None


def roc_auc_score(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.trapz(tpr, fpr)) if hasattr(np, "trapz") else float(np.trapezoid(tpr, fpr))

def spec_at_sens(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    ok = tpr >= target - 1e-12
    return float(1 - fpr[ok].min())

def load(runs, cfg, seeds):
    """{semilla: {conjunto: {id: (label, prob)}}} a partir de predictions.csv."""
    P = {}
    for s in seeds:
        P[s] = {}
        with open(Path(runs) / f"{cfg}_s{s}" / "predictions.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                P[s].setdefault(r["dataset"], {})[r["id"]] = (int(r["label"]), float(r["prob"]))
    return P

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_clf")
    ap.add_argument("--a", default="D5"); ap.add_argument("--b", default="D3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.95])
    ap.add_argument("--sets", nargs="+", default=["test", "ph2", "derm7pt"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default="runs_clf/analisis_espec_sens")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    A, B = load(a.runs, a.a, a.seeds), load(a.runs, a.b, a.seeds)
    rows, lines = [], []
    for ds in a.sets:
        def mat(P):
            ids = sorted(P[a.seeds[0]][ds])
            y = np.array([P[a.seeds[0]][ds][i][0] for i in ids])
            return y, np.stack([[P[s][ds][i][1] for i in ids] for s in a.seeds])
        ya, pa = mat(A); yb, pb = mat(B)
        assert (ya == yb).all()
        y, ea, eb = ya, pa.mean(0), pb.mean(0)
        rng = np.random.default_rng(0)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(a.n_boot)]
        lines.append(f"{ds}: n={len(y)} (melanomas {int(y.sum())}) | AUC ensamble {a.a} {roc_auc_score(y, ea):.3f}, {a.b} {roc_auc_score(y, eb):.3f}")
        for t in a.targets:
            sa, sb = spec_at_sens(y, ea, t), spec_at_sens(y, eb, t)
            bs = np.array([[spec_at_sens(y[i], ea[i], t), spec_at_sens(y[i], eb[i], t)] for i in idx])
            ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            per = [spec_at_sens(y, pa[k], t) - spec_at_sens(y, pb[k], t) for k in range(len(a.seeds))]
            r = {"dataset": ds, "target_sens": t, "spec_A": sa, "spec_A_ci": ci(bs[:, 0]), "spec_B": sb,
                 "spec_B_ci": ci(bs[:, 1]), "diff": sa - sb, "diff_ci": ci(bs[:, 0] - bs[:, 1]),
                 "diff_per_seed": per, "seeds_positive": int(sum(d > 0 for d in per))}
            rows.append(r)
            lines.append(f"  sens>={t:.2f}  espec {a.a} {sa:.3f} [{r['spec_A_ci'][0]:.3f}, {r['spec_A_ci'][1]:.3f}]"
                         f"  {a.b} {sb:.3f} [{r['spec_B_ci'][0]:.3f}, {r['spec_B_ci'][1]:.3f}]"
                         f"  dif {sa - sb:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]"
                         f"  semillas>0 {r['seeds_positive']}/{len(per)}  ({', '.join(f'{d:+.3f}' for d in per)})")
    txt = "\n".join(lines); print(txt)
    (out / "resumen.txt").write_text(txt + "\n", encoding="utf-8")
    (out / "resumen.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
