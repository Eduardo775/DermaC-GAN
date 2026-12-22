#!/usr/bin/env python3
"""
Fase D. Análisis estadístico de los clasificadores (secciones 4.5 y 5.2 del plan).

Lee <runs>/<config>_s<semilla>/predictions.csv de train_clf.py y calcula:

  1. Por semilla (5.2.4): AUC, sensibilidad, especificidad, F1 y exactitud balanceada con el
     umbral de Youden de la validación de cada ejecución; media ± d.e. entre semillas.
  2. Ensamble de semillas (5.2.3 a 5.2.5): promedio de las probabilidades; umbral de Youden en
     la validación del ensamble; cada métrica con IC 95 % por bootstrap estratificado (2000).
  3. Selección sin mirar la prueba (5.2.6): la mejor configuración de referencia (D1, D2 o D3)
     y la mejor cantidad de sintéticas, M_A (D4, D5 o D6), por AUC del ensamble en la validación.
  4. Comparaciones planificadas (Tabla 6), seis por conjunto externo:
       R   M_A frente a la mejor referencia            (PI3)  DeLong + McNemar complementaria
       Q4  D4 frente a D1                              (PI4)  DeLong
       Q5  D5 frente a D1                              (PI4)  DeLong
       Q6  D6 frente a D1                              (PI4)  DeLong
       S   M_A frente a D7 (sin Lseg, modelo B4)       (PI2)  DeLong
       A   M_A frente a D8 (sin ADA, modelo B5)        (complementaria)  DeLong
     Holm sobre las 12 pruebas de DeLong de PH2 y Derm7pt (las que aún no existen cuentan como
     p = 1). Para cada comparación: ΔAUC y Δsensibilidad con IC 95 % por bootstrap pareado,
     consistencia entre semillas (semillas con ΔAUC > 0) y McNemar (global y solo melanomas)
     en la comparación R. ΔAUC = AUC(primera) - AUC(segunda): en S y A, un valor positivo
     indica que el componente (Lseg o ADA) aporta.
  5. Las mismas comparaciones en la prueba interna de HAM10000, descriptivas (sin Holm).
  6. Análisis conjunto PH2 + Derm7pt (5.2.8, complementario): ΔAUC combinada por inverso de
     la varianza de DeLong de cada conjunto, de modo que no se mezclan puntuaciones de
     conjuntos distintos (se considera el conjunto de origen).
  7. Exploratorias (sin corrección): D2 y D3 frente a D1.
  8. Ablación posterior de ADA (si existe D9, sintéticas de B3F con p = 0.2 fija), exploratoria
     y fuera de la familia de Holm: D9 frente a M_A, D8, D1 y la mejor referencia.

Las comparaciones cuyas configuraciones aún no existen se omiten y se indican como pendientes.

Uso:
  python analyze_clf.py --runs runs_clf
  python analyze_clf.py --runs runs_clf --out runs_clf/analisis_D9   # con D9, sin tocar el análisis anterior
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from dsa.clf_metrics import (auc, binary_metrics, delong_ci, delong_paired, holm, mcnemar_exact,
                             normal_two_sided_p, youden_threshold)
from dsa.utils import save_json

EXTERNAL = ("ph2", "derm7pt")
ALL_SETS = ("val", "test", "ph2", "derm7pt")
SET_NAMES = {"val": "Validación HAM", "test": "Prueba HAM", "ph2": "PH2", "derm7pt": "Derm7pt",
             "ph2+derm7pt": "PH2 + Derm7pt"}
REFERENCE = ("D1", "D2", "D3")
SYNTH_QUANTITY = ("D4", "D5", "D6")
ABLATION = "D9"          # ablación posterior de ADA (sintéticas de B3F); no entra en Holm
FACTORIAL = "D10"        # diseno factorial (sinteticas de B4F, sin Lseg, p fija); no entra en Holm
FAMILY_SIZE = 12
MIN_RELEVANT = 0.02
METRICS = ("auc", "sens", "spec", "f1", "bal_acc")
N_SYNTH: Dict[str, set] = {}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs_clf"))
    p.add_argument("--out", type=Path, default=None, help="Carpeta de salida (por omisión <runs>/analisis)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--min-seeds", type=int, default=1, help="Semillas mínimas para incluir una configuración")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- lectura
def load_runs(root: Path):
    runs = defaultdict(dict)
    for d in sorted(root.iterdir()):
        m = re.fullmatch(r"(D\d+)_s(\d+)", d.name)
        if not (m and (d / "summary.json").exists() and (d / "predictions.csv").exists()):
            continue
        data = defaultdict(lambda: ([], [], []))
        with open(d / "predictions.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ids, y, p = data[r["dataset"]]
                ids.append(r["id"]); y.append(int(r["label"])); p.append(float(r["prob"]))
        runs[m.group(1)][int(m.group(2))] = {k: (v[0], np.array(v[1]), np.array(v[2])) for k, v in data.items()}
        N_SYNTH.setdefault(m.group(1), set()).add(json.loads((d / "summary.json").read_text(encoding="utf-8")).get("n_synth", 0))
    return runs


def check_alignment(runs) -> Dict[str, tuple]:
    ref = {}
    for cfg, seeds in runs.items():
        for s, data in seeds.items():
            for k, (ids, y, _) in data.items():
                if k not in ref:
                    ref[k] = (ids, y)
                elif ids != ref[k][0] or not np.array_equal(y, ref[k][1]):
                    raise ValueError(f"{cfg}_s{s}: el conjunto {k} no coincide con el de otras ejecuciones")
    return ref


# ----------------------------------------------------------------------------- bootstrap
def strat_indices(y: np.ndarray, n_boot: int, seed: int):
    """Remuestreo con reemplazo dentro de cada clase (mantiene la proporción de melanomas)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def fast_metrics(y, p, thr):
    pred = p >= thr
    pos = y == 1
    tp, fn = int((pred & pos).sum()), int((~pred & pos).sum())
    fp, tn = int((pred & ~pos).sum()), int((~pred & ~pos).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return {"auc": auc(y, p), "sens": sens, "spec": spec, "f1": f1, "bal_acc": 0.5 * (sens + spec)}


def ci(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"),) * 2


def boot_metrics(y, p, thr, n_boot, seed):
    acc = defaultdict(list)
    for i in strat_indices(y, n_boot, seed):
        for k, v in fast_metrics(y[i], p[i], thr).items():
            acc[k].append(v)
    return {k: ci(v) for k, v in acc.items()}


def boot_paired(y, pa, ta, pb, tb, n_boot, seed):
    """Mismos remuestreos para ambas configuraciones: IC de ΔAUC y Δsensibilidad."""
    d_auc, d_sens = [], []
    pos = y == 1
    for i in strat_indices(y, n_boot, seed):
        yi = y[i]
        d_auc.append(auc(yi, pa[i]) - auc(yi, pb[i]))
        pi = pos[i]
        d_sens.append((pa[i][pi] >= ta).mean() - (pb[i][pi] >= tb).mean())
    return ci(d_auc), ci(d_sens)


# ----------------------------------------------------------------------------- comparación
def compare(code, question, ca, cb, k, ref, ens, runs, a, mcnemar: bool):
    y = ref[k][1]
    pa, pb = ens[ca]["p"][k], ens[cb]["p"][k]
    ta, tb = ens[ca]["thr"], ens[cb]["thr"]
    dl = delong_paired(y, pa, pb)
    (alo, ahi), (slo, shi) = boot_paired(y, pa, ta, pb, tb, a.n_boot, a.boot_seed + 101)
    common = sorted(set(runs[ca]) & set(runs[cb]))
    per_seed = [auc(y, runs[ca][s][k][2]) - auc(y, runs[cb][s][k][2]) for s in common]
    sens_a = float((pa[y == 1] >= ta).mean())
    sens_b = float((pb[y == 1] >= tb).mean())
    row = {"code": code, "question": question, "a": ca, "b": cb, "dataset": k,
           "auc_a": dl["auc_a"], "auc_b": dl["auc_b"], "delta_auc": dl["diff"], "delta_auc_lo": alo, "delta_auc_hi": ahi,
           "se_delong": dl["se"], "z_delong": dl["z"], "p_delong": dl["p"], "p_holm": None,
           "sens_a": sens_a, "sens_b": sens_b, "delta_sens": sens_a - sens_b, "delta_sens_lo": slo, "delta_sens_hi": shi,
           "seeds_common": len(common), "seeds_positive": int(sum(d > 0 for d in per_seed)),
           "delta_auc_seed_mean": float(np.mean(per_seed)) if per_seed else None,
           "delta_auc_seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
           "relevant": bool(dl["diff"] >= MIN_RELEVANT),
           "p_mcnemar": None, "p_mcnemar_mel": None}
    if mcnemar:
        ok_a, ok_b = (pa >= ta) == (y == 1), (pb >= tb) == (y == 1)
        mc, mcm = mcnemar_exact(ok_a, ok_b), mcnemar_exact(ok_a[y == 1], ok_b[y == 1])
        row.update(mcnemar_only_a=mc["only_a"], mcnemar_only_b=mc["only_b"], p_mcnemar=mc["p"],
                   mcnemar_mel_only_a=mcm["only_a"], mcnemar_mel_only_b=mcm["only_b"], p_mcnemar_mel=mcm["p"])
    return row


def pooled(rows_by_set):
    """Combinación por inverso de la varianza de las ΔAUC de PH2 y Derm7pt (efecto fijo)."""
    rs = [r for r in rows_by_set if r["se_delong"] > 0]
    if len(rs) < 2:
        return None
    w = np.array([1.0 / r["se_delong"] ** 2 for r in rs])
    d = np.array([r["delta_auc"] for r in rs])
    est, se = float((w * d).sum() / w.sum()), float(1.0 / math.sqrt(w.sum()))
    r0 = rs[0]
    return {"code": r0["code"], "question": r0["question"], "a": r0["a"], "b": r0["b"], "dataset": "ph2+derm7pt",
            "delta_auc": est, "delta_auc_lo": est - 1.959964 * se, "delta_auc_hi": est + 1.959964 * se,
            "se_delong": se, "z_delong": est / se, "p_delong": normal_two_sided_p(est / se),
            "weights": {r["dataset"]: float(wi / w.sum()) for r, wi in zip(rs, w)}}


# ----------------------------------------------------------------------------- salida
def fmt(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def write_comparisons(P, rows, holm_col):
    if not rows:
        P("   (sin comparaciones disponibles)")
        return
    P(f"   {'':3s} {'A vs B':10s} {'conjunto':13s} {'ΔAUC':>7s} {'IC95 bootstrap':>17s} {'p DeLong':>9s}"
      + (f" {'p Holm':>7s}" if holm_col else "")
      + f" {'Δsens':>7s} {'IC95 bootstrap':>17s} {'semillas>0':>10s} {'p McN':>7s} {'p McN mel':>9s}")
    for r in rows:
        P(f"   {r['code']:3s} {r['a'] + ' vs ' + r['b']:10s} {SET_NAMES[r['dataset']]:13s} {r['delta_auc']:+7.3f} "
          f"{'[' + fmt(r['delta_auc_lo'], sign=True) + ', ' + fmt(r['delta_auc_hi'], sign=True) + ']':>17s} {r['p_delong']:9.4f}"
          + (f" {fmt(r['p_holm'], 4):>7s}" if holm_col else "")
          + f" {r['delta_sens']:+7.3f} {'[' + fmt(r['delta_sens_lo'], sign=True) + ', ' + fmt(r['delta_sens_hi'], sign=True) + ']':>17s}"
          f" {str(r['seeds_positive']) + '/' + str(r['seeds_common']):>10s} {fmt(r['p_mcnemar'], 4):>7s} {fmt(r['p_mcnemar_mel'], 4):>9s}")


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# ----------------------------------------------------------------------------- principal
def main(argv=None):
    a = parse_args(argv)
    out = a.out or a.runs / "analisis"
    out.mkdir(parents=True, exist_ok=True)
    runs = {c: s for c, s in load_runs(a.runs).items() if len(s) >= a.min_seeds}
    if not runs:
        raise SystemExit(f"No hay ejecuciones terminadas en {a.runs}")
    ref = check_alignment(runs)
    sets_present = [k for k in ALL_SETS if k in ref]
    ext_present = [k for k in EXTERNAL if k in ref]
    cfgs = sorted(runs, key=lambda c: int(c[1:]))
    lines: List[str] = []
    P = lines.append
    P("Fase D. Análisis de los clasificadores")
    P("Configuraciones: " + ", ".join(f"{c} ({len(runs[c])} semillas: {sorted(runs[c])})" for c in cfgs))
    P("Conjuntos: " + ", ".join(f"{SET_NAMES[k]} n={len(ref[k][1])} ({int(ref[k][1].sum())} mel)" for k in sets_present))
    P("")

    # 1. por semilla
    seed_rows = []
    for c in cfgs:
        for s, data in sorted(runs[c].items()):
            thr = youden_threshold(*data["val"][1:])
            for k in sets_present:
                seed_rows.append({"config": c, "seed": s, "dataset": k, **binary_metrics(data[k][1], data[k][2], thr)})
    P("1. Media ± d.e. entre las semillas (umbral de Youden de la validación de cada ejecución)")
    P(f"{'conf':5s} {'conjunto':15s} " + " ".join(f"{h:>15s}" for h in ("AUC", "sens", "espec", "F1", "exact. bal.")))
    for c in cfgs:
        for k in sets_present:
            rr = [r for r in seed_rows if r["config"] == c and r["dataset"] == k]
            cell = lambda key: (f"{np.mean([r[key] for r in rr]):.3f} ± "
                                f"{np.std([r[key] for r in rr], ddof=1) if len(rr) > 1 else 0:.3f}")
            P(f"{c:5s} {SET_NAMES[k]:15s} " + " ".join(f"{cell(m):>15s}" for m in METRICS))
    P("")

    # 2. ensamble
    ens, ens_rows = {}, []
    for c in cfgs:
        seeds = sorted(runs[c])
        probs = {k: np.mean([runs[c][s][k][2] for s in seeds], axis=0) for k in sets_present}
        thr = youden_threshold(ref["val"][1], probs["val"])
        ens[c] = {"p": probs, "thr": thr, "seeds": seeds}
        for i, k in enumerate(sets_present):
            y = ref[k][1]
            m = binary_metrics(y, probs[k], thr)
            dl = delong_ci(y, probs[k])
            b = boot_metrics(y, probs[k], thr, a.n_boot, a.boot_seed + i)
            row = {"config": c, "n_seeds": len(seeds), "dataset": k, **m,
                   "auc_delong_lo": dl["lo"], "auc_delong_hi": dl["hi"]}
            for key in METRICS:
                row[f"{key}_lo"], row[f"{key}_hi"] = b[key]
            ens_rows.append(row)
    P("2. Ensamble de semillas (umbral de Youden en la validación del ensamble; IC 95 % por bootstrap estratificado)")
    P(f"{'conf':5s} {'conjunto':15s} " + " ".join(f"{h:>21s}" for h in ("AUC", "sens", "espec", "F1", "exact. bal.")))
    for r in ens_rows:
        cells = [f"{r[m]:.3f} [{fmt(r[m + '_lo'])}, {fmt(r[m + '_hi'])}]" for m in METRICS]
        P(f"{r['config']:5s} {SET_NAMES[r['dataset']]:15s} " + " ".join(f"{x:>21s}" for x in cells))
    P("")

    # 3. selección por validación
    val_auc = {c: auc(ref["val"][1], ens[c]["p"]["val"]) for c in cfgs}
    best_ref = max((c for c in REFERENCE if c in ens), key=val_auc.get, default=None)
    m_a = max((c for c in SYNTH_QUANTITY if c in ens), key=val_auc.get, default=None)
    P("3. Selección por AUC del ensamble en la validación de HAM10000 (sin mirar los conjuntos de prueba)")
    for label, grp, best in (("Mejor referencia", REFERENCE, best_ref), ("M_A (mejor cantidad)", SYNTH_QUANTITY, m_a)):
        got = ", ".join(f"{c}={val_auc[c]:.4f}" for c in grp if c in val_auc)
        P(f"   {label}: " + (f"{got}  -> {best}" if best else "pendiente"))
    for c in ("D7", "D8"):
        if m_a and c in N_SYNTH and N_SYNTH[c] != N_SYNTH[m_a]:
            P(f"   [aviso] {c} usa {sorted(N_SYNTH[c])} sintéticas y {m_a} usa {sorted(N_SYNTH[m_a])}; "
              "el plan pide la misma cantidad")
    P("")

    # 4. comparaciones planificadas (Tabla 6)
    plan = [("R", "PI3", m_a, best_ref, True), ("Q4", "PI4", "D4", "D1", False), ("Q5", "PI4", "D5", "D1", False),
            ("Q6", "PI4", "D6", "D1", False), ("S", "PI2", m_a, "D7", False), ("A", "compl.", m_a, "D8", False)]

    def run_plan(sets):
        rows, pending = [], []
        for code, q, ca, cb, mc in plan:
            for k in sets:
                if ca is None or cb is None or ca not in ens or cb not in ens:
                    pending.append(f"{code} {SET_NAMES[k]}: {ca or 'M_A'} frente a {cb or '?'}")
                elif ca == cb:
                    pending.append(f"{code} {SET_NAMES[k]}: {ca} frente a sí misma (se omite)")
                else:
                    rows.append(compare(code, q, ca, cb, k, ref, ens, runs, a, mc))
        return rows, pending

    conf_rows, pending = run_plan(ext_present)
    if conf_rows:
        for r, pa in zip(conf_rows, holm([r["p_delong"] for r in conf_rows], FAMILY_SIZE)):
            r["p_holm"] = float(pa)
    P(f"4. Comparaciones planificadas en PH2 y Derm7pt (DeLong pareada; Holm sobre {FAMILY_SIZE} pruebas, "
      "las que faltan cuentan como p = 1)")
    write_comparisons(P, conf_rows, holm_col=True)
    if pending:
        P("   Pendientes: " + "; ".join(pending))
    P("")

    # 5. prueba interna de HAM10000
    ham_rows, _ = run_plan(["test"]) if "test" in ref else ([], [])
    P("5. Las mismas comparaciones en la prueba interna de HAM10000 (descriptivas, sin corrección)")
    write_comparisons(P, ham_rows, holm_col=False)
    P("")

    # 6. conjunto PH2 + Derm7pt
    pool_rows = []
    for code, *_ in plan:
        pr = pooled([r for r in conf_rows if r["code"] == code])
        if pr:
            pool_rows.append(pr)
    P("6. Análisis conjunto PH2 + Derm7pt (complementario; ΔAUC combinada por inverso de la varianza de DeLong)")
    if pool_rows:
        P(f"   {'':3s} {'A vs B':10s} {'ΔAUC':>7s} {'IC95':>17s} {'p':>8s}  pesos (PH2 / Derm7pt)")
        for r in pool_rows:
            wts = r["weights"]
            P(f"   {r['code']:3s} {r['a'] + ' vs ' + r['b']:10s} {r['delta_auc']:+7.3f} "
              f"{'[' + fmt(r['delta_auc_lo'], sign=True) + ', ' + fmt(r['delta_auc_hi'], sign=True) + ']':>17s} "
              f"{r['p_delong']:8.4f}  {wts.get('ph2', 0):.2f} / {wts.get('derm7pt', 0):.2f}")
    else:
        P("   (sin comparaciones disponibles)")
    P("")

    # 7. exploratorias
    expl = [compare("E", "explor.", c, "D1", k, ref, ens, runs, a, True)
            for c in ("D2", "D3") if c in ens and "D1" in ens for k in ["test"] + ext_present if k in ref]
    P("7. Exploratorias, sin corrección: correcciones convencionales frente a D1")
    write_comparisons(P, expl, holm_col=False)
    P("")

    # 8. ablación posterior de ADA (D9 = sintéticas de B3F, aumento con p fija)
    abl, abl_pool = [], []
    if ABLATION in ens:
        abl_plan = [("F1", ABLATION, m_a, False), ("F2", ABLATION, "D8", False),
                    ("F3", ABLATION, "D1", False), ("F4", ABLATION, best_ref, True)]
        abl_plan = [t for t in abl_plan if t[2] in ens and t[2] != ABLATION]
        abl = [compare(code, "ablación", ca, cb, k, ref, ens, runs, a, mc)
               for code, ca, cb, mc in abl_plan for k in ["test"] + ext_present if k in ref]
        for code, *_ in abl_plan:
            pr = pooled([r for r in abl if r["code"] == code and r["dataset"] in EXTERNAL])
            if pr:
                abl_pool.append(pr)
        if m_a and ABLATION in N_SYNTH and N_SYNTH[ABLATION] != N_SYNTH[m_a]:
            P(f"   [aviso] {ABLATION} usa {sorted(N_SYNTH[ABLATION])} sintéticas y {m_a} usa {sorted(N_SYNTH[m_a])}")
        P(f"8. Ablación posterior de ADA, exploratoria y fuera de la familia de Holm: {ABLATION} "
          "(sintéticas de B3F, aumento con p = 0.2 fija)")
        P(f"   F1 = frente a M_A ({m_a}, B3 con ADA inactivo); F2 = frente a D8 (B5, sin ADA); "
          f"F3 = frente a D1; F4 = frente a la mejor referencia ({best_ref})")
        write_comparisons(P, abl, holm_col=False)
        if abl_pool:
            P("   Conjunto PH2 + Derm7pt (inverso de la varianza)")
            for r in abl_pool:
                P(f"   {r['code']:3s} {r['a'] + ' vs ' + r['b']:10s} {r['delta_auc']:+7.3f} "
                  f"[{fmt(r['delta_auc_lo'], sign=True)}, {fmt(r['delta_auc_hi'], sign=True)}]  p = {r['p_delong']:.4f}")
        P("")
    # 9. diseno factorial del aumento fijo y de Lseg (D10 = sinteticas de B4F, sin Lseg, p = 0.2 fija)
    fac, fac_pool = [], []
    if FACTORIAL in ens:
        fac_plan = [("G1", ABLATION, FACTORIAL, False), ("G2", FACTORIAL, "D7", False),
                    ("G3", FACTORIAL, "D1", False)]
        fac_plan = [t for t in fac_plan if t[1] in ens and t[2] in ens]
        fac = [compare(code, "factorial", ca, cb, k, ref, ens, runs, a, mc)
               for code, ca, cb, mc in fac_plan for k in ["test"] + ext_present if k in ref]
        for code, *_ in fac_plan:
            pr = pooled([r for r in fac if r["code"] == code and r["dataset"] in EXTERNAL])
            if pr:
                fac_pool.append(pr)
        if ABLATION in N_SYNTH and FACTORIAL in N_SYNTH and N_SYNTH[ABLATION] != N_SYNTH[FACTORIAL]:
            P(f"   [aviso] {FACTORIAL} usa {sorted(N_SYNTH[FACTORIAL])} sinteticas y {ABLATION} usa {sorted(N_SYNTH[ABLATION])}")
        P(f"9. Diseno factorial del aumento con p fija y de Lseg, exploratorio y fuera de la familia de Holm: "
          f"{FACTORIAL} (sinteticas de B4F, sin Lseg, aumento con p = 0.2 fija)")
        P(f"   G1 = {ABLATION} frente a {FACTORIAL} (aporte de Lseg con aumento fijo); "
          f"G2 = {FACTORIAL} frente a D7 (aporte del aumento fijo sin Lseg); G3 = {FACTORIAL} frente a D1")
        write_comparisons(P, fac, holm_col=False)
        if fac_pool:
            P("   Conjunto PH2 + Derm7pt (inverso de la varianza)")
            for r in fac_pool:
                P(f"   {r['code']:3s} {r['a'] + ' vs ' + r['b']:10s} {r['delta_auc']:+7.3f} "
                  f"[{fmt(r['delta_auc_lo'], sign=True)}, {fmt(r['delta_auc_hi'], sign=True)}]  p = {r['p_delong']:.4f}")
        P("")
    P("Notas. ΔAUC y Δsens = valor de la primera configuración menos el de la segunda; en S y A un valor positivo "
      "indica que el componente aporta. Δsens usa el umbral de Youden del ensamble de cada configuración. "
      "Semillas>0 = semillas con ΔAUC positiva (semillas pareadas por número; el emparejamiento es parcial "
      "cuando hay sintéticas). McNemar es complementaria y solo se aplica a la comparación R; la versión «mel» "
      f"usa solo melanomas. Relevante = ΔAUC ≥ {MIN_RELEVANT}.")

    report = "\n".join(lines)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    write_csv(out / "seeds.csv", seed_rows)
    write_csv(out / "ensemble.csv", ens_rows)
    write_csv(out / "comparisons.csv",
              [dict(r, family="planificada") for r in conf_rows] + [dict(r, family="ham_test") for r in ham_rows]
              + [dict(r, family="exploratoria") for r in expl] + [dict(r, family="ablacion_ada") for r in abl] + [dict(r, family="factorial") for r in fac])
    write_csv(out / "pooled.csv", [{k: v for k, v in r.items() if k != "weights"}
                                   for r in pool_rows + abl_pool + fac_pool])
    save_json(out / "summary.json", {"configs": {c: sorted(runs[c]) for c in cfgs}, "val_auc_ensemble": val_auc,
                                     "best_reference": best_ref, "m_a": m_a, "planned": conf_rows,
                                     "pooled": pool_rows, "pending": pending, "n_boot": a.n_boot,
                                     "ablation_ada": abl, "ablation_ada_pooled": abl_pool, "factorial": fac, "factorial_pooled": fac_pool})
    print(report)
    print(f"\n[ok] Resultados en {out}")


if __name__ == "__main__":
    main()
