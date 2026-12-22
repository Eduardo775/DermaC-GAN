#!/usr/bin/env python3
"""
Verificación de los umbrales de calidad del plan (fase C), a partir de las evaluaciones ya realizadas.

No genera imágenes ni vuelve a evaluar: lee los summary.json de eval_masks.py (KID, mIoU_E) y de
diversity.py (ρ_LPIPS, ρ_MS-SSIM) de cada etapa y aplica las reglas del plan.

  Nivel 1 (realismo, solo etapa 2; el plan define el modelo base solo para esa etapa):
      f = (KID_base − KID_sint) / (KID_base − KID_real), con base = B5 de la MISMA semilla y
      KID_real = KID entre dos mitades de las imágenes reales.
      Cumple si la media de f entre semillas ≥ f_min y f > 0 en las tres semillas.
      Sensibilidad: f_min ∈ {0.3, 0.5, 0.7}.
  Nivel 2 (alineación): ρ = mIoU_E / mIoU_real ≥ 0.9 (mIoU_real del mismo conjunto, fijado antes del generador).
  Nivel 3 (diversidad): ρ_LPIPS ≥ 0.9 (principal, decide el nivel); ρ_MS-SSIM ≤ 1.1 (complementario).

Regla del plan: una variante cumple un umbral cuando lo cumple la media de las tres semillas; además se
reporta en cuántas semillas se cumple por separado.

Uso:
  python umbrales_faseC.py --etapa1 results_gan/faseC_etapa1 results_gan/faseC_div_etapa1 \
      --etapa2 results_gan/faseC_etapa2 results_gan/faseC_div_etapa2 --out-dir results_gan/umbrales_faseC
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

F_MIN, F_SENS = 0.5, (0.3, 0.5, 0.7)
RHO_MIN = 0.9
RHO_LPIPS_MIN, RHO_MSSSIM_MAX = 0.9, 1.1
BASE_ARM = "B5"


def parse_run(name):
    m = re.fullmatch(r"(B\d+F?)_s(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else None


def load_stage(masks_dir: Path, div_dir: Path):
    sm = json.loads((masks_dir / "summary.json").read_text(encoding="utf-8"))
    sd = json.loads((div_dir / "summary.json").read_text(encoding="utf-8")) if div_dir else {}
    v = defaultdict(dict)                       # v[(brazo, semilla)][métrica]
    miou_real = sm["results"]["real"]["all"]["miou_E"]
    kid_real = 1000 * sm["kid"]["real_mitades"]["all"]["kid"] if sm.get("kid", {}).get("real_mitades") else None
    for name, res in sm["results"].items():
        key = parse_run(name)
        if key:
            v[key]["miou_E"] = res["all"]["miou_E"]
            v[key]["rho"] = res["all"]["miou_E"] / miou_real
    for name, res in sm.get("kid", {}).items():
        key = parse_run(name)
        if key and res and res.get("all"):
            v[key]["kid"] = 1000 * res["all"]["kid"]
    for name, res in sd.get("groups", {}).get("all", {}).items():
        key = parse_run(name)
        if key and isinstance(res, dict):
            v[key]["rho_lpips"] = res["rho_lpips"]
            v[key]["rho_msssim"] = res["rho_msssim"]
    return v, miou_real, kid_real


def stage_report(label, v, miou_real, kid_real, with_f, P, rows):
    arms = sorted({a for a, _ in v}, key=lambda a: (int(re.sub(r"\D", "", a)), a))
    P(f"{label}: mIoU_real = {miou_real:.3f} (umbral de nivel 2: mIoU_E ≥ {RHO_MIN * miou_real:.3f})"
      + (f" · KID_real (dos mitades) = {kid_real:.2f}" if kid_real is not None else ""))
    if with_f:
        for a in arms:
            for (aa, s), d in v.items():
                if aa == a and (BASE_ARM, s) in v and "kid" in d and kid_real is not None:
                    kb = v[(BASE_ARM, s)]["kid"]
                    d["f"] = (kb - d["kid"]) / (kb - kid_real) if kb != kid_real else float("nan")
    P(f"   {'variante':9s} {'semillas':>8s} {'KID×1000':>9s} {'f':>16s} {'nivel 1':>8s} "
      f"{'ρ (mIoU)':>9s} {'nivel 2':>8s} {'ρ_LPIPS':>8s} {'nivel 3':>8s} {'ρ_MS-SSIM':>10s} {'compl.':>7s}")
    for a in arms:
        seeds = sorted(s for aa, s in v if aa == a)
        get = lambda m: [v[(a, s)][m] for s in seeds if m in v[(a, s)]]
        mean = lambda xs: float(np.mean(xs)) if xs else float("nan")
        kid, rho, rl, rm = get("kid"), get("rho"), get("rho_lpips"), get("rho_msssim")
        r = {"etapa": label, "variante": a, "semillas": seeds,
             "kid_media": mean(kid), "rho_media": mean(rho), "rho_lpips_media": mean(rl), "rho_msssim_media": mean(rm),
             "nivel2": mean(rho) >= RHO_MIN if rho else None,
             "nivel2_semillas": sum(x >= RHO_MIN for x in rho),
             "nivel3": mean(rl) >= RHO_LPIPS_MIN if rl else None,
             "nivel3_semillas": sum(x >= RHO_LPIPS_MIN for x in rl),
             "msssim_complementario": mean(rm) <= RHO_MSSSIM_MAX if rm else None,
             "msssim_semillas": sum(x <= RHO_MSSSIM_MAX for x in rm)}
        f_txt, n1_txt = "no aplica", "—"
        if with_f:
            fs = get("f")
            if a == BASE_ARM:
                f_txt, n1_txt = "base (f = 0)", "no"
                r.update(f_media=0.0, f_semillas=[0.0] * len(seeds), nivel1=False)
            elif fs:
                fm = mean(fs)
                todas_pos = all(x > 0 for x in fs)
                r.update(f_media=fm, f_semillas=fs, f_todas_positivas=todas_pos,
                         nivel1=bool(fm >= F_MIN and todas_pos),
                         **{f"nivel1_fmin_{t}": bool(fm >= t and todas_pos) for t in F_SENS})
                f_txt = f"{fm:+.2f} ({sum(x > 0 for x in fs)}/{len(fs)} > 0)"
                n1_txt = "sí" if r["nivel1"] else "no"
        yn = lambda b, k, n: ("sí" if b else "no") + f" {k}/{n}"
        P(f"   {a:9s} {len(seeds):8d} {mean(kid):9.2f} {f_txt:>16s} {n1_txt:>8s} "
          f"{mean(rho):9.3f} {yn(r['nivel2'], r['nivel2_semillas'], len(rho)):>8s} "
          f"{mean(rl):8.3f} {yn(r['nivel3'], r['nivel3_semillas'], len(rl)):>8s} "
          f"{mean(rm):10.3f} {yn(r['msssim_complementario'], r['msssim_semillas'], len(rm)):>7s}")
        rows.append(r)
    if with_f:
        P("   Nivel 1 por semilla (f respecto a B5 de la misma semilla):")
        for a in arms:
            fs = [v[(a, s)].get("f") for s in sorted(s for aa, s in v if aa == a)]
            if a != BASE_ARM and all(x is not None for x in fs):
                P(f"     {a:7s} " + "  ".join(f"{x:+.3f}" for x in fs))
        P("   Sensibilidad del nivel 1 (cumple si media de f ≥ f_min y f > 0 en todas las semillas):")
        for r in rows:
            if r["etapa"] == label and r["variante"] != BASE_ARM and "f_media" in r:
                P(f"     {r['variante']:7s} " + "  ".join(
                    f"f_min={t}: {'sí' if r.get(f'nivel1_fmin_{t}') else 'no'}" for t in F_SENS))
    P("")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--etapa1", nargs=2, type=Path, metavar=("EVAL_MASKS", "DIVERSITY"))
    p.add_argument("--etapa2", nargs=2, type=Path, metavar=("EVAL_MASKS", "DIVERSITY"))
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    lines, rows = [], []
    P = lines.append
    P("Fase C. Verificación de los umbrales de calidad del plan")
    P("Regla: una variante cumple cuando lo cumple la media de las tres semillas; «k/n» indica en cuántas")
    P("semillas se cumple por separado. El nivel 3 lo decide ρ_LPIPS; ρ_MS-SSIM es complementario.")
    P("")
    if a.etapa1:
        v, mr, kr = load_stage(*a.etapa1)
        stage_report("Etapa 1", v, mr, kr, with_f=False, P=P, rows=rows)
    if a.etapa2:
        v, mr, kr = load_stage(*a.etapa2)
        stage_report("Etapa 2", v, mr, kr, with_f=True, P=P, rows=rows)
    P("Notas. Nivel 1: f = (KID_B5 − KID_variante) / (KID_B5 − KID_real), calculado por semilla con el B5 de la "
      f"misma semilla; criterio f_min = {F_MIN} y f > 0 en las tres semillas. El plan define el modelo base solo "
      "para la etapa 2, por lo que en la etapa 1 el KID se reporta de forma comparativa. B5 obtiene f = 0 por "
      f"construcción. Nivel 2: ρ = mIoU_E / mIoU_real ≥ {RHO_MIN}. Nivel 3: ρ_LPIPS ≥ {RHO_LPIPS_MIN} (principal); "
      f"ρ_MS-SSIM ≤ {RHO_MSSSIM_MAX} (complementario).")
    report = "\n".join(lines)
    (a.out_dir / "report.txt").write_text(report + "\n", encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out_dir / "umbrales.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()})
    (a.out_dir / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=float),
                                            encoding="utf-8")
    print(report)
    print(f"\n[ok] Resultados en {a.out_dir}")


if __name__ == "__main__":
    main()
