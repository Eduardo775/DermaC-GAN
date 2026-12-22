#!/usr/bin/env python3
"""
Diagnóstico del control de calidad (QC) de la corrida A3 con las máscaras de
referencia de Tschandl. Responde tres preguntas:

  1. ¿Qué métrica del QC separa mejor las máscaras malas (IoU < 0.5)?  -> AUC
  2. ¿Qué tipo de error cometen las máscaras malas que el QC no detecta?
       sobresegmentación (S marca más que la referencia), subsegmentación
       (marca menos) o desplazamiento (tamaño parecido, lugar distinto).
  3. ¿Cómo cambian sensibilidad y precisión al mover el umbral de
       incertidumbre? Se ajusta en las clases NO melanoma y se informa en
       melanoma, para no ajustar y evaluar sobre las mismas imágenes.

Además genera mosaicos para inspección visual de las máscaras malas que el QC
no marcó: contorno ROJO = S, contorno VERDE = referencia de Tschandl.

  python qc_diagnostico.py \
      --qc data/HAM10000/masks_S/qc.csv \
      --per-image results/S_ham_tschandl/per_image.csv \
      --metadata data/HAM10000/HAM10000_metadata.csv \
      --data-dir data/HAM10000/processed/with_masks \
      --s-masks data/HAM10000/masks_S/masks \
      --out-dir results/qc_diagnostico
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def read_metadata(path):
    with open(path, newline="", encoding="utf-8") as f:
        dialect = csv.Sniffer().sniff(f.read(4096), delimiters=",\t")
        f.seek(0)
        return {r["image_id"].strip('"'): r["dx"].strip('"') for r in csv.DictReader(f, dialect=dialect)}


def auc(scores, labels):
    """AUC por la fórmula de rangos (Mann-Whitney). labels: 1 = máscara mala."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = labels.sum(), (1 - labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):  # rangos promedio en empates
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def error_type(pred_frac, gt_frac):
    ratio = pred_frac / max(gt_frac, 1e-6)
    if ratio > 1.5:
        return "sobresegmentación"
    if ratio < 1 / 1.5:
        return "subsegmentación"
    return "desplazamiento/forma"


def overlay(img, s_mask, ref_mask, iou, sid):
    out = img.copy()
    for m, color in [(ref_mask, (0, 200, 0)), (s_mask, (0, 0, 255))]:  # BGR
        contours, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, color, 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(out, f"{sid[-7:]} IoU={iou:.2f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return out


def mosaic(ids, iou, args, path, cols=6, max_n=36):
    ids = ids[:max_n]
    if not ids:
        return 0
    tiles = []
    for sid in ids:
        img = cv2.imread(str(args.data_dir / "images" / f"{sid}.png"))
        ref = cv2.imread(str(args.data_dir / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        sm = cv2.imread(str(args.s_masks / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or ref is None or sm is None:
            continue
        tiles.append(overlay(img, sm, ref, iou[sid], sid))
    if not tiles:
        return 0
    h, w = tiles[0].shape[:2]
    while len(tiles) % cols:
        tiles.append(np.zeros((h, w, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))
    return len(ids)


def sens_prec(ids, bad, flagged):
    malas = [i for i in ids if bad[i]]
    marcadas = [i for i in ids if flagged[i]]
    det = [i for i in malas if flagged[i]]
    return (100 * len(det) / max(len(malas), 1), 100 * len(det) / max(len(marcadas), 1), len(marcadas))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qc", type=Path, required=True)
    p.add_argument("--per-image", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="Carpeta con images/ y masks/ (referencia)")
    p.add_argument("--s-masks", type=Path, required=True, help="Carpeta con las máscaras de S")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bad-iou", type=float, default=0.5)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    qc = {r["id"]: r for r in csv.DictReader(open(args.qc, encoding="utf-8"))}
    pi = {r["id"]: r for r in csv.DictReader(open(args.per_image, encoding="utf-8"))}
    dx = read_metadata(args.metadata)
    ids = sorted(set(qc) & set(pi))
    iou = {i: float(pi[i]["iou"]) for i in ids}
    bad = {i: int(iou[i] < args.bad_iou) for i in ids}
    flagged = {i: int(qc[i]["needs_review"]) for i in ids}
    mel = [i for i in ids if dx.get(i) == "mel"]
    no_mel = [i for i in ids if dx.get(i) != "mel"]
    report = {"n": len(ids), "n_malas": sum(bad.values())}

    # 1) Poder discriminante de cada métrica del QC
    print("\n1) AUC de cada métrica para detectar máscaras con IoU < %.2f (0.5 = azar)" % args.bad_iou)
    metric_scores = {
        "uncertain_ratio": [float(qc[i]["uncertain_ratio"]) for i in ids],
        "border_fraction": [float(qc[i]["border_fraction"]) for i in ids],
        "n_components": [float(qc[i]["n_components"]) for i in ids],
        "1 - largest_component_share": [1 - float(qc[i]["largest_component_share"]) for i in ids],
        "|log(area_fraction)| (área extrema)": [abs(np.log(max(float(qc[i]["area_fraction"]), 1e-4) / 0.2)) for i in ids],
    }
    labels = [bad[i] for i in ids]
    report["auc"] = {}
    for name, sc in metric_scores.items():
        a = auc(sc, labels)
        report["auc"][name] = a
        print(f"   {name:38s} AUC = {a:.3f}")

    # 2) Tipo de error de las máscaras malas, detectadas y no detectadas
    print("\n2) Tipo de error de las máscaras malas (tamaño de S frente a la referencia)")
    report["tipo_error"] = {}
    for grupo, sel in [("detectadas por QC", [i for i in ids if bad[i] and flagged[i]]),
                       ("NO detectadas", [i for i in ids if bad[i] and not flagged[i]])]:
        counts = {}
        for i in sel:
            t = error_type(float(pi[i]["pred_fraction"]), float(pi[i]["gt_fraction"]))
            counts[t] = counts.get(t, 0) + 1
        report["tipo_error"][grupo] = counts
        txt = ", ".join(f"{k}: {v} ({100 * v / max(len(sel), 1):.0f} %)" for k, v in sorted(counts.items()))
        print(f"   {grupo:18s} (n={len(sel):3d}) -> {txt}")

    # 3) Barrido del umbral de incertidumbre (las demás banderas se mantienen)
    print("\n3) Barrido de max_uncertain (ajuste en NO melanoma, informe en melanoma)")
    print(f"   {'umbral':>6s} | {'NO mel: sens  prec  marcadas':>30s} | {'mel: sens  prec  marcadas':>27s}")
    other = {i: any(int(qc[i][f]) for f in ["flag_empty", "flag_full", "flag_fragmented", "flag_border"]) for i in ids}
    unc = {i: float(qc[i]["uncertain_ratio"]) for i in ids}
    report["barrido"] = []
    for t in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        fl = {i: int(other[i] or unc[i] > t) for i in ids}
        s0, p0, m0 = sens_prec(no_mel, bad, fl)
        s1, p1, m1 = sens_prec(mel, bad, fl)
        report["barrido"].append({"umbral": t, "no_mel": [s0, p0, m0], "mel": [s1, p1, m1]})
        print(f"   {t:6.2f} | {s0:9.1f} % {p0:5.1f} % {m0:8d} | {s1:7.1f} % {p1:5.1f} % {m1:6d}")

    # Mosaicos de inspección visual: malas NO detectadas, de peor a mejor IoU
    missed = sorted([i for i in ids if bad[i] and not flagged[i]], key=lambda i: iou[i])
    missed_mel = [i for i in missed if dx.get(i) == "mel"]
    n1 = mosaic(missed, iou, args, args.out_dir / "no_detectadas_todas.png")
    n2 = mosaic(missed_mel, iou, args, args.out_dir / "no_detectadas_melanoma.png")
    with open(args.out_dir / "no_detectadas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "dx", "iou", "pred_fraction", "gt_fraction", "uncertain_ratio", "tipo_error"])
        for i in missed:
            w.writerow([i, dx.get(i, ""), iou[i], pi[i]["pred_fraction"], pi[i]["gt_fraction"],
                        qc[i]["uncertain_ratio"], error_type(float(pi[i]["pred_fraction"]), float(pi[i]["gt_fraction"]))])
    with open(args.out_dir / "diagnostico.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[ok] Mosaicos: {n1} casos (todas) y {n2} (melanoma) en {args.out_dir}")
    print("     Contorno ROJO = S | contorno VERDE = referencia de Tschandl")


if __name__ == "__main__":
    main()
