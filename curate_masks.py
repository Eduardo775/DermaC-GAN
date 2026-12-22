#!/usr/bin/env python3
"""
Curaduría de las máscaras de HAM10000 para el entrenamiento del GAN (corrida A3).

Política (seleccionada con qc_diagnostico.py contra la referencia de Tschandl):
  * Etapa 1 (todas las clases, partición train): se EXCLUYEN automáticamente
    las máscaras marcadas con el umbral de incertidumbre de etapa 1 (0.30) o
    por cualquier bandera estructural (vacía, completa, fragmentada, borde).
  * Etapa 2 (melanomas, partición train): las máscaras marcadas con el umbral
    de etapa 2 (0.20) o por banderas estructurales se REVISAN A MANO.
    Los melanomas también usan esta decisión manual en la etapa 1.
  Las particiones val y test no se curan: no entran al entrenamiento del GAN.

Paso 1 — preparar la revisión manual:
  python curate_masks.py prepare \
      --qc data/HAM10000/masks_S/qc.csv \
      --splits splits/ham10000_lesion_seed0.csv \
      --data-dir data/HAM10000/processed/with_masks \
      --s-masks data/HAM10000/masks_S/masks \
      --out-dir data/HAM10000/curation

  Genera review_sheets/hoja_XX.png (cada caso: imagen sin marcas | imagen con
  el contorno de S en rojo) y review_melanoma.csv con la columna "decision"
  en "ok". Cambiar a "rechazar" las máscaras que no delimiten bien la lesión.

Paso 2 — cerrar la curaduría tras la revisión:
  python curate_masks.py finalize --out-dir data/HAM10000/curation

  Genera stage1_train_ids.txt, stage2_train_ids.txt y curation_summary.json.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

STRUCTURAL = ["flag_empty", "flag_full", "flag_fragmented", "flag_border"]
REJECT_WORDS = {"rechazar", "rechazada", "rechazado", "r", "x", "no", "reject"}


def load_inputs(qc_path: Path, splits_path: Path):
    qc = {r["id"]: r for r in csv.DictReader(open(qc_path, encoding="utf-8"))}
    sp = {r["image_id"]: r for r in csv.DictReader(open(splits_path, encoding="utf-8"))}
    missing = sorted(set(sp) - set(qc))
    if missing:
        raise SystemExit(f"{len(missing)} imágenes de la partición no tienen máscara en qc.csv (p. ej. {missing[:3]})")
    return qc, sp


def is_flagged(row, uncertain_thr: float) -> bool:
    return any(int(row[f]) for f in STRUCTURAL) or float(row["uncertain_ratio"]) > uncertain_thr


def review_tile(img, mask, idx, sid):
    contour = img.copy()
    cs, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(contour, cs, -1, (0, 0, 255), 2)
    tile = np.hstack([img, contour])
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(tile, f"#{idx}  {sid}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (60, 60, 60), 2)
    return tile


def prepare(args):
    qc, sp = load_inputs(args.qc, args.splits)
    train = [i for i in sorted(sp) if sp[i]["split"] == "train"]
    mel_train = [i for i in train if sp[i]["dx"] == "mel"]
    to_review = [i for i in mel_train if is_flagged(qc[i], args.stage2_uncertain)]

    review_csv = args.out_dir / "review_melanoma.csv"
    if review_csv.exists() and not args.overwrite:
        raise SystemExit(f"{review_csv} ya existe (puede contener tu revisión). Usa --overwrite para regenerarlo.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sheets = args.out_dir / "review_sheets"
    sheets.mkdir(exist_ok=True)
    for old in sheets.glob("hoja_*.png"):
        old.unlink()

    per_page, cols = 12, 3
    for page_start in range(0, len(to_review), per_page):
        tiles = []
        for k, sid in enumerate(to_review[page_start:page_start + per_page], start=page_start + 1):
            img = cv2.imread(str(args.data_dir / "images" / f"{sid}.png"))
            m = cv2.imread(str(args.s_masks / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None or m is None:
                raise SystemExit(f"No se encontró la imagen o la máscara de {sid}")
            tiles.append(review_tile(img, m, k, sid))
        h, w = tiles[0].shape[:2]
        while len(tiles) % cols:
            tiles.append(np.zeros((h, w, 3), np.uint8))
        page = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(sheets / f"hoja_{page_start // per_page + 1:02d}.png"), page)

    with open(review_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "id", "uncertain_ratio", "banderas_estructurales", "decision"])
        for k, sid in enumerate(to_review, start=1):
            flags = ";".join(f for f in STRUCTURAL if int(qc[sid][f]))
            w.writerow([k, sid, qc[sid]["uncertain_ratio"], flags, "ok"])

    config = {"qc": str(args.qc), "splits": str(args.splits),
              "stage1_uncertain": args.stage1_uncertain, "stage2_uncertain": args.stage2_uncertain,
              "structural_flags": STRUCTURAL}
    with open(args.out_dir / "curation_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"[ok] Melanomas de entrenamiento: {len(mel_train)} | a revisar: {len(to_review)} "
          f"({100 * len(to_review) / max(len(mel_train), 1):.1f} %)")
    print(f"     Hojas de revisión en {sheets} ({-(-len(to_review) // per_page)} hojas, 12 casos por hoja)")
    print(f"     Marca 'rechazar' en la columna decision de {review_csv} y luego ejecuta 'finalize'.")


def finalize(args):
    cfg = json.load(open(args.out_dir / "curation_config.json", encoding="utf-8"))
    qc, sp = load_inputs(Path(cfg["qc"]), Path(cfg["splits"]))
    decisions = {}
    # Numbers/Excel en español pueden guardar el CSV con ';' como separador.
    with open(args.out_dir / "review_melanoma.csv", newline="", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    for r in csv.DictReader(text.splitlines(), dialect=dialect):
        d = r["decision"].strip().lower()
        if d not in REJECT_WORDS and d != "ok":
            raise SystemExit(f"Decisión no reconocida para {r['id']}: '{r['decision']}' (usa ok o rechazar)")
        decisions[r["id"]] = "rechazar" if d in REJECT_WORDS else "ok"

    train = [i for i in sorted(sp) if sp[i]["split"] == "train"]
    rejected_mel = {i for i, d in decisions.items() if d == "rechazar"}
    stage2 = [i for i in train if sp[i]["dx"] == "mel" and i not in rejected_mel]
    stage1, auto_excluded = [], []
    for i in train:
        if sp[i]["dx"] == "mel":
            if i not in rejected_mel:
                stage1.append(i)
        elif is_flagged(qc[i], cfg["stage1_uncertain"]):
            auto_excluded.append(i)
        else:
            stage1.append(i)

    for name, ids in [("stage1_train_ids.txt", stage1), ("stage2_train_ids.txt", stage2),
                      ("excluded_auto_stage1.txt", auto_excluded),
                      ("excluded_manual_melanoma.txt", sorted(rejected_mel))]:
        (args.out_dir / name).write_text("\n".join(ids) + "\n", encoding="utf-8")

    n_mel = sum(sp[i]["dx"] == "mel" for i in train)
    summary = {
        **cfg,
        "train_images": len(train),
        "stage1": {"kept": len(stage1), "auto_excluded_non_melanoma": len(auto_excluded),
                   "manual_excluded_melanoma": len(rejected_mel)},
        "stage2": {"train_melanomas": n_mel, "reviewed": len(decisions),
                   "rejected": len(rejected_mel), "kept": len(stage2)},
    }
    with open(args.out_dir / "curation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[ok] Etapa 1: {len(stage1)} de {len(train)} imágenes de entrenamiento "
          f"(excluidas: {len(auto_excluded)} automáticas + {len(rejected_mel)} melanomas rechazados)")
    print(f"     Etapa 2: {len(stage2)} de {n_mel} melanomas de entrenamiento "
          f"(revisados: {len(decisions)}, rechazados: {len(rejected_mel)})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--qc", type=Path, required=True)
    a.add_argument("--splits", type=Path, required=True)
    a.add_argument("--data-dir", type=Path, required=True)
    a.add_argument("--s-masks", type=Path, required=True)
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--stage1-uncertain", type=float, default=0.30)
    a.add_argument("--stage2-uncertain", type=float, default=0.20)
    a.add_argument("--overwrite", action="store_true")
    b = sub.add_parser("finalize")
    b.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    prepare(args) if args.cmd == "prepare" else finalize(args)


if __name__ == "__main__":
    main()
