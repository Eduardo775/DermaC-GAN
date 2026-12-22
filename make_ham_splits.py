#!/usr/bin/env python3
"""
Partición de HAM10000 por lesión (plan: 70/15/15 por lesion_id).

Todas las imágenes de una misma lesión quedan en la misma partición, para que
ninguna lesión aparezca a la vez en entrenamiento y en validación/prueba. La
partición se estratifica por diagnóstico (dx) a nivel de lesión, de modo que
cada clase conserve la proporción 70/15/15.

  python make_ham_splits.py --metadata data/HAM10000/HAM10000_metadata.csv \
      --seed 0 --out splits/ham10000_lesion_seed0.csv

Salida: CSV con columnas image_id, lesion_id, dx, split (train / val / test)
y un resumen por clase en la terminal y en <out>.summary.json.
IMPORTANTE: generar una sola vez y no volver a generar; todo el GAN y la
fase D dependen de esta partición.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def read_metadata(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        dialect = csv.Sniffer().sniff(f.read(4096), delimiters=",\t")
        f.seek(0)
        rows = []
        for r in csv.DictReader(f, dialect=dialect):
            rows.append({k: r[k].strip('"') for k in ("image_id", "lesion_id", "dx")})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    rows = read_metadata(args.metadata)
    lesion_dx, lesion_imgs = {}, defaultdict(list)
    for r in rows:
        if r["lesion_id"] in lesion_dx and lesion_dx[r["lesion_id"]] != r["dx"]:
            raise SystemExit(f"La lesión {r['lesion_id']} tiene más de un diagnóstico")
        lesion_dx[r["lesion_id"]] = r["dx"]
        lesion_imgs[r["lesion_id"]].append(r)

    by_dx = defaultdict(list)
    for lid, dx in lesion_dx.items():
        by_dx[dx].append(lid)

    rng = random.Random(args.seed)
    split_of = {}
    for dx in sorted(by_dx):
        lids = sorted(by_dx[dx])
        rng.shuffle(lids)
        n = len(lids)
        n_train = round(args.train_frac * n)
        n_val = round(args.val_frac * n)
        for i, lid in enumerate(lids):
            split_of[lid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    out_rows = sorted(({"image_id": r["image_id"], "lesion_id": r["lesion_id"], "dx": r["dx"],
                        "split": split_of[r["lesion_id"]]} for r in rows), key=lambda r: r["image_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "lesion_id", "dx", "split"])
        w.writeheader()
        w.writerows(out_rows)

    # Resumen por clase (imágenes y lesiones)
    summary = {"seed": args.seed, "fractions": [args.train_frac, args.val_frac, 1 - args.train_frac - args.val_frac],
               "images": {}, "lesions": {}}
    print(f"{'dx':6s} | {'imágenes train/val/test':>26s} | {'lesiones train/val/test':>26s}")
    for dx in sorted(by_dx) + ["TOTAL"]:
        sel = out_rows if dx == "TOTAL" else [r for r in out_rows if r["dx"] == dx]
        imgs = {s: sum(r["split"] == s for r in sel) for s in ("train", "val", "test")}
        lids = {s: len({r["lesion_id"] for r in sel if r["split"] == s}) for s in ("train", "val", "test")}
        summary["images"][dx], summary["lesions"][dx] = imgs, lids
        print(f"{dx:6s} | {imgs['train']:8d} {imgs['val']:7d} {imgs['test']:7d}   | "
              f"{lids['train']:8d} {lids['val']:7d} {lids['test']:7d}")
    # Verificación: ninguna lesión en dos particiones
    seen = defaultdict(set)
    for r in out_rows:
        seen[r["lesion_id"]].add(r["split"])
    assert all(len(s) == 1 for s in seen.values()), "Fuga: una lesión quedó en dos particiones"
    with open(args.out.with_suffix(".summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[ok] {len(out_rows)} imágenes, {len(lesion_dx)} lesiones -> {args.out} (sin lesiones compartidas)")


if __name__ == "__main__":
    main()
