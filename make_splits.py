#!/usr/bin/env python3
"""
Paso 2. Crea una partición entrenamiento / validación de ISIC 2018 Task 1.

El plan exige que el segmentador S (corrida A1) y el evaluador E (corrida A2)
se entrenen con PARTICIONES DISTINTAS. Usa una semilla diferente para cada uno:

  python make_splits.py --index data/processed/isic2018_train/index.csv \
      --seed 1 --out splits/isic2018_S_seed1.csv          # para S
  python make_splits.py --index data/processed/isic2018_train/index.csv \
      --seed 2 --out splits/isic2018_E_seed2.csv          # para E

Solo se incluyen imágenes con máscara válida (status = ok).
El conjunto oficial de validación/prueba de ISIC 2018 puede preprocesarse por
separado y usarse como prueba interna con evaluate.py.
"""
import argparse
import random
from pathlib import Path

from seg.common import read_csv_rows, save_json, write_csv_rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True, type=Path, help="index.csv generado por preprocess.py")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    rows = read_csv_rows(args.index)
    ids = sorted(r["id"] for r in rows if r["status"] == "ok" and r["has_mask"] == "1")
    if len(ids) < 10:
        raise SystemExit(f"Muy pocas imágenes válidas ({len(ids)}).")

    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_frac)))
    val, train = sorted(ids[:n_val]), sorted(ids[n_val:])

    out_rows = [{"id": i, "split": "train"} for i in train] + [{"id": i, "split": "val"} for i in val]
    write_csv_rows(args.out, out_rows, ["id", "split"])
    save_json(args.out.with_suffix(".json"), {
        "index": str(args.index), "seed": args.seed, "val_frac": args.val_frac,
        "n_train": len(train), "n_val": len(val),
    })
    print(f"[ok] train={len(train)} val={len(val)} -> {args.out}")


if __name__ == "__main__":
    main()
