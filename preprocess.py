#!/usr/bin/env python3
"""
Paso 1. Preprocesa un conjunto a 256 x 256 y genera un índice (index.csv).

Ejemplos:
  # ISIC 2018 Task 1 (entrenamiento de S y E)
  python preprocess.py --dataset isic2018 \
      --images-dir data/raw/ISIC2018_Task1-2_Training_Input \
      --masks-dir  data/raw/ISIC2018_Task1_Training_GroundTruth \
      --out-dir    data/processed/isic2018_train

  # PH2 (solo evaluación)
  python preprocess.py --dataset ph2 --root "data/raw/PH2Dataset" --out-dir data/processed/ph2

  # HAM10000 (sin máscaras; para la corrida A3)
  python preprocess.py --dataset ham10000 \
      --images-dir data/raw/HAM10000_images_part_1 data/raw/HAM10000_images_part_2 \
      --out-dir data/processed/ham10000

Salida: <out-dir>/images/<id>.png, <out-dir>/masks/<id>.png (si hay máscaras),
<out-dir>/index.csv y <out-dir>/preprocess_config.json.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from seg.common import IMAGE_SIZE, read_ids, save_json, write_csv_rows
from seg.preprocessing import list_derm7pt, list_generic, list_images_only, list_isic2018, list_ph2, process_item


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["isic2018", "ph2", "ham10000", "derm7pt", "generic"])
    p.add_argument("--images-dir", nargs="+", type=Path, help="Directorio(s) de imágenes")
    p.add_argument("--masks-dir", type=Path, help="Directorio de máscaras (isic2018 / generic)")
    p.add_argument("--mask-suffix", default="_mask.png", help="Sufijo de máscara para 'generic'")
    p.add_argument("--root", type=Path, help="Raíz de PH2 o de Derm7pt")
    p.add_argument("--crop", type=int, default=25, help="Borde a recortar en Derm7pt (píxeles)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--size", type=int, default=IMAGE_SIZE)
    p.add_argument("--hair-removal", action="store_true",
                   help="Eliminación de vello (pendiente de decisión; desactivada por defecto)")
    p.add_argument("--exclude-ids", type=Path,
                   help="Archivo con IDs a excluir (p. ej., duplicados detectados con pHash)")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    if args.size % 8:
        sys.exit("--size debe ser múltiplo de 8 (requisito de ResUNet++)")

    if args.dataset == "isic2018":
        if not args.images_dir or len(args.images_dir) != 1:
            sys.exit("isic2018 requiere un único --images-dir")
        items, missing = list_isic2018(args.images_dir[0], args.masks_dir)
    elif args.dataset == "ph2":
        if not args.root:
            sys.exit("ph2 requiere --root")
        items, missing = list_ph2(args.root)
    elif args.dataset == "derm7pt":
        if not args.root:
            sys.exit("derm7pt requiere --root")
        items, missing = list_derm7pt(args.root, args.crop)
    elif args.dataset == "ham10000":
        if not args.images_dir:
            sys.exit("ham10000 requiere --images-dir")
        items, missing = list_images_only(args.images_dir)
    else:
        if not args.images_dir or len(args.images_dir) != 1 or not args.masks_dir:
            sys.exit("generic requiere un único --images-dir y --masks-dir")
        items, missing = list_generic(args.images_dir[0], args.masks_dir, args.mask_suffix)

    if missing:
        print(f"[aviso] {len(missing)} imágenes sin máscara fueron omitidas (p. ej. {missing[:3]})")

    n_excluded = 0
    if args.exclude_ids:
        excluded = set(read_ids(args.exclude_ids))
        before = len(items)
        items = [it for it in items if it["id"] not in excluded]
        n_excluded = before - len(items)
        print(f"[info] excluidas por lista: {n_excluded}")

    if not items:
        sys.exit("No se encontraron imágenes. Revisa las rutas.")

    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)
    if any(it["mask_path"] for it in items):
        (args.out_dir / "masks").mkdir(parents=True, exist_ok=True)

    worker = partial(process_item, out_dir=str(args.out_dir), size=args.size, hair_removal=args.hair_removal)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(worker, items, chunksize=16))

    fields = ["id", "source_image", "orig_height", "orig_width", "has_mask",
              "mask_fraction", "hair_removal", "status"]
    rows = [{k: r.get(k, "") for k in fields} for r in rows]
    write_csv_rows(args.out_dir / "index.csv", rows, fields)
    if args.dataset == "derm7pt":
        labels = [{k: it[k] for k in ("id", "diagnosis", "melanoma", "official_split")} | {"source_image": it["image_path"]}
                  for it in items]
        write_csv_rows(args.out_dir / "labels.csv", labels, ["id", "diagnosis", "melanoma", "official_split", "source_image"])
        print(f"[info] Derm7pt: {sum(it['melanoma'] for it in items)} melanomas de {len(items)} casos -> labels.csv")

    n_ok = sum(r["status"] == "ok" for r in rows)
    problems = [r for r in rows if r["status"] != "ok"]
    save_json(args.out_dir / "preprocess_config.json", {
        "dataset": args.dataset,
        "size": args.size,
        "hair_removal": args.hair_removal,
        "border_crop": args.crop if args.dataset == "derm7pt" else 0,
        "resize": "directo a size x size (INTER_AREA); sin conservar relación de aspecto",
        "color_on_disk": "PNG estándar (se lee en RGB en el Dataset)",
        "n_items": len(rows),
        "n_ok": n_ok,
        "n_problems": len(problems),
        "n_missing_masks": len(missing),
        "n_excluded": n_excluded,
    })
    print(f"[ok] {n_ok}/{len(rows)} procesadas en {args.out_dir}")
    for r in problems[:10]:
        print(f"[revisar] {r['id']}: {r['status']}")


if __name__ == "__main__":
    main()
