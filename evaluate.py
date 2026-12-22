#!/usr/bin/env python3
"""
Paso 4. Evalúa un checkpoint: IoU y Dice de la lesión por imagen, con media e
intervalo de confianza del 95 % por bootstrap.

Ejemplos:
  # Validación interna de ISIC 2018
  python evaluate.py --checkpoint runs/S_resunetpp_seed1/best.pt \
      --data-dir data/processed/isic2018_train \
      --splits splits/isic2018_S_seed1.csv --split val \
      --out-dir results/S_isic_val

  # Prueba de confiabilidad fuera de ISIC (PH2, todas las imágenes)
  python evaluate.py --checkpoint runs/S_resunetpp_seed1/best.pt \
      --data-dir data/processed/ph2 --out-dir results/S_ph2 --save-masks
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from seg.checkpoint import load_model
from seg.common import bootstrap_ci, read_csv_rows, read_ids, resolve_device, save_json, write_csv_rows
from seg.data import SegmentationDataset
from seg.losses_metrics import per_image_iou_dice


def select_ids(args):
    if args.ids_file:
        return read_ids(args.ids_file)
    if args.splits:
        return [r["id"] for r in read_csv_rows(args.splits) if r["split"] == args.split]
    rows = read_csv_rows(args.data_dir / "index.csv")
    return [r["id"] for r in rows if r["status"] == "ok" and r["has_mask"] == "1"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--splits", type=Path, help="CSV de particiones (opcional)")
    p.add_argument("--split", default="val", help="Partición a evaluar si se usa --splits")
    p.add_argument("--ids-file", type=Path, help="Lista explícita de IDs (opcional)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--save-masks", action="store_true", help="Guardar las máscaras predichas (PNG 0/255)")
    args = p.parse_args()

    device = resolve_device(args.device)
    model, meta = load_model(args.checkpoint, device)
    norm = meta["normalization"]
    ids = select_ids(args)
    if not ids:
        raise SystemExit("No hay imágenes para evaluar con los criterios indicados.")

    ds = SegmentationDataset(args.data_dir, ids, norm["mean"], norm["std"], train=False, with_masks=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    if args.save_masks:
        (args.out_dir / "pred_masks").mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for x, y, batch_ids in loader:
            logits = model(x.to(device))
            iou, dice = per_image_iou_dice(logits, y.to(device))
            probs = torch.sigmoid(logits.float()).cpu()
            for i, sid in enumerate(batch_ids):
                pred = (probs[i, 0] > 0.5).numpy()
                rows.append({
                    "id": sid,
                    "iou": round(float(iou[i]), 6),
                    "dice": round(float(dice[i]), 6),
                    "gt_fraction": round(float(y[i].mean()), 6),
                    "pred_fraction": round(float(pred.mean()), 6),
                })
                if args.save_masks:
                    cv2.imwrite(str(args.out_dir / "pred_masks" / f"{sid}.png"), pred.astype(np.uint8) * 255)

    write_csv_rows(args.out_dir / "per_image.csv", rows, ["id", "iou", "dice", "gt_fraction", "pred_fraction"])
    summary = {
        "checkpoint": str(args.checkpoint),
        "arch": meta["arch"],
        "data_dir": str(args.data_dir),
        "n_images": len(rows),
        "threshold": 0.5,
        "miou": bootstrap_ci([r["iou"] for r in rows]),
        "mdice": bootstrap_ci([r["dice"] for r in rows]),
    }
    save_json(args.out_dir / "summary.json", summary)
    m, d = summary["miou"], summary["mdice"]
    print(f"[ok] n={len(rows)} | mIoU {m['mean']:.4f} [IC95 {m['ci_low']:.4f}, {m['ci_high']:.4f}] "
          f"| mDice {d['mean']:.4f} [IC95 {d['ci_low']:.4f}, {d['ci_high']:.4f}]")


if __name__ == "__main__":
    main()
