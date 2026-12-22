#!/usr/bin/env python3
"""
Paso 5 (corrida A3). Genera las máscaras m de HAM10000 con el segmentador S
congelado, una sola vez, y produce un reporte de control de calidad.

  python predict_masks.py --checkpoint runs/S_resunetpp_seed1/best.pt \
      --data-dir data/processed/ham10000 --out-dir data/masks/ham10000_S

Salida:
  <out-dir>/masks/<id>.png        máscara binaria 256 x 256 (0/255), umbral 0.5
  <out-dir>/probs/<id>.png        (opcional, --save-probs) probabilidad x 255
  <out-dir>/qc.csv                métricas y banderas de calidad por imagen
  <out-dir>/review_sample.txt     IDs marcados + muestra aleatoria para revisión visual
  <out-dir>/qc_summary.json

Las máscaras marcadas NO se eliminan automáticamente: se revisan visualmente y
los IDs descartados se registran en un archivo (p. ej. excluded_masks.txt).
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from seg.checkpoint import load_model
from seg.common import read_csv_rows, read_ids, resolve_device, save_json, write_csv_rows
from seg.data import SegmentationDataset
from seg.qc import QC_FIELDS, keep_largest_component, qc_flags, qc_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path, help="Conjunto preprocesado (sin máscaras)")
    p.add_argument("--ids-file", type=Path, help="Subconjunto de IDs (opcional; por defecto todo index.csv)")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--save-probs", action="store_true")
    p.add_argument("--keep-largest-component", action="store_true",
                   help="Conservar solo la componente más grande (no está en el plan; desactivado)")
    # Umbrales de las banderas de control de calidad
    p.add_argument("--min-area", type=float, default=0.005)
    p.add_argument("--max-area", type=float, default=0.90)
    p.add_argument("--max-components", type=int, default=3)
    p.add_argument("--min-largest-share", type=float, default=0.80)
    p.add_argument("--max-border", type=float, default=0.50)
    p.add_argument("--max-uncertain", type=float, default=0.30)
    p.add_argument("--review-sample", type=int, default=100, help="Imágenes aleatorias adicionales a revisar")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = resolve_device(args.device)
    model, meta = load_model(args.checkpoint, device)
    norm = meta["normalization"]
    if args.ids_file:
        ids = read_ids(args.ids_file)
    else:
        ids = [r["id"] for r in read_csv_rows(args.data_dir / "index.csv") if r["status"] == "ok"]

    ds = SegmentationDataset(args.data_dir, ids, norm["mean"], norm["std"], train=False, with_masks=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    (args.out_dir / "masks").mkdir(parents=True, exist_ok=True)
    if args.save_probs:
        (args.out_dir / "probs").mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for x, _, batch_ids in loader:
            probs = torch.sigmoid(model(x.to(device)).float()).cpu().numpy()[:, 0]
            for prob, sid in zip(probs, batch_ids):
                metrics = qc_metrics(prob)
                flags = qc_flags(metrics, args.min_area, args.max_area, args.max_components,
                                 args.min_largest_share, args.max_border, args.max_uncertain)
                mask = (prob > 0.5).astype(np.uint8)
                if args.keep_largest_component:
                    mask = keep_largest_component(mask)
                cv2.imwrite(str(args.out_dir / "masks" / f"{sid}.png"), mask * 255)
                if args.save_probs:
                    cv2.imwrite(str(args.out_dir / "probs" / f"{sid}.png"), np.round(prob * 255).astype(np.uint8))
                rows.append({"id": sid, **{k: round(v, 6) if isinstance(v, float) else v
                                           for k, v in {**metrics, **flags}.items()}})

    write_csv_rows(args.out_dir / "qc.csv", rows, ["id"] + QC_FIELDS)

    flagged = [r["id"] for r in rows if r["needs_review"]]
    rng = random.Random(args.seed)
    unflagged = [r["id"] for r in rows if not r["needs_review"]]
    sample = rng.sample(unflagged, min(args.review_sample, len(unflagged)))
    with open(args.out_dir / "review_sample.txt", "w", encoding="utf-8") as f:
        f.write("# Marcadas por el control de calidad\n")
        f.write("\n".join(flagged) + "\n")
        f.write("# Muestra aleatoria sin marcas (control)\n")
        f.write("\n".join(sample) + "\n")

    summary = {
        "checkpoint": str(args.checkpoint),
        "n_images": len(rows),
        "threshold": 0.5,
        "keep_largest_component": args.keep_largest_component,
        "n_needs_review": len(flagged),
        **{k: int(sum(r[k] for r in rows)) for k in QC_FIELDS if k.startswith("flag_")},
        "thresholds": {k: getattr(args, k) for k in ["min_area", "max_area", "max_components",
                                                     "min_largest_share", "max_border", "max_uncertain"]},
    }
    save_json(args.out_dir / "qc_summary.json", summary)
    print(f"[ok] {len(rows)} máscaras en {args.out_dir / 'masks'} | marcadas para revisión: {len(flagged)}")


if __name__ == "__main__":
    main()
