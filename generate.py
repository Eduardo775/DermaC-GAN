#!/usr/bin/env python3
"""
Generación de imágenes sintéticas con el generador EMA de DermaSPADE-ADA.

Para cada máscara m de la lista y cada repetición k se genera G_ema(m, c, z_k).
La clase c se fija con --class (p. ej., mel para el conjunto sintético 𝒮 del
clasificador) o se toma de los metadatos de cada imagen (--class from-metadata).
Cada imagen tiene su propia semilla (seed + índice global), de modo que el
resultado no depende del tamaño de lote ni del dispositivo de forma apreciable.

Salidas en --out-dir:
  images/<id>_<clase>_<k>.png   imagen sintética RGB 256 x 256
  masks/<id>_<clase>_<k>.png    máscara usada (0/255), para la evaluación de nivel 2 con E
  manifest.csv                  archivo, ID de la máscara de origen, clase, k, semilla, transformación
  generation.json               configuración y huella SHA-256 del checkpoint

Ejemplos:
  # 3,923 melanomas sintéticos a partir de las 750 máscaras de la etapa 2 (~5.2 por máscara)
  python generate.py --checkpoint runs_gan/B3/best_kid.pt \
      --ids data/HAM10000/curation/stage2_train_ids.txt --class mel \
      --n-per-mask 6 --total 3923 --mask-aug --out-dir synth/B3_mel
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dsa.data import CLASS_INDEX, CLASSES, SEMANTIC_NC, make_label_map, read_ids, read_metadata_dx
from dsa.models import Generator
from dsa.utils import resolve_device


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--ids", type=Path, required=True, help="Lista de IDs de máscaras (una por línea)")
    p.add_argument("--masks-dir", type=Path, default=Path("data/HAM10000/masks_S/masks"))
    p.add_argument("--class", dest="cls", default="mel", help=f"{', '.join(CLASSES)} o from-metadata")
    p.add_argument("--metadata", type=Path, default=Path("data/HAM10000/HAM10000_metadata.csv"))
    p.add_argument("--n-per-mask", type=int, default=1)
    p.add_argument("--total", type=int, default=0, help="Detenerse al llegar a N imágenes (0 = sin límite)")
    p.add_argument("--limit", type=int, default=0, help="Usar solo las primeras N máscaras (0 = todas)")
    p.add_argument("--mask-aug", action="store_true",
                   help="Reflejo/rotación de 90° aleatorios de la máscara en cada repetición (k > 0)")
    p.add_argument("--weights", choices=["G_ema", "G"], default="G_ema")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    device = resolve_device(a.device)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    G = Generator(SEMANTIC_NC, int(cfg.get("z_dim", 64)), int(cfg.get("ch_g", 64)))
    G.load_state_dict(ck[a.weights])
    G.to(device).eval()  # BN con las estadísticas recalculadas al guardar el checkpoint

    ids = read_ids(a.ids)
    if a.limit:
        ids = ids[: a.limit]
    if a.cls == "from-metadata":
        dx = read_metadata_dx(a.metadata)
        cls_of = {i: CLASS_INDEX[dx[i]] for i in ids}
    else:
        if a.cls not in CLASS_INDEX:
            raise ValueError(f"Clase desconocida: {a.cls}. Opciones: {CLASSES} o from-metadata")
        cls_of = {i: CLASS_INDEX[a.cls] for i in ids}

    jobs = [(sid, k) for k in range(a.n_per_mask) for sid in ids]  # primero una pasada por todas las máscaras
    if a.total:
        if a.total > len(jobs):
            raise ValueError(f"--total {a.total} > máscaras × n-per-mask = {len(jobs)}")
        jobs = jobs[: a.total]

    img_dir, msk_dir = a.out_dir / "images", a.out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(jobs), a.batch_size):
        batch = jobs[start:start + a.batch_size]
        masks, zs, metas = [], [], []
        for j, (sid, k) in enumerate(batch):
            gidx = start + j
            seed = a.seed + gidx
            m = cv2.imread(str(a.masks_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(a.masks_dir / f"{sid}.png")
            m = (m > 127).astype(np.float32)
            tf = "none"
            if a.mask_aug and k > 0:
                rng = np.random.default_rng(seed)
                flip, rot = bool(rng.integers(0, 2)), int(rng.integers(0, 4))
                if flip:
                    m = m[:, ::-1]
                m = np.rot90(m, rot)
                tf = f"flip{int(flip)}_rot{rot * 90}"
            masks.append(torch.from_numpy(np.ascontiguousarray(m))[None])
            zs.append(torch.randn(G.z_dim, generator=torch.Generator().manual_seed(seed)))
            metas.append((sid, k, seed, tf))
        mask = torch.stack(masks).to(device)
        cls = torch.tensor([cls_of[s] for s, *_ in metas], device=device)
        with torch.no_grad():
            fake = G(make_label_map(mask, cls), torch.stack(zs).to(device)).float().cpu()
        imgs = ((fake.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        for img, m, c, (sid, k, seed, tf) in zip(imgs, mask.cpu().numpy(), cls.tolist(), metas):
            name = f"{sid}_{CLASSES[c]}_{k}.png"
            cv2.imwrite(str(img_dir / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(msk_dir / name), (m[0] * 255).astype(np.uint8))
            rows.append({"file": name, "mask_id": sid, "class": CLASSES[c], "k": k, "seed": seed, "mask_transform": tf})
        print(f"\r{len(rows)}/{len(jobs)} imágenes", end="", flush=True)
    print()
    with open(a.out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    info = {k: str(v) for k, v in vars(a).items()}
    info.update(checkpoint_sha256=sha256(a.checkpoint), checkpoint_iter=ck.get("iter"), checkpoint_stage=ck.get("stage"),
                n_images=len(rows), n_masks=len(ids))
    with open(a.out_dir / "generation.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"[ok] {len(rows)} imágenes en {img_dir}")


if __name__ == "__main__":
    main()
