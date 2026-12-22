#!/usr/bin/env python3
"""
Mosaicos de los generadores seleccionados (best_kid.pt) de la fase B, con las tres semillas de cada configuración.

  --etapa 1   filas: máscara, real, B1 s0-s2, B2 s0-s2. Columnas: lesiones de la partición de validación
              (las mismas máscaras con que se evaluó la etapa 1 en la fase C), de varias clases.
  --etapa 2   filas: máscara, real, B3, B4 y B5 x 3 semillas. Columnas: melanomas del conjunto de la etapa 2
              (las 750 máscaras con que se evaluó la etapa 2 en la fase C).

Todas las filas usan las mismas máscaras y el mismo ruido z, de modo que las diferencias entre filas se deben solo a la
configuración y a la semilla. Las etiquetas de fila van en vertical para ahorrar espacio.

Ejecutar en la carpeta del proyecto (dermaspade_ada), con el entorno activo:
  python mosaicos_faseB.py --etapa 1 --out figuras\\mosaico_etapa1
  python mosaicos_faseB.py --etapa 2 --out figuras\\mosaico_etapa2
  python mosaicos_faseB.py --etapa 2 --ids ISIC_0000001 ISIC_0000002 ... --out figuras\\mosaico_etapa2
Opciones útiles: --n (columnas), --sel-seed (otra selección aleatoria de lesiones), --z-seed (otro ruido).
Salida: <out>.png (300 ppp) y <out>.pdf
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dsa.data import CLASS_INDEX, CLASSES, SEMANTIC_NC, make_label_map, read_ids, read_metadata_dx
from dsa.models import Generator

CONFIGS = {1: ["B1", "B2"], 2: ["B3", "B4", "B5"]}
# Misma paleta que los mosaicos del entrenamiento (índice 0 = fondo, 1 + k = clase k)
PALETTE = np.array([[40, 40, 40], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                    [245, 130, 48], [145, 30, 180], [70, 240, 240]], dtype=np.uint8)
# Clases por columna en la etapa 1 (se toman de la partición de validación)
CLASES_E1 = [("nv", 2), ("mel", 2), ("bkl", 1), ("bcc", 1), ("akiec", 1), ("vasc", 1)]


def elegir_ids(a):
    if a.ids:
        return a.ids
    rng = random.Random(a.sel_seed)
    if a.etapa == 1:
        with open(a.splits, newline="", encoding="utf-8") as f:
            val = [r for r in csv.DictReader(f) if r["split"] == "val"]
        ids = []
        for dx, n in CLASES_E1:
            ids += rng.sample(sorted(r["image_id"] for r in val if r["dx"] == dx), n)
        return ids[: a.n]
    pool = read_ids(a.stage2_ids)
    return rng.sample(sorted(pool), a.n)


def cargar_G(run_dir, nombre, device):
    ck = torch.load(run_dir / nombre, map_location="cpu", weights_only=True)
    cfg = ck.get("config") or json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    G = Generator(SEMANTIC_NC, int(cfg.get("z_dim", 64)), int(cfg.get("ch_g", 64)))
    G.load_state_dict(ck["G_ema"])
    return G.to(device).eval(), ck.get("iter")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--etapa", type=int, choices=[1, 2], required=True)
    p.add_argument("--runs-dir", type=Path, default=Path("runs_gan"))
    p.add_argument("--checkpoint-name", default="best_kid.pt")
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--sel-seed", type=int, default=1)
    p.add_argument("--z-seed", type=int, default=7)
    p.add_argument("--splits", type=Path, default=Path("splits/ham10000_lesion_seed0.csv"))
    p.add_argument("--stage2-ids", type=Path, default=Path("data/HAM10000/curation/stage2_train_ids.txt"))
    p.add_argument("--images-dir", type=Path, default=Path("data/HAM10000/processed/with_masks/images"))
    p.add_argument("--masks-dir", type=Path, default=Path("data/HAM10000/masks_S/masks"))
    p.add_argument("--metadata", type=Path, default=Path("data/HAM10000/HAM10000_metadata.csv"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    ids = elegir_ids(a)
    dx = read_metadata_dx(a.metadata)
    cls = torch.tensor([CLASS_INDEX[dx[i]] for i in ids])
    reals, masks = [], []
    for sid in ids:
        img = cv2.imread(str(a.images_dir / f"{sid}.png"), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(a.masks_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            raise FileNotFoundError(f"Falta la imagen o la máscara de {sid}")
        reals.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        masks.append(torch.from_numpy((msk > 127).astype(np.float32))[None])
    label = make_label_map(torch.stack(masks), cls)

    rows = [("máscara", PALETTE[label.argmax(1).numpy()], None), ("real", np.stack(reals), None)]
    z = None
    for c in CONFIGS[a.etapa]:
        for s in range(3):
            run = a.runs_dir / f"{c}_s{s}"
            G, it = cargar_G(run, a.checkpoint_name, a.device)
            if z is None:
                z = torch.randn(len(ids), G.z_dim, generator=torch.Generator().manual_seed(a.z_seed))
            with torch.no_grad():
                fake = G(label.to(a.device), z.to(a.device)).float().cpu()
            ims = ((fake.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
            rows.append((f"{c} · s{s}", ims, c))
            print(f"[ok] {c}_s{s} (iteración {it})")

    # lienzo: espacio pequeño entre filas y mayor entre configuraciones
    t, gap, big = a.tile, 4, 14
    seps, prev = [], "inicio"
    for k, (_, _, grp) in enumerate(rows):
        seps.append(0 if k == 0 else (big if grp != prev else gap))
        prev = grp
    H = len(rows) * t + sum(seps)
    W = len(ids) * t + (len(ids) - 1) * gap
    canvas = np.full((H, W, 3), 255, np.uint8)
    ys, y = [], 0
    for (lab, ims, _), s in zip(rows, seps):
        y += s
        ys.append(y)
        for j, im in enumerate(ims):
            x = j * (t + gap)
            canvas[y:y + t, x:x + t] = cv2.resize(im, (t, t), interpolation=cv2.INTER_AREA)
        y += t

    dpi, esc = 300, 2.0
    left, top, right, bottom = 0.28, 0.25, 0.05, 0.04
    aw, ah = W / dpi * esc, H / dpi * esc
    fw, fh = left + aw + right, bottom + ah + top
    fig = plt.figure(figsize=(fw, fh), dpi=dpi)
    ax = fig.add_axes([left / fw, bottom / fh, aw / fw, ah / fh])
    ax.imshow(canvas)
    ax.set_axis_off()
    for (lab, _, _), y0 in zip(rows, ys):
        ax.text(-12, y0 + t / 2, lab, rotation=90, ha="center", va="center", fontsize=7, color="#0b0b0b")
    for j, c in enumerate(cls.tolist()):
        ax.text(j * (t + gap) + t / 2, -8, CLASSES[c], ha="center", va="bottom", fontsize=7, color="#52514e")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=dpi)
    try:
        fig.savefig(a.out.with_suffix(".pdf"), dpi=dpi)
    except ImportError as e:  # p. ej., una política de Windows bloquea una DLL de fontTools
        from PIL import Image
        Image.open(a.out.with_suffix(".png")).convert("RGB").save(a.out.with_suffix(".pdf"), resolution=dpi)
        print(f"[aviso] PDF de matplotlib no disponible ({e}); se creó el PDF a partir del PNG.")
    print(f"[ok] {a.out.with_suffix('.png')} | columnas: " + ", ".join(f"{s} ({CLASSES[c]})" for s, c in zip(ids, cls.tolist())))


if __name__ == "__main__":
    main()
