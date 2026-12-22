#!/usr/bin/env python3
"""
Evaluación del cumplimiento de la máscara en imágenes sintéticas (P0, criterio de nivel 2).

Para cada checkpoint se genera, con G_ema, una imagen x̃ = G_ema(m, c, z) por
cada máscara m de la partición elegida (por omisión, validación de HAM10000),
con la clase c de su diagnóstico y un z fijo por máscara (semilla + índice), de
modo que todas las ejecuciones se comparan con las mismas máscaras y el mismo
ruido. Luego se segmenta x̃ con:

  * E (DeepLabV3+, ejecución A2): evaluador INDEPENDIENTE. Es la medida válida
    del cumplimiento de la máscara (mIoU_sint), porque G nunca se optimizó
    contra E.
  * S (ResUNet++, ejecución A1): el mismo segmentador de L_seg. Sirve como
    diagnóstico: si IoU_S es mucho mayor que IoU_E, G aprendió rasgos que
    complacen a S sin parecerse a una lesión real (p. ej., halos en el borde).

IoU por imagen con umbral 0.5 (misma convención del bloque 1: si predicción y
máscara están vacías, IoU = 1). Se reportan medias con IC 95 % por bootstrap y,
si hay varios checkpoints, diferencias pareadas de IoU_E respecto al primero.

Con --real se añade la referencia de imágenes reales: IoU de E sobre la imagen
real contra la misma máscara de S (mIoU_real).

Con --kid se mide además el REALISMO: KID (Inception v3 de torchvision, núcleo
polinomial, estimador insesgado promediado sobre subconjuntos) entre las
imágenes sintéticas y las reales de las mismas máscaras, en total y por grupo
(mel, nv y las otras 5 clases juntas). Como referencia de ruido se calcula el KID
entre dos mitades aleatorias de las imágenes reales ("real_mitades"): un KID
sintético cercano a ese valor es indistinguible de lo real para esta métrica.
Las cifras de KID con pocos ejemplos (p. ej., mel con 158) tienen más varianza;
se reporta su desviación estándar entre subconjuntos. La primera vez se
descargan los pesos de Inception v3 (~100 MB).

Ejemplo (piloto de lambda_seg en Mac):
  python eval_masks.py --real \
      --checkpoints lseg1=runs_gan/pilot_lseg1/latest.pt \
                    lseg03=runs_gan/pilot_lseg03/latest.pt \
                    nolseg=runs_gan/pilot_nolseg/latest.pt \
      --out-dir results_gan/eval_pilot
  # solo KID (sin volver a calcular IoU):
  python eval_masks.py --kid --no-iou --checkpoints ... --out-dir results_gan/eval_pilot_kid

Nota: el criterio de nivel 2 (mIoU_sint ≥ 0.802) se fijó sobre las 750 máscaras
de melanoma de la etapa 2; para aplicarlo literalmente use
--ids data/HAM10000/curation/stage2_train_ids.txt --class mel.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dsa.data import CLASS_INDEX, CLASSES, SEMANTIC_NC, LesionDataset, make_label_map, read_ids, read_metadata_dx, \
    read_split_ids
from dsa.models import Generator
from dsa.kid import InceptionFeatures, kid
from dsa.utils import resolve_device
from seg.supervisor import FrozenSegmenter

LEVEL2_THRESHOLD = 0.802
KID_MIN_N = 10  # mínimo de imágenes por lado para calcular KID en un grupo
OTHER = ["akiec", "bcc", "bkl", "df", "vasc"]
KID_GROUPS = {"all": None, "mel": ["mel"], "nv": ["nv"], "otras": OTHER}


def per_image_iou(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    pred = (torch.sigmoid(logits.float()) > threshold).cpu()
    gt = (target > 0.5).cpu()
    inter = (pred & gt).sum((1, 2, 3)).double()
    p, g = pred.sum((1, 2, 3)).double(), gt.sum((1, 2, 3)).double()
    union = p + g - inter
    iou = torch.where((p + g) == 0, torch.ones_like(inter), inter / union.clamp(min=1))
    return iou.numpy()


def boot_ci(x: np.ndarray, n_boot: int, seed: int = 0):
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _sel(classes: np.ndarray, group: str) -> np.ndarray:
    members = KID_GROUPS[group]
    return np.ones(len(classes), bool) if members is None else np.isin(classes, members)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", default=[],
                   help="Lista nombre=ruta (o solo ruta) de checkpoints de train_gan.py")
    p.add_argument("--real", action="store_true", help="Incluir la referencia con imágenes reales (mIoU_real)")
    p.add_argument("--kid", action="store_true", help="Calcular KID sintético vs. real (realismo)")
    p.add_argument("--no-iou", action="store_true", help="Omitir E y S (solo KID; requiere --kid)")
    p.add_argument("--kid-subsets", type=int, default=100)
    p.add_argument("--kid-subset-size", type=int, default=1000)
    p.add_argument("--e-checkpoint", type=Path, default=Path("runs/E_deeplabv3plus_seed2/best.pt"))
    p.add_argument("--s-checkpoint", type=Path, default=Path("runs/S_resunetpp_seed1/best.pt"))
    p.add_argument("--images-dir", type=Path, default=Path("data/HAM10000/processed/with_masks/images"))
    p.add_argument("--masks-dir", type=Path, default=Path("data/HAM10000/masks_S/masks"))
    p.add_argument("--metadata", type=Path, default=Path("data/HAM10000/HAM10000_metadata.csv"))
    p.add_argument("--splits", type=Path, default=Path("splits/ham10000_lesion_seed0.csv"))
    p.add_argument("--split", default="val", help="Partición de --splits (si no se da --ids)")
    p.add_argument("--ids", type=Path, default=None, help="Lista explícita de IDs (sustituye a --split)")
    p.add_argument("--class", dest="cls", default="all", help="all o una clase (p. ej., mel)")
    p.add_argument("--limit", type=int, default=0, help="Usar solo las primeras N máscaras (0 = todas)")
    p.add_argument("--weights", choices=["G_ema", "G"], default="G_ema")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if not a.checkpoints and not a.real:
        p.error("Indique al menos un checkpoint con --checkpoints o use --real.")
    if a.no_iou and not a.kid:
        p.error("--no-iou requiere --kid.")
    if a.no_iou:
        a.real = False  # la referencia mIoU_real no aplica sin IoU
    return a


def load_generator(path: Path, weights: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    G = Generator(SEMANTIC_NC, int(cfg.get("z_dim", 64)), int(cfg.get("ch_g", 64)))
    G.load_state_dict(ck[weights])
    return G.to(device).eval(), ck


def main(argv=None):
    a = parse_args(argv)
    device = resolve_device(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    dx = read_metadata_dx(a.metadata)
    if a.ids is not None:
        ids = read_ids(a.ids)
    else:
        ids = read_split_ids(a.splits, a.split, None if a.cls == "all" else a.cls)
    if a.cls != "all":
        if a.cls not in CLASS_INDEX:
            raise ValueError(f"Clase desconocida: {a.cls}")
        ids = [i for i in ids if dx.get(i) == a.cls]
    if a.limit:
        ids = ids[: a.limit]
    if not ids:
        raise ValueError("No hay máscaras que evaluar.")
    ds = LesionDataset(ids, a.images_dir, a.masks_dir, dx, mirror=False)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    E = None if a.no_iou else FrozenSegmenter(a.e_checkpoint, device)
    S = FrozenSegmenter(a.s_checkpoint, device) if (a.checkpoints and not a.no_iou) else None
    inception = InceptionFeatures(device) if a.kid else None
    print(f"[info] {len(ids)} máscaras | dispositivo={device} | E={a.e_checkpoint if E else '-'} | "
          f"S={a.s_checkpoint if S else '-'} | KID={'sí' if inception else 'no'}")
    feats, feat_cls = {}, None  # rasgos de Inception por ejecución (y "real_feats")

    runs = []
    if a.real:
        runs.append(("real", None))
    for spec in a.checkpoints:
        name, _, path = spec.rpartition("=")
        path = Path(path)
        runs.append((name or path.parent.name, path))

    rows, meta = [], {}
    if inception is not None:
        fr, fc = [], []
        with torch.no_grad():
            for real, _, cls, _ in loader:
                fr.append(inception(real.to(device)).cpu().numpy())
                fc += [CLASSES[int(c)] for c in cls]
                print(f"\r[real/KID] {len(fc)}/{len(ids)}", end="", flush=True)
        print()
        feats["__real__"], feat_cls = np.concatenate(fr), np.array(fc)
    for name, path in runs:
        G = None
        if path is not None:
            G, ck = load_generator(path, a.weights, device)
            meta[name] = {"checkpoint": str(path), "iter": ck.get("iter"), "stage": ck.get("stage"),
                          "lambda_seg": ck.get("config", {}).get("lambda_seg"),
                          "no_lseg": ck.get("config", {}).get("no_lseg"), "ch_g": ck.get("config", {}).get("ch_g")}
        start = 0
        fbuf = []
        if G is None and a.no_iou:
            continue
        with torch.no_grad():
            for real, mask, cls, sid in loader:
                n = real.shape[0]
                mask, cls = mask.to(device), cls.to(device)
                if G is None:
                    x = real.to(device)
                else:
                    z = torch.stack([torch.randn(G.z_dim, generator=torch.Generator().manual_seed(a.seed + start + j))
                                     for j in range(n)]).to(device)
                    x = G(make_label_map(mask, cls), z).float()
                if inception is not None and G is not None:
                    fbuf.append(inception(x).cpu().numpy())
                if E is not None:
                    iou_e = per_image_iou(E(x), mask)
                    iou_s = per_image_iou(S(x), mask) if (S is not None and G is not None) else np.full(n, np.nan)
                    for j in range(n):
                        rows.append({"run": name, "image_id": sid[j], "class": CLASSES[int(cls[j])],
                                     "iou_E": float(iou_e[j]), "iou_S": float(iou_s[j])})
                start += n
                print(f"\r[{name}] {start}/{len(ids)}", end="", flush=True)
        print()
        if fbuf:
            feats[name] = np.concatenate(fbuf)
        del G

    if rows:
        with open(a.out_dir / "per_image.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # ---------------- resumen ----------------
    summary = {"n_masks": len(ids), "split": a.split if a.ids is None else str(a.ids), "class": a.cls,
               "level2_threshold": LEVEL2_THRESHOLD, "runs": meta, "results": {}, "paired_vs_first": {}}
    groups = ["all"] + sorted({r["class"] for r in rows})
    lines = []
    if not rows:
        lines.append("(IoU omitido: --no-iou)")
    header = f"{'ejecución':<12}{'grupo':<7}{'n':>6}  {'mIoU_E [IC 95 %]':<26}{'mIoU_S':>8}{'S − E':>8}"
    if rows:
        lines.append(header)
        lines.append("-" * len(header))
    for name, _ in (runs if rows else []):
        summary["results"][name] = {}
        for gname in groups:
            sel = [r for r in rows if r["run"] == name and (gname == "all" or r["class"] == gname)]
            if not sel:
                continue
            e = np.array([r["iou_E"] for r in sel])
            s = np.array([r["iou_S"] for r in sel])
            m, lo, hi = boot_ci(e, a.n_boot)
            ms = float(np.nanmean(s)) if not np.all(np.isnan(s)) else float("nan")
            summary["results"][name][gname] = {"n": len(sel), "miou_E": m, "ci95_E": [lo, hi], "miou_S": ms,
                                               "gap_S_minus_E": ms - m if np.isfinite(ms) else None}
            gap = f"{ms - m:+.3f}" if np.isfinite(ms) else "—"
            mss = f"{ms:.3f}" if np.isfinite(ms) else "—"
            lines.append(f"{name:<12}{gname:<7}{len(sel):>6}  {m:.3f} [{lo:.3f}, {hi:.3f}]{'':<5}{mss:>8}{gap:>8}")
        lines.append("")

    # Diferencias pareadas de IoU_E respecto a la primera ejecución sintética
    synth = [n for n, p in runs if p is not None]
    if len(synth) > 1 and rows:
        ref = synth[0]
        ref_map = {r["image_id"]: r["iou_E"] for r in rows if r["run"] == ref}
        lines.append(f"Diferencias pareadas de IoU_E respecto a '{ref}' (mismas máscaras y mismo z):")
        for name in synth[1:]:
            d = np.array([r["iou_E"] - ref_map[r["image_id"]] for r in rows if r["run"] == name])
            m, lo, hi = boot_ci(d, a.n_boot, seed=1)
            summary["paired_vs_first"][name] = {"reference": ref, "mean_diff_E": m, "ci95": [lo, hi]}
            lines.append(f"  {name} − {ref}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # KID (realismo)
    if inception is not None:
        summary["kid"] = {}
        fr = feats["__real__"]
        rng = np.random.default_rng(a.seed)
        lines.append("")
        lines.append(f"KID ×1000 (sintético vs. real, mismas máscaras; media ± d. e. entre {a.kid_subsets} subconjuntos)")
        kh = f"{'ejecución':<14}" + "".join(f"{g + ' (n=' + str(int(_sel(feat_cls, g).sum())) + ')':>20}" for g in KID_GROUPS)
        lines.append(kh)
        lines.append("-" * len(kh))
        # Referencia de ruido: dos mitades aleatorias de las reales, estratificadas por grupo
        perm = rng.permutation(len(fr))
        half = np.zeros(len(fr), bool)
        half[perm[: len(fr) // 2]] = True
        ref_row, summary["kid"]["real_mitades"] = f"{'real_mitades':<14}", {}
        for g in KID_GROUPS:
            sel = _sel(feat_cls, g)
            n_half = int(min((sel & half).sum(), (sel & ~half).sum()))
            if n_half < KID_MIN_N:  # grupo vacío o muy pequeño (p. ej., con --class mel)
                summary["kid"]["real_mitades"][g] = None
                ref_row += f"{'—':>20}"
                continue
            ss = min(a.kid_subset_size, n_half // 2)
            k, ks = kid(fr[sel & half], fr[sel & ~half], a.kid_subsets, ss, seed=a.seed)
            summary["kid"]["real_mitades"][g] = {"kid": k, "std": ks, "n": int((sel & half).sum())}
            ref_row += f"{k * 1000:>13.2f} ± {ks * 1000:<4.2f}"
        lines.append(ref_row)
        for name in [n for n, p in runs if p is not None]:
            row, summary["kid"][name] = f"{name:<14}", {}
            for g in KID_GROUPS:
                sel = _sel(feat_cls, g)
                if int(sel.sum()) < 2 * KID_MIN_N:  # grupo vacío o muy pequeño
                    summary["kid"][name][g] = None
                    row += f"{'—':>20}"
                    continue
                # Subconjuntos de, como máximo, la mitad de los ejemplos: así la d. e. refleja variación real.
                ss = min(a.kid_subset_size, int(sel.sum()) // 2)
                k, ks = kid(fr[sel], feats[name][sel], a.kid_subsets, ss, seed=a.seed)
                summary["kid"][name][g] = {"kid": k, "std": ks, "n": int(sel.sum())}
                row += f"{k * 1000:>13.2f} ± {ks * 1000:<4.2f}"
            lines.append(row)
        lines.append("Menor es mejor. 'real_mitades' usa la mitad de las imágenes por lado: es el piso de ruido.")

    text = "\n".join(lines)
    print("\n" + text)
    (a.out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    with open(a.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    files = ("per_image.csv, " if rows else "") + "summary.txt, summary.json"
    print(f"\n[ok] Resultados en {a.out_dir} ({files})")


if __name__ == "__main__":
    main()
