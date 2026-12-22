#!/usr/bin/env python3
"""
Diversidad de las imágenes sintéticas (nivel 3 de la fase C).

Para cada checkpoint se genera, con G_ema, una imagen x̃ = G_ema(m, c, z) por
cada máscara de la lista, con la clase de su diagnóstico y el MISMO z por máscara
que usa eval_masks.py (semilla + índice). Así, las imágenes son las mismas de la
evaluación de los niveles 1 y 2 (salvo diferencias de redondeo de ±1 en una fracción
ínfima de píxeles si cambia el tamaño de lote).

Medidas (todas sobre imágenes cuantizadas a 8 bits, igual que los PNG generados):

  1. Diversidad entre máscaras distintas. Se eligen al azar --pairs pares (i, j)
     de máscaras distintas, LOS MISMOS para las imágenes reales y para todas las
     ejecuciones, y se calcula en cada par:
       * LPIPS (AlexNet, v0.1; Zhang et al., 2018): mayor = más diversidad.
       * MS-SSIM (Wang et al., 2003): mayor = menos diversidad.
     La referencia son los mismos pares con las imágenes reales. Se reportan las
     razones del plan experimental:
       ρ_LPIPS   = LPIPS_sint / LPIPS_real    (umbral del plan: ≥ 0.9)
       ρ_MS-SSIM = MSSSIM_sint / MSSSIM_real  (umbral del plan: ≤ 1.1)
     con IC 95 % por bootstrap sobre los pares (remuestreo conjunto, de modo que
     numerador y denominador usan los mismos pares). Si hay varios checkpoints, se
     reportan además las diferencias pareadas respecto al primero.

  2. Diversidad con la misma máscara (diagnóstico de colapso de modos
     condicional). Para --same-masks máscaras elegidas al azar se generan
     --same-k imágenes con vectores z distintos y se promedia el LPIPS entre todos
     sus pares. Se reporta también su cociente frente al LPIPS entre máscaras
     distintas de la misma ejecución. No tiene referencia real, porque cada
     máscara real tiene una sola imagen.

Con --by-group se repite la medida 1 dentro de cada grupo de clases (mel, nv y las
otras 5 clases), con pares formados solo por imágenes del mismo grupo.

Nota sobre el umbral: el plan aplica los umbrales a la media de las tres semillas
sobre los 750 melanomas de la etapa 2. Aquí se reporta cada ejecución por separado.

Ejemplos:
  # Etapa 2 (criterio del plan): 750 melanomas de la etapa 2
  python diversity.py --ids data/HAM10000/curation/stage2_train_ids.txt --class mel \\
      --checkpoints B3_s0=runs_gan/B3_s0/best_kid.pt B4_s0=runs_gan/B4_s0/best_kid.pt \\
      --out-dir results_gan/diversidad_etapa2_s0
  # Etapa 1: 1,450 máscaras de validación, también por grupo de clases
  python diversity.py --by-group \\
      --checkpoints B1_s0=runs_gan/B1_s0/best_kid.pt B2_s0=runs_gan/B2_s0/best_kid.pt \\
      --out-dir results_gan/diversidad_etapa1_s0

Requiere los paquetes lpips y pytorch-msssim (pip install lpips pytorch-msssim). La
primera vez, lpips descarga los pesos de AlexNet de torchvision (~230 MB).
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dsa.data import CLASS_INDEX, CLASSES, SEMANTIC_NC, LesionDataset, make_label_map, read_ids, read_metadata_dx, \
    read_split_ids
from dsa.models import Generator
from dsa.utils import resolve_device

RHO_LPIPS_MIN = 0.9   # umbral del plan (tabla de umbrales mínimos)
RHO_MSSSIM_MAX = 1.1
OTHER = ["akiec", "bcc", "bkl", "df", "vasc"]
GROUPS = {"mel": ["mel"], "nv": ["nv"], "otras": OTHER}
MIN_GROUP_N = 20      # mínimo de imágenes para analizar un grupo
SAME_MASK_SEED_OFFSET = 10_000_000  # semillas de z para la medida con la misma máscara (k > 0)


# ----------------------------------------------------------------------------- utilidades
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", default=[], help="NOMBRE=ruta/al/checkpoint.pt (uno o más)")
    p.add_argument("--images-dir", type=Path, default=Path("data/HAM10000/processed/with_masks/images"))
    p.add_argument("--masks-dir", type=Path, default=Path("data/HAM10000/masks_S/masks"))
    p.add_argument("--metadata", type=Path, default=Path("data/HAM10000/HAM10000_metadata.csv"))
    p.add_argument("--splits", type=Path, default=Path("splits/ham10000_lesion_seed0.csv"))
    p.add_argument("--split", default="val", help="Partición de --splits (si no se da --ids)")
    p.add_argument("--ids", type=Path, default=None, help="Lista explícita de IDs (sustituye a --split)")
    p.add_argument("--class", dest="cls", default="all", help="all o una clase (p. ej., mel)")
    p.add_argument("--limit", type=int, default=0, help="Usar solo las primeras N máscaras (0 = todas)")
    p.add_argument("--pairs", type=int, default=1000, help="Pares de máscaras distintas (plan: 1,000)")
    p.add_argument("--same-masks", type=int, default=200, help="Máscaras para la medida con la misma máscara")
    p.add_argument("--same-k", type=int, default=4, help="Vectores z por máscara en esa medida (≥ 2)")
    p.add_argument("--by-group", action="store_true", help="Repetir la medida 1 por grupo de clases")
    p.add_argument("--weights", choices=["G_ema", "G"], default="G_ema")
    p.add_argument("--seed", type=int, default=0, help="Semilla de z (igual que eval_masks.py) y de los pares")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if not a.checkpoints:
        p.error("Indique al menos un checkpoint con --checkpoints.")
    if a.same_k < 2 and a.same_masks > 0:
        p.error("--same-k debe ser al menos 2.")
    return a


def load_generator(path: Path, weights: str, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", {})
    G = Generator(SEMANTIC_NC, int(cfg.get("z_dim", 64)), int(cfg.get("ch_g", 64)))
    G.load_state_dict(ck[weights])
    return G.to(device).eval(), ck


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] → uint8 (misma cuantización que generate.py)."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


def z_for(seed: int, z_dim: int) -> torch.Tensor:
    return torch.randn(z_dim, generator=torch.Generator().manual_seed(seed))


def sample_pairs(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k pares (i, j) con i < j, distintos entre sí; todos los posibles si k ≥ n(n-1)/2."""
    total = n * (n - 1) // 2
    if total == 0:
        return np.zeros((0, 2), int)
    if k >= total:
        i, j = np.triu_indices(n, 1)
        return np.stack([i, j], 1)
    chosen = set()
    while len(chosen) < k:
        i, j = rng.integers(0, n, 2)
        if i != j:
            chosen.add((min(i, j), max(i, j)))
    return np.array(sorted(chosen))


def boot_mean(x: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ratio(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int):
    """Razón de medias con remuestreo conjunto de los mismos pares."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n_boot, len(num)))
    r = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def boot_ratio_indep(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int):
    """Razón de medias de dos muestras independientes (p. ej., misma máscara frente a máscaras distintas)."""
    rng = np.random.default_rng(seed)
    a = num[rng.integers(0, len(num), (n_boot, len(num)))].mean(1)
    b = den[rng.integers(0, len(den), (n_boot, len(den)))].mean(1)
    r = a / b
    return float(num.mean() / den.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


class PairMetrics:
    """LPIPS (AlexNet) y MS-SSIM por par de imágenes uint8 (N, 3, H, W)."""

    def __init__(self, device):
        try:
            import lpips
            from pytorch_msssim import ms_ssim
        except ImportError as e:
            import sys
            raise SystemExit(f"No se pudo importar un paquete ({e}).\n"
                             f"Instálelo con el mismo Python que ejecuta este programa:\n"
                             f"  {sys.executable} -m pip install lpips pytorch-msssim") from e
        # DSA_LPIPS_RANDOM=1 solo para pruebas sin conexión (AlexNet con pesos aleatorios).
        rand = os.environ.get("DSA_LPIPS_RANDOM") == "1"
        if rand:
            torch.manual_seed(0)  # pesos aleatorios reproducibles en las pruebas
        self.lpips = lpips.LPIPS(net="alex", version="0.1", pnet_rand=rand, verbose=False).to(device).eval()
        self.ms_ssim = ms_ssim
        self.device = device

    @torch.no_grad()
    def __call__(self, a_u8: torch.Tensor, b_u8: torch.Tensor):
        a = a_u8.to(self.device).float() / 255.0
        b = b_u8.to(self.device).float() / 255.0
        lp = self.lpips(a * 2 - 1, b * 2 - 1).flatten()
        ms = self.ms_ssim(a, b, data_range=1.0, size_average=False).flatten()
        return lp.cpu().numpy().astype(np.float64), ms.cpu().numpy().astype(np.float64)


def eval_pairs(metric: PairMetrics, imgs: torch.Tensor, pairs: np.ndarray, bs: int):
    lp, ms = [], []
    for s in range(0, len(pairs), bs):
        p = pairs[s:s + bs]
        l, m = metric(imgs[p[:, 0]], imgs[p[:, 1]])
        lp.append(l)
        ms.append(m)
    return np.concatenate(lp), np.concatenate(ms)


# ----------------------------------------------------------------------------- principal
def main(argv=None):
    a = parse_args(argv)
    device = resolve_device(a.device)
    torch.backends.cudnn.benchmark = False
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # Lista de máscaras: mismo orden que eval_masks.py, para que z = semilla + índice coincida.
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
    n = len(ids)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 máscaras.")
    ds = LesionDataset(ids, a.images_dir, a.masks_dir, dx, mirror=False)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    classes = np.array([dx[i] for i in ids])

    metric = PairMetrics(device)
    print(f"[info] {n} máscaras | dispositivo={device} | pares={a.pairs} | misma máscara="
          f"{a.same_masks}×{a.same_k} | por grupo={'sí' if a.by_group else 'no'}")

    # Imágenes reales (uint8) y máscaras/clases para generar.
    real_u8, masks, clss = [], [], []
    for real, mask, cls, _ in loader:
        real_u8.append(to_uint8(real))
        masks.append(mask)
        clss.append(cls)
    real_u8, masks, clss = torch.cat(real_u8), torch.cat(masks), torch.cat(clss)

    # Pares (los mismos para reales y para todas las ejecuciones).
    rng = np.random.default_rng(a.seed)
    sets = {"all": np.arange(n)}
    if a.by_group:
        for g, members in GROUPS.items():
            sel = np.where(np.isin(classes, members))[0]
            if len(sel) >= MIN_GROUP_N and len(sel) < n:
                sets[g] = sel
    pairs = {g: idx[sample_pairs(len(idx), a.pairs, rng)] for g, idx in sets.items()}
    same_idx = np.sort(rng.choice(n, min(a.same_masks, n), replace=False)) if a.same_masks > 0 else np.array([], int)

    res = {"real": {}}
    for g, p in pairs.items():
        res["real"][g] = eval_pairs(metric, real_u8, p, a.batch_size)
    print("[real] pares evaluados")

    runs, meta, same = [], {}, {}
    for spec in a.checkpoints:
        name, _, path = spec.rpartition("=")
        name = name or Path(path).parent.name
        G, ck = load_generator(Path(path), a.weights, device)
        meta[name] = {"checkpoint": str(path), "iter": ck.get("iter"), "stage": ck.get("stage"),
                      "lambda_seg": ck.get("config", {}).get("lambda_seg"),
                      "no_lseg": ck.get("config", {}).get("no_lseg"), "ada": ck.get("config", {}).get("ada")}
        # Una imagen por máscara, con el mismo z que eval_masks.py.
        fake = []
        with torch.no_grad():
            for s in range(0, n, a.batch_size):
                e = min(s + a.batch_size, n)
                z = torch.stack([z_for(a.seed + i, G.z_dim) for i in range(s, e)]).to(device)
                lab = make_label_map(masks[s:e].to(device), clss[s:e].to(device))
                fake.append(to_uint8(G(lab, z)))
                print(f"\r[{name}] generación {e}/{n}", end="", flush=True)
        print()
        fake = torch.cat(fake)
        res[name] = {g: eval_pairs(metric, fake, p, a.batch_size) for g, p in pairs.items()}
        # Misma máscara, distintos z (k = 0 reutiliza la imagen anterior).
        per_mask = []
        if len(same_idx):
            with torch.no_grad():
                for i in same_idx:
                    zs = [z_for(a.seed + int(i), G.z_dim)] + [
                        z_for(a.seed + SAME_MASK_SEED_OFFSET + int(i) * a.same_k + k, G.z_dim) for k in range(1, a.same_k)]
                    lab = make_label_map(masks[i:i + 1].to(device).expand(a.same_k, -1, -1, -1),
                                         clss[i:i + 1].to(device).expand(a.same_k))
                    imgs = to_uint8(G(lab, torch.stack(zs).to(device)))
                    pi, pj = np.triu_indices(a.same_k, 1)
                    l, _ = metric(imgs[pi], imgs[pj])
                    per_mask.append(float(l.mean()))
            print(f"[{name}] misma máscara: {len(per_mask)} máscaras")
        same[name] = np.array(per_mask)
        runs.append(name)
        del G, fake
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------------------- archivos
    with open(a.out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "i", "j", "id_i", "id_j", "class_i", "class_j", "lpips_real", "msssim_real"]
                   + [f"{k}_{r}" for r in runs for k in ("lpips", "msssim")])
        for g, p in pairs.items():
            for t, (i, j) in enumerate(p):
                row = [g, int(i), int(j), ids[i], ids[j], classes[i], classes[j],
                       res["real"][g][0][t], res["real"][g][1][t]]
                for r in runs:
                    row += [res[r][g][0][t], res[r][g][1][t]]
                w.writerow(row)
    if len(same_idx):
        with open(a.out_dir / "same_mask.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "mask_id", "class", "lpips_mean_same_mask"])
            for r in runs:
                for i, v in zip(same_idx, same[r]):
                    w.writerow([r, ids[i], classes[i], v])

    # ----------------------------------------------------------------------------- resumen
    nb = a.n_boot
    summary = {"n_masks": n, "class": a.cls, "list": str(a.ids) if a.ids else f"split={a.split}",
               "pairs_requested": a.pairs, "seed": a.seed, "thresholds": {"rho_lpips_min": RHO_LPIPS_MIN,
                                                                          "rho_msssim_max": RHO_MSSSIM_MAX},
               "runs": meta, "groups": {}, "same_mask": {}, "paired_vs_first": {}}
    L = []
    L.append(f"Diversidad (nivel 3). {n} máscaras ({summary['list']}, clase {a.cls}). "
             f"LPIPS: mayor = más diverso. MS-SSIM: mayor = menos diverso.")
    for g, p in pairs.items():
        lr, mr = res["real"][g]
        gs = summary["groups"][g] = {"n_images": int(len(sets[g])), "n_pairs": int(len(p))}
        L.append("")
        L.append(f"Grupo {g}: {len(sets[g])} imágenes, {len(p)} pares")
        hdr = (f"{'ejecución':<12}{'LPIPS [IC 95 %]':<26}{'MS-SSIM [IC 95 %]':<26}"
               f"{'ρ_LPIPS [IC 95 %]':<26}{'ρ_MS-SSIM [IC 95 %]':<26}{'cumple':>8}")
        L.append(hdr)
        L.append("-" * len(hdr))
        m, lo, hi = boot_mean(lr, nb, 1)
        m2, lo2, hi2 = boot_mean(mr, nb, 2)
        gs["real"] = {"lpips": m, "lpips_ci95": [lo, hi], "msssim": m2, "msssim_ci95": [lo2, hi2]}
        L.append(f"{'real':<12}{f'{m:.4f} [{lo:.4f}, {hi:.4f}]':<26}{f'{m2:.4f} [{lo2:.4f}, {hi2:.4f}]':<26}"
                 f"{'—':<26}{'—':<26}{'—':>8}")
        for r in runs:
            ls, ms = res[r][g]
            m, lo, hi = boot_mean(ls, nb, 1)
            m2, lo2, hi2 = boot_mean(ms, nb, 2)
            rl, rll, rlh = boot_ratio(ls, lr, nb, 3)
            rm, rml, rmh = boot_ratio(ms, mr, nb, 4)
            ok = bool(rl >= RHO_LPIPS_MIN and rm <= RHO_MSSSIM_MAX)
            gs[r] = {"lpips": m, "lpips_ci95": [lo, hi], "msssim": m2, "msssim_ci95": [lo2, hi2],
                     "rho_lpips": rl, "rho_lpips_ci95": [rll, rlh], "rho_msssim": rm, "rho_msssim_ci95": [rml, rmh],
                     "meets_thresholds": ok}
            L.append(f"{r:<12}{f'{m:.4f} [{lo:.4f}, {hi:.4f}]':<26}{f'{m2:.4f} [{lo2:.4f}, {hi2:.4f}]':<26}"
                     f"{f'{rl:.3f} [{rll:.3f}, {rlh:.3f}]':<26}{f'{rm:.3f} [{rml:.3f}, {rmh:.3f}]':<26}"
                     f"{'sí' if ok else 'no':>8}")
        if len(runs) > 1:
            ref = runs[0]
            summary["paired_vs_first"].setdefault(g, {})
            L.append(f"Diferencias pareadas respecto a '{ref}' (mismos pares):")
            for r in runs[1:]:
                dl = res[r][g][0] - res[ref][g][0]
                dm = res[r][g][1] - res[ref][g][1]
                ml, ll, hl = boot_mean(dl, nb, 5)
                mm, lm, hm = boot_mean(dm, nb, 6)
                summary["paired_vs_first"][g][r] = {"reference": ref, "d_lpips": ml, "d_lpips_ci95": [ll, hl],
                                                    "d_msssim": mm, "d_msssim_ci95": [lm, hm]}
                L.append(f"  {r} − {ref}:  ΔLPIPS {ml:+.4f} [{ll:+.4f}, {hl:+.4f}]   "
                         f"ΔMS-SSIM {mm:+.4f} [{lm:+.4f}, {hm:+.4f}]")
    if len(same_idx):
        L.append("")
        L.append(f"Misma máscara, distintos z ({len(same_idx)} máscaras × {a.same_k} imágenes). "
                 f"Cociente = LPIPS misma máscara / LPIPS entre máscaras distintas (grupo all).")
        hdr = f"{'ejecución':<12}{'LPIPS misma máscara [IC 95 %]':<34}{'cociente [IC 95 %]':<26}"
        L.append(hdr)
        L.append("-" * len(hdr))
        for r in runs:
            v = same[r]
            m, lo, hi = boot_mean(v, nb, 7)
            q, ql, qh = boot_ratio_indep(v, res[r]["all"][0], nb, 8)
            summary["same_mask"][r] = {"n_masks": int(len(v)), "k": a.same_k, "lpips": m, "lpips_ci95": [lo, hi],
                                       "ratio_to_between": q, "ratio_ci95": [ql, qh]}
            L.append(f"{r:<12}{f'{m:.4f} [{lo:.4f}, {hi:.4f}]':<34}{f'{q:.3f} [{ql:.3f}, {qh:.3f}]':<26}")
    L.append("")
    L.append(f"Umbrales del plan: ρ_LPIPS ≥ {RHO_LPIPS_MIN} y ρ_MS-SSIM ≤ {RHO_MSSSIM_MAX} "
             f"(aplicados en el plan a la media de las tres semillas). IC 95 % por bootstrap ({nb} remuestreos).")
    text = "\n".join(L)
    (a.out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    with open(a.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n" + text)
    print(f"\n[ok] Resultados en {a.out_dir}")


if __name__ == "__main__":
    main()
