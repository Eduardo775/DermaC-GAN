#!/usr/bin/env python3
"""
Entrenamiento de DermaSPADE-ADA (bloque 2: ejecuciones P0 y B1–B5).

Etapa 1 (B1, B2): todas las clases (6,587 imágenes depuradas), ADA inactivo.
Etapa 2 (B3–B5): 750 melanomas depurados, parte del checkpoint de la etapa 1,
                 ADA adaptativo.

Cada iteración:
  1. Paso de D: L_D = L_adv (N+1, OASIS) + LabelMix + R1 diferido. Las imágenes
     reales, sintéticas y mezcladas reciben la MISMA transformación ADA, y el
     mapa semántico se transforma con ella (sincronía imagen–máscara).
  2. Paso de G: L_G = L_adv + lambda_seg * L_seg. L_adv se calcula sobre la
     imagen sintética aumentada; L_seg = BCE(S(x_sint), m) sobre la imagen SIN
     aumentar. S (ResUNet++) permanece congelado, con pesos fijos y en modo de
     evaluación, pero el gradiente de L_seg lo atraviesa hasta G: G es
     penalizado cuando la lesión no respeta la forma y la ubicación de m.
  3. EMA de los pesos de G.

Ejemplos (Mac, prueba de humo con un subconjunto pequeño):
  python train_gan.py --stage 1 --preset mac_smoke --out-dir runs_gan/smoke_s1
  python train_gan.py --stage 2 --preset mac_smoke --init-from runs_gan/smoke_s1/latest.pt \
      --out-dir runs_gan/smoke_s2

En la RTX (B1, modelo completo con L_seg), con reanudación automática tras un corte de luz:
  python train_gan.py --stage 1 --preset full --lambda-seg 1.0 --out-dir runs_gan/B1_s0 --resume auto

Tolerancia a cortes de luz:
  - latest.pt se guarda cada --ckpt-every iteraciones y, además, cada --ckpt-minutes minutos.
  - La escritura es atómica (archivo .tmp + fsync + renombrado) y se conserva la copia
    anterior (latest_prev.pt): un corte durante el guardado nunca deja la ejecución sin checkpoint.
  - --resume auto busca el checkpoint completo más avanzado de --out-dir y continúa desde él
    (si no hay ninguno, empieza desde cero). Restaura G, D, G_ema, optimizadores, estado de
    ADA, mejor KID y generadores aleatorios, y recorta los registros a esa iteración.
  - best_kid.pt (el mejor modelo según KID) se guarda aparte y nunca se sobrescribe con uno peor.
Códigos de salida: 0 = terminado; 3 = pérdida no finita; 4 = configuración incompatible
con el checkpoint; 130 = interrumpido por el usuario (se guarda latest.pt antes de salir).
"""
import argparse
import contextlib
import datetime
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dsa.augment import AdaController, SyncAugmentPipe
from dsa.data import MEL, SEMANTIC_NC, LesionDataset, make_label_map, read_ids, read_metadata_dx, read_split_ids
from dsa.ema import make_ema, recompute_bn_stats, update_ema
from dsa.losses import labelmix_loss, labelmix_masks, n1_loss, r1_penalty, realness
from dsa.models import Discriminator, Generator, count_params, init_weights
from dsa.utils import (CsvLogger, atomic_torch_save, find_resume_checkpoint, get_rng_state, jsonable, load_ckpt,
                       resolve_device, save_json, seed_everything, set_rng_state, truncate_csv, try_load_ckpt)

# Parámetros que deben coincidir entre una ejecución y su reanudación (--iters sí puede ampliarse).
RESUME_KEYS = ["stage", "preset", "batch_size", "ch_g", "ch_d", "z_dim", "lr_g", "lr_d", "lambda_seg", "no_lseg",
               "lseg_warmup", "lr_warmup", "ada", "seed", "train_ids", "subset", "mirror", "bf16"]

PRESETS = {
    # Configuración del plan para la RTX de 16 GB.
    "full": dict(batch_size=8, ch_g=64, ch_d=64, num_workers=4, log_every=50, sample_every=2000,
                 ckpt_every=2000, kid_every=5000, kid_n=500, bn_batches=50, subset=0),
    # Prueba de humo en Mac: modelos pequeños, pocas iteraciones, subconjunto de datos.
    "mac_smoke": dict(batch_size=4, ch_g=16, ch_d=16, num_workers=2, log_every=10, sample_every=100,
                      ckpt_every=100, kid_every=0, kid_n=64, bn_batches=10, subset=128, iters=300),
}
STAGE_DEFAULTS = {
    1: dict(iters=150_000, ada="off", lseg_warmup=5000, kid_class="all"),
    2: dict(iters=35_000, ada="adaptive", lseg_warmup=0, kid_class="mel"),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--preset", choices=list(PRESETS), default="full")
    p.add_argument("--out-dir", type=Path, required=True)
    # Datos (rutas por defecto = estructura usada en el bloque 1)
    p.add_argument("--images-dir", type=Path, default=Path("data/HAM10000/processed/with_masks/images"))
    p.add_argument("--masks-dir", type=Path, default=Path("data/HAM10000/masks_S/masks"))
    p.add_argument("--metadata", type=Path, default=Path("data/HAM10000/HAM10000_metadata.csv"))
    p.add_argument("--splits", type=Path, default=Path("splits/ham10000_lesion_seed0.csv"))
    p.add_argument("--train-ids", type=Path, default=None,
                   help="Por defecto: data/HAM10000/curation/stage{1,2}_train_ids.txt")
    p.add_argument("--s-checkpoint", type=Path, default=Path("runs/S_resunetpp_seed1/best.pt"))
    # Entrenamiento
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ch-g", type=int, default=None)
    p.add_argument("--ch-d", type=int, default=None)
    p.add_argument("--z-dim", type=int, default=64)
    p.add_argument("--lr-g", type=float, default=1e-4)
    p.add_argument("--lr-d", type=float, default=4e-4)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--lr-warmup", type=int, default=None,
                   help="Iteraciones de calentamiento lineal de lr_G y lr_D (0 = sin calentamiento; por omisión 500)")
    p.add_argument("--lambda-seg", type=float, default=1.0, help="Peso de L_seg (calibrar en P0)")
    p.add_argument("--lseg-warmup", type=int, default=None, help="Iteraciones de incremento lineal de lambda_seg")
    p.add_argument("--no-lseg", action="store_true", help="Ablación de L_seg (B2, B4)")
    p.add_argument("--lambda-labelmix", type=float, default=10.0)
    p.add_argument("--r1-gamma", type=float, default=1.0)
    p.add_argument("--r1-interval", type=int, default=16)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--ema-warmup", type=int, default=1, help="Calentamiento del decaimiento del EMA (1/0)")
    p.add_argument("--ada", choices=["off", "adaptive", "fixed"], default=None)
    p.add_argument("--ada-p", type=float, default=0.0, help="p inicial (o fijo con --ada fixed)")
    p.add_argument("--ada-target", type=float, default=0.6)
    p.add_argument("--ada-kimg", type=float, default=500.0)
    p.add_argument("--mirror", type=int, default=1, help="Reflejos y rotaciones de 90° en los datos (1/0)")
    # Inicialización y reanudación
    p.add_argument("--init-from", type=Path, default=None, help="Etapa 2: checkpoint de la etapa 1")
    p.add_argument("--resume", type=str, default=None,
                   help="'auto' = continuar desde el checkpoint completo más avanzado de --out-dir (o empezar "
                        "si no hay ninguno); o la ruta de un checkpoint de esta misma ejecución (p. ej. best_kid.pt)")
    p.add_argument("--allow-config-change", action="store_true",
                   help="Permite reanudar aunque cambien parámetros del entrenamiento (no recomendado)")
    # Monitoreo
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--sample-every", type=int, default=None)
    p.add_argument("--ckpt-every", type=int, default=None)
    p.add_argument("--ckpt-minutes", type=float, default=15.0,
                   help="Guardar latest.pt también cada N minutos (0 = solo por iteraciones). Limita lo que se pierde en un corte de luz")
    p.add_argument("--kid-every", type=int, default=None, help="0 = desactivado")
    p.add_argument("--kid-n", type=int, default=None)
    p.add_argument("--kid-class", choices=["all", "mel"], default=None)
    p.add_argument("--bn-batches", type=int, default=None)
    p.add_argument("--subset", type=int, default=None, help="Usar solo los primeros N IDs (0 = todos)")
    # Sistema
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true", help="Precisión mixta bf16 (solo CUDA)")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    warmup_given = a.lseg_warmup is not None
    lr_warmup_given = a.lr_warmup is not None
    if a.lr_warmup is None:
        a.lr_warmup = 500
    for k, v in {**STAGE_DEFAULTS[a.stage], **PRESETS[a.preset]}.items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if not warmup_given and a.lseg_warmup > a.iters // 3:
        a.lseg_warmup = a.iters // 3  # corridas cortas (prueba de humo): lambda_seg llega a su valor final
    # El calentamiento de lr NO se recorta en corridas cortas: recortarlo reintroduce
    # el estallido inicial de D (observado con 30 iteraciones y warmup de 10).
    if a.train_ids is None:
        a.train_ids = Path(f"data/HAM10000/curation/stage{a.stage}_train_ids.txt")
    if a.stage == 2 and a.init_from is None and a.resume is None:
        p.error("La etapa 2 requiere --init-from (checkpoint de la etapa 1) o --resume.")
    return a


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def to_label(mask, cls):
    return make_label_map(mask, cls)


def save_samples(path: Path, G, G_ema, fixed, device):
    """
    Mosaico de 4 filas: máscara (color por clase), imagen real, G y G_ema.
    G muestra lo que aprende el generador en este momento; G_ema es el modelo que
    se usa para generar (en corridas cortas va retrasado respecto a G).
    """
    import cv2
    real, mask, cls, label, z = fixed
    was_training = G.training
    with torch.no_grad():
        G.eval()
        fake_g = G(label.to(device), z.to(device)).float().cpu()
        G.train(was_training)
        G_ema.eval()
        fake = G_ema(label.to(device), z.to(device)).float().cpu()
    palette = np.array([[40, 40, 40], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                        [245, 130, 48], [145, 30, 180], [70, 240, 240]], dtype=np.uint8)
    top = palette[label.argmax(1).numpy()]  # (N, H, W, 3)
    to8 = lambda t: ((t.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy()
    rows = [np.concatenate(list(top), 1), np.concatenate(list(to8(real)), 1),
            np.concatenate(list(to8(fake_g)), 1), np.concatenate(list(to8(fake)), 1)]
    grid = np.concatenate(rows, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def compute_kid(G_ema, inception, real_loader, device, autocast, kid_n):
    from dsa.kid import kid
    fr, ff = [], []
    g = torch.Generator().manual_seed(1234)  # mismos z en cada evaluación
    n = 0
    G_ema.eval()
    for real, mask, cls, _ in real_loader:
        real, mask, cls = real.to(device), mask.to(device), cls.to(device)
        z = torch.randn(real.shape[0], G_ema.z_dim, generator=g).to(device)
        with autocast():
            fake = G_ema(make_label_map(mask, cls), z)
        fr.append(inception(real).cpu().numpy())
        ff.append(inception(fake.float()).cpu().numpy())
        n += real.shape[0]
        if n >= kid_n:
            break
    fr, ff = np.concatenate(fr)[:kid_n], np.concatenate(ff)[:kid_n]
    return kid(fr, ff, num_subsets=50, subset_size=min(1000, len(fr)))


def main(argv=None):
    a = parse_args(argv)
    seed_everything(a.seed)
    device = resolve_device(a.device)
    use_bf16 = bool(a.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    if a.bf16 and not use_bf16:
        print("[aviso] bf16 solo está disponible en CUDA; se entrena en float32.")
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext
    if device.type == "cuda":
        # Las imágenes tienen siempre el mismo tamaño, así que cuDNN puede elegir
        # una vez los algoritmos de convolución más rápidos. No afecta al Mac (MPS).
        torch.backends.cudnn.benchmark = True
    a.out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- datos ----------------
    dx_map = read_metadata_dx(a.metadata)
    ids = read_ids(a.train_ids)
    if a.subset:
        ids = ids[: a.subset]
    fixed_class = MEL if a.stage == 2 else None  # la etapa 2 solo contiene melanomas
    train_ds = LesionDataset(ids, a.images_dir, a.masks_dir, dx_map, mirror=bool(a.mirror), fixed_class=fixed_class)
    if a.stage == 2:
        bad = [i for i in ids if dx_map.get(i) != "mel"]
        if bad:
            raise ValueError(f"La lista de la etapa 2 contiene {len(bad)} IDs que no son melanoma (p. ej. {bad[:3]}).")
    loader_kw = dict(num_workers=a.num_workers, persistent_workers=a.num_workers > 0,
                     pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, **loader_kw)
    if len(train_loader) == 0:
        raise ValueError("Hay menos imágenes que el tamaño de lote.")
    bn_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=0)

    # ---------------- modelos ----------------
    G = Generator(SEMANTIC_NC, a.z_dim, a.ch_g).to(device)
    D = Discriminator(SEMANTIC_NC, a.ch_d).to(device)
    init_weights(G)
    init_weights(D)
    G_ema = make_ema(G)
    opt_G = torch.optim.Adam(G.parameters(), lr=a.lr_g, betas=(a.beta1, a.beta2))
    opt_D = torch.optim.Adam(D.parameters(), lr=a.lr_d, betas=(a.beta1, a.beta2))
    pipe = SyncAugmentPipe()
    pipe.p = a.ada_p if a.ada in ("adaptive", "fixed") else 0.0
    ada = AdaController(pipe, a.ada_target, 4, a.ada_kimg, a.batch_size, enabled=(a.ada == "adaptive"))

    start_it, best_kid, best_kid_it = 0, float("inf"), None
    ck, ck_path = None, None
    if a.resume == "auto":
        ck_path, ck = find_resume_checkpoint(a.out_dir)
        if ck is None:
            print(f"[info] --resume auto: no hay checkpoints en {a.out_dir}; se empieza desde cero.")
    elif a.resume is not None:
        ck_path = Path(a.resume)
        ck = try_load_ckpt(ck_path)
        if ck is None:
            raise SystemExit(f"[error] No se pudo leer el checkpoint {ck_path}.")
    if ck is not None and not a.allow_config_change:
        old = ck.get("config", {})
        now = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        now["bf16"] = use_bf16
        diff = {k: (old.get(k), now.get(k)) for k in RESUME_KEYS if k in old and str(old.get(k)) != str(now.get(k))}
        if diff:
            print("[error] La configuración no coincide con la del checkpoint " + str(ck_path) + ":", file=sys.stderr)
            for k, (o, n) in diff.items():
                print(f"          {k}: checkpoint = {o} | ahora = {n}", file=sys.stderr)
            print("        Usa los mismos argumentos, otra --out-dir o --allow-config-change.", file=sys.stderr)
            sys.exit(4)
    if ck is None and a.init_from is not None:
        ck0 = load_ckpt(a.init_from)
        G.load_state_dict(ck0["G"])
        D.load_state_dict(ck0["D"])
        G_ema.load_state_dict(ck0["G_ema"])
        print(f"[info] Inicializado desde {a.init_from} (etapa {ck0.get('stage')}, iteración {ck0.get('iter')}).")
        del ck0
    elif ck is None and a.stage == 2:
        raise SystemExit("[error] La etapa 2 requiere --init-from cuando no hay checkpoint que reanudar.")
    if ck is not None:
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        G_ema.load_state_dict(ck["G_ema"])
        opt_G.load_state_dict(ck["opt_G"])
        opt_D.load_state_dict(ck["opt_D"])
        start_it, pipe.p, best_kid = int(ck["iter"]), float(ck["ada_p"]), float(ck.get("best_kid", float("inf")))
        best_kid_it = ck.get("best_kid_iter")
        st = ck.get("ada_state")
        if st:
            ada._acc, ada._cnt, ada._it, ada.last_rt = float(st["acc"]), int(st["cnt"]), int(st["it"]), float(st["last_rt"])
        # El registro de best_kid.pt en disco manda: si es mejor que el del checkpoint, se respeta.
        bj = a.out_dir / "best_kid.json"
        if bj.exists():
            import json
            try:
                info = json.loads(bj.read_text(encoding="utf-8"))
                if info.get("kid") is not None and float(info["kid"]) < best_kid:
                    best_kid, best_kid_it = float(info["kid"]), info.get("iter")
            except Exception:
                pass
        print(f"[info] Reanudando desde {ck_path.name}, iteración {start_it} de {a.iters} "
              f"(p de ADA = {pipe.p:.3f}; mejor KID = {best_kid if math.isfinite(best_kid) else '—'}).")
    rng_to_restore = ck.get("rng") if ck is not None else None
    resumed = ck is not None
    del ck

    # Segmentador S congelado (no se carga en las ablaciones sin L_seg).
    S = None
    if not a.no_lseg:
        from seg.supervisor import FrozenSegmenter, mask_consistency_loss
        S = FrozenSegmenter(a.s_checkpoint, device)
        n_trainable = sum(p.requires_grad for p in S.parameters())
        assert n_trainable == 0 and not S.training, "S debe estar congelado y en modo evaluación"

    # KID en validación
    inception = kid_loader = None
    if a.kid_every:
        from dsa.kid import InceptionFeatures
        val_ids = read_split_ids(a.splits, "val", "mel" if a.kid_class == "mel" else None)
        kid_ds = LesionDataset(val_ids, a.images_dir, a.masks_dir, dx_map, mirror=False)
        kid_loader = DataLoader(kid_ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
        inception = InceptionFeatures(device)

    # Lote fijo para los mosaicos
    # Sin reflejos ni rotaciones: el mismo lote, con la misma orientación, en todas las ejecuciones.
    fixed_ds = LesionDataset(ids, a.images_dir, a.masks_dir, dx_map, mirror=False, fixed_class=fixed_class)
    fixed_real, fixed_mask, fixed_cls, _ = next(iter(DataLoader(fixed_ds, batch_size=min(8, len(fixed_ds)), shuffle=False)))
    fixed = (fixed_real, fixed_mask, fixed_cls, make_label_map(fixed_mask, fixed_cls),
             torch.randn(fixed_real.shape[0], a.z_dim, generator=torch.Generator().manual_seed(7)))

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config.update(device=str(device), bf16=use_bf16, torch=str(torch.__version__), n_train=len(train_ds),
                  params_G=count_params(G), params_D=count_params(D))
    save_json(a.out_dir / "config.json", config)
    if start_it >= a.iters:
        print(f"[ok] La ejecución ya había llegado a la iteración {start_it}; no hay nada que entrenar.")
    print(f"[info] Etapa {a.stage} | {len(train_ds)} imágenes | G {count_params(G)/1e6:.1f} M, "
          f"D {count_params(D)/1e6:.1f} M parámetros | dispositivo={device} | bf16={use_bf16} | "
          f"ADA={a.ada} | L_seg={'no' if a.no_lseg else a.lambda_seg}")

    fields = ["iter", "kimg", "loss_D_real", "loss_D_fake", "loss_D_lm", "r1", "loss_G_adv", "loss_seg",
              "lambda_seg", "lr_factor", "ada_p", "ada_rt", "ema_decay", "sec_per_iter", "mem_gb"]
    if resumed:
        n_log = truncate_csv(a.out_dir / "train_log.csv", start_it)
        truncate_csv(a.out_dir / "kid_log.csv", start_it)
        print(f"[info] Registros recortados a la iteración {start_it} ({n_log} filas conservadas).")
    log = CsvLogger(a.out_dir / "train_log.csv", fields, append=resumed)
    kid_log = CsvLogger(a.out_dir / "kid_log.csv", ["iter", "kid", "kid_std"], append=resumed)
    events = CsvLogger(a.out_dir / "eventos.csv", ["fecha", "evento", "iter", "detalle"],
                       append=(a.out_dir / "eventos.csv").exists())
    now_s = lambda: datetime.datetime.now().isoformat(timespec="seconds")
    events.log({"fecha": now_s(), "evento": "reanudación" if resumed else "inicio", "iter": start_it,
                "detalle": str(ck_path.name) if resumed else ""})

    def checkpoint(name: str, it: int):
        recompute_bn_stats(G_ema, (to_label(m.to(device), c.to(device)) for _, m, c, _ in bn_loader), a.bn_batches)
        state = {"G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
                 "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(), "iter": int(it), "stage": a.stage,
                 "ada_p": float(pipe.p), "best_kid": float(best_kid), "best_kid_iter": best_kid_it,
                 "ada_state": {"acc": float(ada._acc), "cnt": int(ada._cnt), "it": int(ada._it),
                               "last_rt": float(ada.last_rt)},
                 "rng": get_rng_state(), "saved_at": now_s(), "config": jsonable(config)}
        atomic_torch_save(state, a.out_dir / name, keep_prev=(name == "latest.pt"))
        if name == "latest.pt":
            save_json(a.out_dir / "latest.json", {"iter": int(it), "iters": a.iters, "saved_at": now_s(),
                                                  "best_kid": best_kid if math.isfinite(best_kid) else None,
                                                  "best_kid_iter": best_kid_it})

    if rng_to_restore is not None:
        set_rng_state(rng_to_restore)
    data = infinite(train_loader)
    acc = {k: 0.0 for k in fields[2:8]}
    acc_n, t0 = 0, time.time()
    last_ckpt_t = time.time()
    done = start_it
    try:
        for it in range(start_it, a.iters):

            real, mask, cls, _ = next(data)
            real, mask, cls = real.to(device, non_blocking=True), mask.to(device), cls.to(device)
            label = make_label_map(mask, cls)
            B, _, H, W = real.shape
            # Calentamiento de la tasa de aprendizaje: evita los pasos bruscos de Adam en las primeras
            # iteraciones, cuando la normalización espectral (1 iteración de potencia por paso) no
            # alcanza a seguir cambios rápidos de los pesos y D puede divergir momentáneamente.
            lr_factor = min(1.0, (it + 1) / a.lr_warmup) if a.lr_warmup > 0 else 1.0
            for g in opt_G.param_groups:
                g["lr"] = a.lr_g * lr_factor
            for g in opt_D.param_groups:
                g["lr"] = a.lr_d * lr_factor

            # ---------------- paso de D ----------------
            D.requires_grad_(True)
            with torch.no_grad(), autocast():
                fake = G(label)
            prm = pipe.sample(B, H, W, device)
            real_a, fake_a, label_a = pipe.apply_image(real, prm), pipe.apply_image(fake.float(), prm), pipe.apply_label(label, prm)
            lm = labelmix_masks(label)
            mixed_a = pipe.apply_image(lm * real + (1 - lm) * fake.float(), prm)
            lm_a = pipe.apply_label(lm, prm)
            with autocast():
                d_real, d_fake, d_mixed = D(real_a), D(fake_a), D(mixed_a)
            loss_D_real = n1_loss(d_real, label_a, True)
            loss_D_fake = n1_loss(d_fake, label_a, False)
            loss_D_lm = a.lambda_labelmix * labelmix_loss(d_mixed, d_real, d_fake, lm_a)
            opt_D.zero_grad(set_to_none=True)
            (loss_D_real + loss_D_fake + loss_D_lm).backward()
            r1_val = 0.0
            if a.r1_gamma > 0 and it % a.r1_interval == 0:
                r1 = r1_penalty(D, real_a)
                (r1 * (a.r1_gamma / 2) * a.r1_interval).backward()
                r1_val = r1.item()
            opt_D.step()
            ada.accumulate(torch.sign(realness(d_real.detach())))
            ada.step()

            # ---------------- paso de G ----------------
            D.requires_grad_(False)
            with autocast():
                fake = G(label)
            prm_g = pipe.sample(B, H, W, device)
            with autocast():
                d_out = D(pipe.apply_image(fake, prm_g))
            loss_G_adv = n1_loss(d_out, pipe.apply_label(label, prm_g), True)
            lam = a.lambda_seg * (min(1.0, (it + 1) / a.lseg_warmup) if a.lseg_warmup > 0 else 1.0)
            if S is not None:
                with autocast():
                    loss_seg = mask_consistency_loss(S, fake, mask)  # imagen SIN aumentar; S congelado
            else:
                loss_seg, lam = torch.zeros((), device=device), 0.0
            opt_G.zero_grad(set_to_none=True)
            (loss_G_adv + lam * loss_seg).backward()
            opt_G.step()
            # Calentamiento del EMA (como en StyleGAN2-ADA): el decaimiento empieza bajo y sube
            # hasta ema_decay (~9,000 iteraciones para 0.999). No afecta al entrenamiento largo
            # y hace interpretable G_ema en corridas cortas.
            ema_decay = min(a.ema_decay, (1 + it) / (10 + it)) if a.ema_warmup else a.ema_decay
            update_ema(G_ema, G, ema_decay)

            # ---------------- registro ----------------
            for k, v in zip(fields[2:8], [loss_D_real, loss_D_fake, loss_D_lm, r1_val, loss_G_adv, loss_seg]):
                acc[k] += v.item() if torch.is_tensor(v) else float(v)
            acc_n += 1
            done = it + 1
            if done % a.log_every == 0 or done == a.iters:
                dt = (time.time() - t0) / acc_n
                mem = (torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else
                       torch.mps.current_allocated_memory() / 1e9 if device.type == "mps" else 0.0)
                row = {"iter": done, "kimg": done * a.batch_size / 1000, **{k: v / acc_n for k, v in acc.items()},
                       "lambda_seg": lam, "lr_factor": lr_factor, "ada_p": pipe.p, "ada_rt": ada.last_rt, "ema_decay": ema_decay, "sec_per_iter": dt, "mem_gb": mem}
                row["r1"] = acc["r1"] / max(1, math.ceil(acc_n / a.r1_interval))
                log.log(row)
                if not all(math.isfinite(v.item()) for v in (loss_D_real, loss_D_fake, loss_G_adv)):
                    print("[error] Pérdida no finita; se detiene el entrenamiento.", file=sys.stderr)
                    checkpoint("nonfinite.pt", done)
                    events.log({"fecha": now_s(), "evento": "pérdida no finita", "iter": done, "detalle": ""})
                    sys.exit(3)
                print(f"it {done:7d} | D real {row['loss_D_real']:.3f} fake {row['loss_D_fake']:.3f} "
                      f"LM {row['loss_D_lm']:.3f} | G adv {row['loss_G_adv']:.3f} seg {row['loss_seg']:.3f} "
                      f"(λ={lam:.2f}) | p={pipe.p:.3f} | {dt:.2f} s/it")
                acc = {k: 0.0 for k in acc}
                acc_n, t0 = 0, time.time()
            if a.sample_every and (done % a.sample_every == 0 or done == a.iters):
                recompute_bn_stats(G_ema, (to_label(m.to(device), c.to(device)) for _, m, c, _ in bn_loader), a.bn_batches)
                save_samples(a.out_dir / "samples" / f"it{done:07d}.png", G, G_ema, fixed, device)
            if a.kid_every and (done % a.kid_every == 0 or done == a.iters):
                recompute_bn_stats(G_ema, (to_label(m.to(device), c.to(device)) for _, m, c, _ in bn_loader), a.bn_batches)
                k, ks = compute_kid(G_ema, inception, kid_loader, device, autocast, a.kid_n)
                kid_log.log({"iter": done, "kid": k, "kid_std": ks})
                print(f"[kid] it {done}: KID = {k:.5f} ± {ks:.5f}")
                if k < best_kid:
                    best_kid, best_kid_it = k, done
                    checkpoint("best_kid.pt", done)
                    save_json(a.out_dir / "best_kid.json", {"iter": done, "kid": k, "kid_std": ks, "saved_at": now_s()})
                    print(f"[kid] Nuevo mejor modelo (best_kid.pt) en la iteración {done}.")
            by_time = a.ckpt_minutes > 0 and (time.time() - last_ckpt_t) >= a.ckpt_minutes * 60
            if done % a.ckpt_every == 0 or done == a.iters or by_time:
                checkpoint("latest.pt", done)
                last_ckpt_t = time.time()

    except KeyboardInterrupt:
        print(f"\n[info] Interrumpido por el usuario; guardando latest.pt en la iteración {done}...")
        if done > start_it:
            checkpoint("latest.pt", done)
        events.log({"fecha": now_s(), "evento": "interrupción", "iter": done, "detalle": "Ctrl+C"})
        sys.exit(130)

    save_json(a.out_dir / "summary.json", {"iters": a.iters, "best_kid": best_kid if math.isfinite(best_kid) else None,
                                            "best_kid_iter": best_kid_it, "final_ada_p": pipe.p,
                                            "finished_at": now_s()})
    events.log({"fecha": now_s(), "evento": "fin", "iter": a.iters, "detalle": ""})
    print(f"[ok] Entrenamiento terminado. Checkpoints en {a.out_dir}")


if __name__ == "__main__":
    main()
