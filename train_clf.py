#!/usr/bin/env python3
"""
Fase D. Clasificador ResNet-50 binario (melanoma frente a no melanoma).

Configuraciones del plan (todas con la misma receta, salvo lo indicado):
  D1  referencia sin corrección del desbalance
  D2  sobremuestreo balanceado (--balance sampler)
  D3  pérdida focal con alfa inverso a la frecuencia de clase (--loss focal)
  D4  + 1,000 melanomas sintéticos de B3      (--synth ... --synth-n 1000)
  D5  + 2,500 melanomas sintéticos de B3      (--synth-n 2500)
  D6  + 3,923 melanomas sintéticos de B3      (--synth-n 3923; 785 + 3,923 = 4,708 = nevos)
  D7  igual que la mejor de D4 a D6, con imágenes de B4 (sin Lseg)
  D8  igual que la mejor de D4 a D6, con imágenes de B5 (sin ADA)

Receta común: ResNet-50 preentrenada en ImageNet, una salida (logit), AdamW (lr 1e-4,
wd 1e-4), coseno por iteración, 30 épocas, lote 32, bf16 en CUDA, entrada 256 x 256 con
normalización de ImageNet. Aumento en GPU: reflejo, rotación de 90° y variación leve de
brillo, contraste y saturación. Se conserva la época con mayor AUC en la validación de
HAM10000; el umbral de decisión es el de Youden en esa misma validación.

Las imágenes se cargan una vez en memoria (uint8) y se guardan en --cache-dir, de modo
que las 40 ejecuciones de la fase D no vuelven a leer miles de PNG de OneDrive.

Reanudación: latest.pt se guarda de forma atómica al final de cada época. Si la ejecución
se interrumpe (corte de luz, Ctrl+C), al relanzar el mismo comando continúa en la época
siguiente. El orden de las muestras y el aumento de cada época dependen solo de la semilla
y del número de época, así que la reanudación no altera la secuencia de datos.
Si ya existe summary.json, la ejecución se omite (use --force para repetirla).

Salidas en <out-root>/<name>_s<seed>/:
  log.csv            pérdida de entrenamiento y AUC de validación por época
  best.pt            pesos de la mejor época (AUC de validación)
  latest.pt          estado completo para reanudar
  predictions.csv    dataset, id, etiqueta y probabilidad de melanoma por imagen (val, test, ph2, derm7pt)
  synth_used.txt     imágenes sintéticas usadas (si las hay)
  summary.json       configuración, mejor época, umbral y métricas por conjunto

Ejemplos:
  python train_clf.py --name D1 --seed 0 --bf16
  python train_clf.py --name D2 --seed 0 --balance sampler --bf16
  python train_clf.py --name D3 --seed 0 --loss focal --bf16
  python train_clf.py --name D6 --seed 0 --bf16 --synth-n 3923 \
      --synth synth/B3_s0_mel synth/B3_s1_mel synth/B3_s2_mel
"""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dsa.clf_metrics import auc as auc_score, binary_metrics, youden_threshold
from dsa.utils import atomic_torch_save, prev_path, resolve_device, save_json, seed_everything

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 256

# Argumentos que definen el experimento: si cambian al reanudar, se detiene con código 4.
KEY_ARGS = ("name", "seed", "balance", "loss", "focal_gamma", "synth", "synth_n", "synth_select_seed",
            "epochs", "batch_size", "lr", "weight_decay", "pretrained", "bf16", "splits")


# ----------------------------------------------------------------------------- argumentos
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Configuración (D1, D2, ...). La carpeta será <name>_s<seed>")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=Path("runs_clf"))
    # datos
    p.add_argument("--images-dir", type=Path, default=Path("data/HAM10000/processed/with_masks/images"))
    p.add_argument("--splits", type=Path, default=Path("splits/ham10000_lesion_seed0.csv"))
    p.add_argument("--ph2-dir", type=Path, default=Path("data/PH2Dataset/processed/images"))
    p.add_argument("--ph2-labels", type=Path, default=Path("data/PH2Dataset/PH2_dataset.txt"))
    p.add_argument("--derm7pt-dir", type=Path, default=Path("data/derm7pt/processed/images"))
    p.add_argument("--derm7pt-labels", type=Path, default=Path("data/derm7pt/processed/labels.csv"))
    p.add_argument("--no-external", action="store_true", help="No evaluar en PH2 ni Derm7pt")
    p.add_argument("--cache-dir", type=Path, default=Path("cache_clf"))
    # desbalance
    p.add_argument("--balance", choices=["none", "sampler"], default="none",
                   help="sampler: sobremuestreo balanceado por clase (D2), mismo número de muestras por época")
    p.add_argument("--loss", choices=["bce", "focal"], default="bce")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    # sintéticas
    p.add_argument("--synth", type=Path, nargs="*", default=[],
                   help="Carpetas de generate.py (con manifest.csv); se toma el mismo número de cada una")
    p.add_argument("--synth-n", type=int, default=0, help="Número total de melanomas sintéticos que se añaden")
    p.add_argument("--synth-select-seed", type=int, default=0,
                   help="Semilla de la selección de sintéticas; fija entre semillas del clasificador, "
                        "de modo que 1,000 ⊂ 2,500 ⊂ 3,923")
    # entrenamiento
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--bf16", action="store_true", help="Precisión mixta bf16 (solo CUDA)")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                   help="Pesos aleatorios (solo para pruebas)")
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--force", action="store_true", help="Repetir aunque exista summary.json (borra el estado)")
    return p.parse_args(argv)


# ----------------------------------------------------------------------------- etiquetas
def read_ham_split(splits_csv: Path, split: str) -> Tuple[List[str], np.ndarray]:
    with open(splits_csv, newline="", encoding="utf-8") as f:
        rows = sorted((r["image_id"], r["dx"]) for r in csv.DictReader(f) if r["split"] == split)
    if not rows:
        raise ValueError(f"La partición '{split}' está vacía en {splits_csv}")
    return [r[0] for r in rows], np.array([int(r[1] == "mel") for r in rows], dtype=np.int64)


def read_ph2_labels(path: Path) -> Dict[str, int]:
    """
    PH2_dataset.txt: tabla con separador «||». Columna «Clinical Diagnosis»:
    0 = nevo común, 1 = nevo atípico, 2 = melanoma. Devuelve {IMDxxx: 1 si melanoma}.
    """
    header, labels = None, {}
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if "||" not in ln:
                continue
            cells = [c.strip() for c in ln.strip().split("||")]
            if header is None and any(c.lower() == "clinical diagnosis" for c in cells):
                header = [c.lower() for c in cells]
                i_name, i_cd = header.index("name"), header.index("clinical diagnosis")
                continue
            if header is None or len(cells) <= max(i_name, i_cd):
                continue
            name = cells[i_name]
            if re.fullmatch(r"IMD\d+", name):
                try:
                    cd = int(cells[i_cd])
                except ValueError:
                    raise ValueError(f"PH2: diagnóstico clínico no numérico en {name}: '{cells[i_cd]}'")
                if cd not in (0, 1, 2):
                    raise ValueError(f"PH2: diagnóstico clínico fuera de rango en {name}: {cd}")
                labels[name] = int(cd == 2)
    if header is None:
        raise ValueError(f"No se encontró la columna 'Clinical Diagnosis' en {path}")
    return labels


def read_derm7pt_labels(path: Path) -> Dict[str, int]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: int(r["melanoma"]) for r in csv.DictReader(f)}


def external_set(images_dir: Path, labels: Dict[str, int], name: str) -> Tuple[List[str], np.ndarray]:
    have = {p.stem for p in images_dir.glob("*.png")}
    ids = sorted(i for i in labels if i in have)
    missing = sorted(set(labels) - have)
    if missing:
        print(f"[aviso] {name}: {len(missing)} imágenes con etiqueta sin PNG (p. ej. {missing[:3]})")
    if not ids:
        raise FileNotFoundError(f"{name}: ninguna imagen de la lista en {images_dir}")
    return ids, np.array([labels[i] for i in ids], dtype=np.int64)


def select_synth(dirs: List[Path], n_total: int, select_seed: int) -> List[Path]:
    """
    Toma n_total imágenes repartidas por igual entre las carpetas (el resto, una más en las
    primeras). Dentro de cada carpeta se usa una permutación fija con select_seed y se toma
    un prefijo, de modo que una selección pequeña está contenida en una mayor.
    """
    if n_total <= 0:
        return []
    if not dirs:
        raise ValueError("--synth-n > 0 requiere --synth")
    base, extra = divmod(n_total, len(dirs))
    chosen = []
    for k, d in enumerate(dirs):
        man = d / "manifest.csv"
        if not man.exists():
            raise FileNotFoundError(f"Falta {man} (salida de generate.py)")
        with open(man, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["class"] == "mel"]
        files = sorted(r["file"] for r in rows)
        need = base + (1 if k < extra else 0)
        if need > len(files):
            raise ValueError(f"{d}: se piden {need} melanomas sintéticos y hay {len(files)}")
        perm = np.random.default_rng(select_seed).permutation(len(files))
        chosen += [d / "images" / files[i] for i in perm[:need]]
    return chosen


# ----------------------------------------------------------------------------- imágenes en memoria
def load_images(paths: List[Path], cache_dir: Path, tag: str) -> torch.Tensor:
    """(N, 3, 256, 256) uint8 RGB. Cache en disco por lista de rutas y fecha de modificación."""
    h = hashlib.sha1()
    for p in paths:
        st = p.stat()
        h.update(f"{p.as_posix()}|{st.st_size}|{int(st.st_mtime)}\n".encode())
    cache = cache_dir / f"{tag}_{h.hexdigest()[:16]}.npy"
    if cache.exists():
        try:
            arr = np.load(cache, mmap_mode=None)
            if arr.shape == (len(paths), 3, IMG_SIZE, IMG_SIZE) and arr.dtype == np.uint8:
                print(f"[datos] {tag}: {len(paths)} imágenes desde la caché")
                return torch.from_numpy(arr)
        except Exception as e:
            print(f"[aviso] Caché ilegible ({type(e).__name__}); se reconstruye {cache.name}")
    arr = np.empty((len(paths), 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    t0 = time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        arr[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        if (i + 1) % 500 == 0 or i + 1 == len(paths):
            print(f"\r[datos] {tag}: {i + 1}/{len(paths)} imágenes leídas ({time.time() - t0:.0f} s)", end="", flush=True)
    print()
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(cache)
    return torch.from_numpy(arr)


# ----------------------------------------------------------------------------- modelo y aumento
def build_model(pretrained: bool) -> nn.Module:
    from torchvision.models import ResNet50_Weights, resnet50
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def augment_params(n: int, g: torch.Generator) -> Dict[str, torch.Tensor]:
    """Parámetros del aumento en CPU con un generador propio (reproducibles al reanudar)."""
    return {
        "flip": torch.rand(n, generator=g) < 0.5,
        "rot": torch.randint(0, 4, (n,), generator=g),
        "bright": 1.0 + (torch.rand(n, generator=g) * 2 - 1) * 0.10,
        "contrast": 1.0 + (torch.rand(n, generator=g) * 2 - 1) * 0.10,
        "sat": 1.0 + (torch.rand(n, generator=g) * 2 - 1) * 0.10,
    }


def apply_augment(x: torch.Tensor, prm: Dict[str, torch.Tensor]) -> torch.Tensor:
    """x en [0, 1], (N, 3, H, W) en el dispositivo. Reflejo, rotación de 90° y color leve."""
    dev = x.device
    flip = prm["flip"].to(dev).view(-1, 1, 1, 1)
    x = torch.where(flip, x.flip(3), x)
    rot = prm["rot"].to(dev)
    out = x.clone()
    for k in (1, 2, 3):
        sel = rot == k
        if sel.any():
            out[sel] = torch.rot90(x[sel], k, dims=(2, 3))
    x = out
    x = x * prm["bright"].to(dev).view(-1, 1, 1, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    mean = gray.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * prm["contrast"].to(dev).view(-1, 1, 1, 1) + mean
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = gray + (x - gray) * prm["sat"].to(dev).view(-1, 1, 1, 1)
    return x.clamp_(0.0, 1.0)


class Normalizer:
    def __init__(self, device):
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        return ((x01 - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


def focal_loss(logits, y, alpha_pos: float, gamma: float) -> torch.Tensor:
    """Pérdida focal binaria (Lin et al., 2017) con alfa por clase."""
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * y + (1 - p) * (1 - y)
    a_t = alpha_pos * y + (1 - alpha_pos) * (1 - y)
    return (a_t * (1 - p_t).pow(gamma) * ce).mean()


@torch.no_grad()
def predict(model, imgs_u8: torch.Tensor, device, norm: Normalizer, bs: int, amp: bool) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(imgs_u8), bs):
        x = imgs_u8[i:i + bs].to(device, non_blocking=True).float().div_(255.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(torch.sigmoid(model(norm(x)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy().astype(np.float64)


# ----------------------------------------------------------------------------- reanudación
def load_latest(run_dir: Path):
    best = None
    for p in (run_dir / "latest.pt", run_dir / "latest.pt.tmp", prev_path(run_dir / "latest.pt")):
        if not p.exists() or p.stat().st_size == 0:
            continue
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[aviso] No se pudo leer {p.name} ({type(e).__name__}); se ignora.")
            continue
        if isinstance(ck, dict) and "epoch" in ck and "model" in ck:
            if best is None or ck["epoch"] > best["epoch"]:
                best = ck
    return best


def key_config(a) -> Dict:
    return {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
            for k, v in vars(a).items() if k in KEY_ARGS}


# ----------------------------------------------------------------------------- principal
def main(argv=None):
    a = parse_args(argv)
    run_dir = a.out_root / f"{a.name}_s{a.seed}"
    if (run_dir / "summary.json").exists() and not a.force:
        print(f"[omitida] {run_dir} ya tiene summary.json")
        return 0
    if a.force and run_dir.exists():
        for f in ("latest.pt", "latest_prev.pt", "latest.pt.tmp", "best.pt", "summary.json", "log.csv"):
            (run_dir / f).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(a.device)
    amp = bool(a.bf16 and device.type == "cuda")
    if a.bf16 and not amp:
        print("[aviso] --bf16 solo se aplica en CUDA; se entrena en fp32")
    seed_everything(a.seed)
    torch.backends.cudnn.benchmark = True

    # --- datos
    tr_ids, tr_y = read_ham_split(a.splits, "train")
    va_ids, va_y = read_ham_split(a.splits, "val")
    te_ids, te_y = read_ham_split(a.splits, "test")
    missing = [i for i in tr_ids + va_ids + te_ids if not (a.images_dir / f"{i}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} imágenes de HAM10000 no están en {a.images_dir} (p. ej. {missing[:3]})")
    synth_paths = select_synth(a.synth, a.synth_n, a.synth_select_seed)
    if synth_paths and a.balance != "none":
        print("[aviso] Se combinan sintéticas con sobremuestreo; el plan no lo contempla")

    X_tr = load_images([a.images_dir / f"{i}.png" for i in tr_ids], a.cache_dir, "ham_train")
    X_va = load_images([a.images_dir / f"{i}.png" for i in va_ids], a.cache_dir, "ham_val")
    X_te = load_images([a.images_dir / f"{i}.png" for i in te_ids], a.cache_dir, "ham_test")
    eval_sets = {"val": (va_ids, va_y, X_va), "test": (te_ids, te_y, X_te)}
    if not a.no_external:
        ph_ids, ph_y = external_set(a.ph2_dir, read_ph2_labels(a.ph2_labels), "PH2")
        d7_ids, d7_y = external_set(a.derm7pt_dir, read_derm7pt_labels(a.derm7pt_labels), "Derm7pt")
        eval_sets["ph2"] = (ph_ids, ph_y, load_images([a.ph2_dir / f"{i}.png" for i in ph_ids], a.cache_dir, "ph2"))
        eval_sets["derm7pt"] = (d7_ids, d7_y, load_images([a.derm7pt_dir / f"{i}.png" for i in d7_ids],
                                                          a.cache_dir, "derm7pt"))
    if synth_paths:
        X_sy = load_images(synth_paths, a.cache_dir, "synth")
        X_tr = torch.cat([X_tr, X_sy])
        tr_y = np.concatenate([tr_y, np.ones(len(synth_paths), dtype=np.int64)])
        (run_dir / "synth_used.txt").write_text("\n".join(p.as_posix() for p in synth_paths) + "\n", encoding="utf-8")
    Y_tr = torch.from_numpy(tr_y).float()
    n_tr, n_pos = len(tr_y), int(tr_y.sum())
    print(f"[datos] entrenamiento {n_tr} ({n_pos} melanomas, {len(synth_paths)} sintéticos) | "
          + " | ".join(f"{k} {len(v[0])} ({int(v[1].sum())} mel)" for k, v in eval_sets.items()))

    # --- modelo y optimización
    model = build_model(a.pretrained).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = n_tr // a.batch_size
    total_steps = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    norm = Normalizer(device)
    alpha_pos = (n_tr - n_pos) / n_tr   # alfa inverso a la frecuencia: peso de la clase minoritaria
    class_w = torch.where(Y_tr > 0.5, 1.0 / n_pos, 1.0 / (n_tr - n_pos)).double()

    start_epoch, best_auc, best_epoch, history = 0, -1.0, -1, []
    cfg = key_config(a)
    ck = load_latest(run_dir)
    if ck is not None:
        if ck.get("config") != cfg:
            diff = {k: (ck.get("config", {}).get(k), cfg[k]) for k in cfg if ck.get("config", {}).get(k) != cfg[k]}
            print(f"[error] {run_dir} tiene un estado con otra configuración: {diff}. Use --force o otra carpeta.")
            return 4
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best_auc, best_epoch, history = ck["epoch"], ck["best_auc"], ck["best_epoch"], ck["history"]
        print(f"[reanuda] época {start_epoch + 1} de {a.epochs} (mejor AUC val {best_auc:.4f} en la época {best_epoch})")

    # --- entrenamiento
    try:
        for ep in range(start_epoch, a.epochs):
            model.train()
            t0 = time.time()
            g = torch.Generator().manual_seed(a.seed * 100_003 + ep)
            if a.balance == "sampler":
                order = torch.multinomial(class_w, n_tr, replacement=True, generator=g)
            else:
                order = torch.randperm(n_tr, generator=g)
            prm = augment_params(n_tr, g)
            loss_sum, seen = 0.0, 0
            for b in range(steps_per_epoch):
                idx = order[b * a.batch_size:(b + 1) * a.batch_size]
                x = X_tr[idx].to(device, non_blocking=True).float().div_(255.0)
                x = apply_augment(x, {k: v[b * a.batch_size:(b + 1) * a.batch_size] for k, v in prm.items()})
                y = Y_tr[idx].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(norm(x)).float().squeeze(1)
                loss = (focal_loss(logits, y, alpha_pos, a.focal_gamma) if a.loss == "focal"
                        else F.binary_cross_entropy_with_logits(logits, y))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(idx)
                seen += len(idx)
                if (b + 1) % 20 == 0 or b + 1 == steps_per_epoch:
                    print(f"\r  época {ep + 1}/{a.epochs}  lote {b + 1}/{steps_per_epoch}  pérdida {loss_sum / seen:.4f}",
                          end="", flush=True)
            p_va = predict(model, X_va, device, norm, a.eval_batch_size, amp)
            v_auc = auc_score(va_y, p_va)
            improved = v_auc > best_auc
            if improved:
                best_auc, best_epoch = v_auc, ep + 1
                atomic_torch_save({"model": model.state_dict(), "epoch": ep + 1, "val_auc": v_auc, "config": cfg},
                                  run_dir / "best.pt")
            row = {"epoch": ep + 1, "train_loss": loss_sum / max(seen, 1), "val_auc": v_auc,
                   "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
            history.append(row)
            atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                               "epoch": ep + 1, "best_auc": best_auc, "best_epoch": best_epoch, "history": history,
                               "config": cfg}, run_dir / "latest.pt", keep_prev=True)
            with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(history)
            print(f"\r  época {ep + 1}/{a.epochs}  pérdida {row['train_loss']:.4f}  AUC val {v_auc:.4f}"
                  f"{'  *' if improved else ''}  ({row['seconds']:.0f} s)" + " " * 10)
    except KeyboardInterrupt:
        print("\n[pausa] Interrumpido; el último estado guardado es el de la época terminada más reciente.")
        return 130

    # --- evaluación final con la mejor época
    best = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    preds = {k: predict(model, X, device, norm, a.eval_batch_size, amp) for k, (_, _, X) in eval_sets.items()}
    thr = youden_threshold(va_y, preds["val"])
    metrics = {k: binary_metrics(eval_sets[k][1], p, thr) for k, p in preds.items()}
    with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "id", "label", "prob"])
        for k, (ids, y, _) in eval_sets.items():
            for i, yy, pp in zip(ids, y, preds[k]):
                w.writerow([k, i, int(yy), f"{pp:.8f}"])
    summary = {"name": a.name, "seed": a.seed, "config": cfg, "best_epoch": best_epoch, "best_val_auc": best_auc,
               "threshold_youden_val": thr, "n_train": n_tr, "n_train_mel": n_pos, "n_synth": len(synth_paths),
               "alpha_pos": alpha_pos if a.loss == "focal" else None,
               "metrics": metrics, "torch": torch.__version__, "device": str(device)}
    save_json(run_dir / "summary.json", summary)
    print(f"[ok] {run_dir}  mejor época {best_epoch}  umbral {thr:.4f}")
    for k, m in metrics.items():
        print(f"     {k:8s} AUC {m['auc']:.4f}  sens {m['sens']:.3f}  espec {m['spec']:.3f}  bal {m['bal_acc']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
