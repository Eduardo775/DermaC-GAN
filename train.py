#!/usr/bin/env python3
"""
Paso 3. Entrena el segmentador.

Corrida A1 (segmentador S, ResUNet++ desde cero):
  python train.py --arch resunetpp \
      --data-dir data/processed/isic2018_train \
      --splits splits/isic2018_S_seed1.csv \
      --out-dir runs/S_resunetpp_seed1 --seed 1 --bf16

Corrida A2 (evaluador independiente E, DeepLabV3+ ResNet-50 preentrenado):
  python train.py --arch deeplabv3plus \
      --data-dir data/processed/isic2018_train \
      --splits splits/isic2018_E_seed2.csv \
      --out-dir runs/E_deeplabv3plus_seed2 --seed 2 --bf16

Ambas corridas usan el mismo protocolo (pérdida, aumentos, optimizador,
criterio de selección); solo cambian la arquitectura, la partición y la semilla.
El mejor modelo se selecciona por mIoU de la lesión en la validación.
"""
import argparse
import contextlib
import hashlib
import math
import platform
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from seg.checkpoint import save_checkpoint
from seg.common import (DEFAULT_NORMALIZATION, IMAGE_SIZE, NORMALIZATIONS, bf16_available,
                        read_csv_rows, resolve_device, save_json, seed_everything, write_csv_rows)
from seg.data import SegmentationDataset
from seg.losses_metrics import BCEDiceLoss, per_image_iou_dice
from seg.models import ARCHITECTURES, build_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", default="resunetpp", choices=ARCHITECTURES)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--normalization", choices=list(NORMALIZATIONS), default=None,
                   help="Por defecto: 'gan' para resunetpp, 'imagenet' para deeplabv3plus")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--lr-patience", type=int, default=10, help="Épocas sin mejora antes de reducir la tasa")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--patience", type=int, default=30, help="Épocas sin mejora antes de detener")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--bf16", action="store_true", help="Precisión mixta bf16 (solo GPU compatible)")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-pretrained", action="store_true",
                   help="No cargar pesos de ImageNet en el encoder de deeplabv3plus")
    return p.parse_args()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_epoch(model, loader, loss_fn, device, autocast_ctx, optimizer=None):
    """Una época de entrenamiento (si hay optimizador) o de validación (si no)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n_samples = 0.0, 0
    ious, dices = [], []
    grad_ctx = contextlib.nullcontext() if training else torch.no_grad()
    with grad_ctx:
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast_ctx():
                logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                iou, dice = per_image_iou_dice(logits, y)
                ious.append(iou.cpu())
                dices.append(dice.cpu())
            total_loss += loss.item() * x.size(0)
            n_samples += x.size(0)
    out = {"loss": total_loss / max(n_samples, 1)}
    if not training:
        out["miou"] = float(torch.cat(ious).mean())
        out["mdice"] = float(torch.cat(dices).mean())
    return out


def main():
    args = parse_args()
    seed_everything(args.seed, args.deterministic)
    device = resolve_device(args.device)
    use_bf16 = args.bf16 and bf16_available(device)
    if args.bf16 and not use_bf16:
        print("[aviso] bf16 no disponible en este dispositivo; se entrena en float32.")
    if device.type == "mps" and args.deterministic:
        print("[aviso] En MPS (Mac) PyTorch no garantiza resultados bit a bit reproducibles.")

    # ---------------- Particiones ----------------
    split_rows = read_csv_rows(args.splits)
    train_ids = [r["id"] for r in split_rows if r["split"] == "train"]
    val_ids = [r["id"] for r in split_rows if r["split"] == "val"]
    if set(train_ids) & set(val_ids):
        raise SystemExit("Las particiones de entrenamiento y validación se solapan.")
    if not train_ids or not val_ids:
        raise SystemExit("La partición de entrenamiento o de validación está vacía.")

    norm_name = args.normalization or DEFAULT_NORMALIZATION[args.arch]
    norm = {"name": norm_name, **NORMALIZATIONS[norm_name]}

    train_ds = SegmentationDataset(args.data_dir, train_ids, norm["mean"], norm["std"], train=True)
    val_ds = SegmentationDataset(args.data_dir, val_ids, norm["mean"], norm["std"], train=False)
    generator = torch.Generator().manual_seed(args.seed)
    loader_kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              generator=generator, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)
    if len(train_loader) == 0:
        raise SystemExit("batch-size mayor que el número de imágenes de entrenamiento.")

    # ---------------- Modelo y optimización ----------------
    model = build_model(args.arch, pretrained_encoder=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor, patience=args.lr_patience, min_lr=args.min_lr)
    loss_fn = BCEDiceLoss()

    def autocast_ctx():
        if use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({
        "image_size": IMAGE_SIZE,
        "normalization": norm,
        "bf16_used": use_bf16,
        "device": str(device),
        "n_params": n_params,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "splits_sha256": sha256_of(args.splits),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "loss": "BCEWithLogits + Dice suave por imagen (pesos 1:1)",
        "selection_metric": "mIoU de la lesión en validación (umbral 0.5)",
    })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.out_dir / "config.json", config)
    print(f"[info] {args.arch}: {n_params / 1e6:.2f} M parámetros | train={len(train_ids)} val={len(val_ids)} "
          f"| dispositivo={device} | bf16={use_bf16} | normalización={norm_name}")

    # ---------------- Entrenamiento ----------------
    log_fields = ["epoch", "train_loss", "val_loss", "val_miou", "val_mdice", "lr", "seconds"]
    log_rows = []
    best_miou, best_epoch, epochs_without_improvement = -math.inf, -1, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, loss_fn, device, autocast_ctx, optimizer)
        va = run_epoch(model, val_loader, loss_fn, device, autocast_ctx)
        scheduler.step(va["miou"])
        lr = optimizer.param_groups[0]["lr"]
        seconds = time.time() - t0

        log_rows.append({"epoch": epoch, "train_loss": round(tr["loss"], 6), "val_loss": round(va["loss"], 6),
                         "val_miou": round(va["miou"], 6), "val_mdice": round(va["mdice"], 6),
                         "lr": lr, "seconds": round(seconds, 1)})
        write_csv_rows(args.out_dir / "train_log.csv", log_rows, log_fields)

        improved = va["miou"] > best_miou + 1e-6
        if improved:
            best_miou, best_epoch, epochs_without_improvement = va["miou"], epoch, 0
            save_checkpoint(args.out_dir / "best.pt", model, args.arch, norm, IMAGE_SIZE, epoch,
                            {"val_miou": va["miou"], "val_mdice": va["mdice"], "val_loss": va["loss"]}, config)
        else:
            epochs_without_improvement += 1
        save_checkpoint(args.out_dir / "last.pt", model, args.arch, norm, IMAGE_SIZE, epoch,
                        {"val_miou": va["miou"], "val_mdice": va["mdice"], "val_loss": va["loss"]}, config)

        print(f"Época {epoch:3d} | train {tr['loss']:.4f} | val {va['loss']:.4f} | "
              f"mIoU {va['miou']:.4f} | mDice {va['mdice']:.4f} | lr {lr:.1e} | {seconds:.0f}s"
              + ("  *" if improved else ""))

        if epochs_without_improvement >= args.patience:
            print(f"[info] Detención temprana: {args.patience} épocas sin mejorar el mIoU de validación.")
            break

    total_hours = sum(r["seconds"] for r in log_rows) / 3600
    save_json(args.out_dir / "summary.json", {
        "best_epoch": best_epoch,
        "best_val_miou": best_miou,
        "epochs_run": len(log_rows),
        "train_hours": round(total_hours, 3),
    })
    print(f"[ok] Mejor época {best_epoch} con mIoU de validación {best_miou:.4f}. "
          f"Tiempo total {total_hours:.2f} h. Checkpoint: {args.out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
