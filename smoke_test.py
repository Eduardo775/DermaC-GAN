#!/usr/bin/env python3
"""
Pruebas de humo de DermaSPADE-ADA (no requieren los datos reales).

Comprueba, en el dispositivo elegido (auto: CUDA > MPS > CPU):
  1. Modelos: formas de salida de G y D; G produce imágenes en [-1, 1].
  2. Condicionamiento c: el mapa semántico tiene 8 canales (fondo + 7 clases) y
     cambiar la clase cambia la imagen generada con la misma máscara y el mismo z.
  3. ADA sincronizado: la imagen y su mapa semántico reciben la misma
     transformación geométrica (siguen alineados); con p = 0 no se modifica nada.
  4. S congelado y L_seg: S no tiene parámetros entrenables, permanece en modo
     evaluación aunque se llame a .train(), sus pesos y estadísticas de
     BatchNorm no cambian tras un paso de optimización, y SIN EMBARGO el
     gradiente de L_seg llega a todos los bloques de G.
  5. Integración: entrenamiento corto de la etapa 1 (ADA fijo p = 0.5, R1,
     LabelMix, L_seg), reanudación, ablación sin L_seg, etapa 2 iniciada desde
     la etapa 1 (ADA adaptativo) y generación con generate.py.

Uso:
  python smoke_test.py                 # todas las pruebas (unos minutos en Mac)
  python smoke_test.py --quick         # solo pruebas 1–4 (segundos)
  python smoke_test.py --device cpu
  python smoke_test.py --s-checkpoint runs/S_resunetpp_seed1/best.pt   # usa el S real en la prueba 4
"""
import argparse
import copy
import csv
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from dsa.augment import AdaController, SyncAugmentPipe
from dsa.data import CLASSES, MEL, SEMANTIC_NC, make_label_map
from dsa.losses import labelmix_masks, n1_loss, r1_penalty, realness
from dsa.models import Discriminator, Generator, init_weights
from dsa.utils import resolve_device, seed_everything

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  [{'OK' if cond else 'FALLA'}] {name}" + (f"  ({detail})" if detail else ""))


def random_masks(n, size=256, seed=0):
    """Máscaras elípticas aleatorias (N, 1, H, W) en {0, 1}."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, 1, size, size), np.float32)
    for i in range(n):
        m = np.zeros((size, size), np.uint8)
        c = tuple(int(v) for v in rng.integers(size // 3, 2 * size // 3, 2))
        ax = tuple(int(v) for v in rng.integers(size // 8, size // 3, 2))
        cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
        out[i, 0] = m
    return torch.from_numpy(out)


def make_dummy_s_checkpoint(path: Path):
    """Checkpoint de ResUNet++ con pesos aleatorios en el mismo formato del bloque 1."""
    from seg.checkpoint import save_checkpoint
    from seg.models import build_model
    torch.manual_seed(0)
    net = build_model("resunetpp")
    # Estadísticas de BN no triviales para detectar si cambian.
    with torch.no_grad():
        net.train()
        net(torch.randn(2, 3, 256, 256))
    save_checkpoint(path, net, "resunetpp", {"name": "gan", "mean": [0.5] * 3, "std": [0.5] * 3}, 256,
                    epoch=0, metrics={}, config={"note": "checkpoint aleatorio para pruebas de humo"})


# ----------------------------------------------------------------------------- 1–2
def test_models(device):
    print("\n1–2. Modelos y condicionamiento por clase")
    G = Generator(SEMANTIC_NC, 64, ch=8).to(device)
    D = Discriminator(SEMANTIC_NC, cd=8).to(device)
    init_weights(G)
    init_weights(D)
    mask = random_masks(2).to(device)
    cls = torch.tensor([MEL, CLASSES.index("nv")], device=device)
    label = make_label_map(mask, cls)
    check("mapa semántico de 8 canales (fondo + 7 clases)", label.shape[1] == 8 == 1 + len(CLASSES))
    check("one-hot exacto", bool((label.sum(1) == 1).all()))
    check("la lesión lleva la etiqueta de su clase", bool((label[0, 1 + MEL] == mask[0, 0]).all()))
    G.eval()
    z = torch.randn(2, 64, device=device)
    with torch.no_grad():
        x = G(label, z)
        y = D(x)
        label_b = make_label_map(mask, torch.tensor([CLASSES.index("bcc")] * 2, device=device))
        x_b = G(label_b, z)
    check("G: salida (N, 3, 256, 256)", tuple(x.shape) == (2, 3, 256, 256), str(tuple(x.shape)))
    check("G: rango [-1, 1]", float(x.abs().max()) <= 1.0)
    check("D: salida (N, 9, 256, 256)", tuple(y.shape) == (2, 9, 256, 256), str(tuple(y.shape)))
    diff = float((x - x_b).abs().mean())
    check("cambiar c modifica la imagen (misma máscara y z)", diff > 0, f"dif. media = {diff:.2e}")


# ----------------------------------------------------------------------------- 3
def test_ada(device):
    print("\n3. ADA sincronizado imagen–mapa semántico")
    torch.manual_seed(1)
    mask = random_masks(16, seed=3).to(device)
    cls = torch.randint(0, 7, (16,), device=device)
    label = make_label_map(mask, cls)
    pipe = SyncAugmentPipe()
    pipe.p = 0.0
    prm = pipe.sample(16, 256, 256, device)
    img = label[:, :3] * 2 - 1
    check("p = 0: imagen y mapa sin cambios",
          torch.equal(pipe.apply_image(img, prm), img) and torch.equal(pipe.apply_label(label, prm), label))

    pipe.p = 1.0
    prm = pipe.sample(16, 256, 256, device)
    # La "imagen" es el propio mapa one-hot (interpolación bilineal); el mapa se transforma con vecino más cercano.
    # Si ambos usan los mismos parámetros, argmax coincide salvo en los bordes de la lesión.
    geo_only = type(prm)(prm.G_inv, None)
    as_img = pipe.apply_image(label * 2 - 1, geo_only)
    lab_a = pipe.apply_label(label, prm)
    agree = float((as_img.argmax(1) == lab_a.argmax(1)).float().mean())
    check("p = 1: imagen y mapa siguen alineados", agree > 0.98, f"concordancia de píxeles = {agree:.4f}")
    moved = float((lab_a.argmax(1) != label.argmax(1)).float().mean())
    check("p = 1: la geometría sí transforma el mapa", moved > 0.01, f"píxeles cambiados = {moved:.3f}")
    check("el mapa transformado sigue siendo one-hot", bool((lab_a.sum(1) == 1).all()))
    # Parámetros distintos (otro muestreo) desalinearían: control negativo.
    prm2 = pipe.sample(16, 256, 256, device)
    agree2 = float((as_img.argmax(1) == pipe.apply_label(label, prm2).argmax(1)).float().mean())
    check("control negativo: con otros parámetros la concordancia baja", agree2 < agree, f"{agree2:.4f}")
    # Color solo en la imagen
    x = torch.rand(16, 3, 256, 256, device=device) * 2 - 1
    col_only = type(prm)(None, prm.C)
    check("el color modifica la imagen y no el mapa",
          not torch.equal(pipe.apply_image(x, col_only), x) and torch.equal(pipe.apply_label(label, col_only), label))
    # Controlador adaptativo
    pipe.p = 0.0
    ada = AdaController(pipe, target=0.6, interval=4, ada_kimg=0.1, batch_size=8)
    for _ in range(8):
        ada.accumulate(torch.ones(8))
        ada.step()
    up = pipe.p
    for _ in range(8):
        ada.accumulate(-torch.ones(8))
        ada.step()
    check("AdaController: p sube si r_t > 0.6 y baja si r_t < 0.6", up > 0 and pipe.p < up, f"p: 0 → {up:.3f} → {pipe.p:.3f}")


# ----------------------------------------------------------------------------- 4
def test_frozen_s(device, s_ckpt: Path):
    print("\n4. S congelado y flujo del gradiente de L_seg")
    from seg.supervisor import FrozenSegmenter, mask_consistency_loss
    S = FrozenSegmenter(s_ckpt, device)
    check("S sin parámetros entrenables", sum(p.requires_grad for p in S.parameters()) == 0)
    check("S en modo evaluación", not S.training and not any(m.training for m in S.modules()))
    holder = nn.ModuleDict({"S": S})
    holder.train()  # p. ej., si S quedara dentro de un módulo que se pone en entrenamiento
    check("S sigue en evaluación tras .train() del contenedor", not any(m.training for m in S.modules()))
    before = {k: v.detach().clone() for k, v in S.state_dict().items()}

    G = Generator(SEMANTIC_NC, 64, ch=8).to(device)
    init_weights(G)
    G.train()
    opt = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.0, 0.999))
    mask = random_masks(2, seed=5).to(device)
    label = make_label_map(mask, torch.tensor([MEL, MEL], device=device))
    fake = G(label)
    fake.retain_grad()
    loss = mask_consistency_loss(S, fake, mask)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    check("L_seg finita", bool(torch.isfinite(loss.detach())), f"L_seg = {loss.item():.4f}")
    check("el gradiente llega a la imagen sintética", fake.grad is not None and float(fake.grad.abs().sum()) > 0)
    no_grad = [n for n, p in G.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    check("el gradiente llega a todos los parámetros de G", not no_grad,
          f"sin gradiente: {no_grad[:3]}" if no_grad else f"{sum(1 for _ in G.parameters())} tensores")
    check("S no acumula gradientes", all(p.grad is None for p in S.parameters()))
    opt.step()
    after = S.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    check("pesos y estadísticas de BN de S intactos tras el paso de G", not changed,
          f"cambiaron: {changed[:3]}" if changed else f"{len(before)} tensores comparados")
    # G mejora la consistencia con la máscara cuando solo se optimiza L_seg (S fijo).
    losses = []
    for _ in range(15):
        l = mask_consistency_loss(S, G(label, torch.zeros(2, 64, device=device)), mask)
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        losses.append(l.item())
    check("optimizar solo L_seg reduce L_seg (S actúa como supervisor)", losses[-1] < losses[0],
          f"{losses[0]:.4f} → {losses[-1]:.4f}")

    # Pérdidas de D: N+1, R1
    D = Discriminator(SEMANTIC_NC, cd=8).to(device)
    init_weights(D)
    x = torch.rand(2, 3, 256, 256, device=device) * 2 - 1
    d = D(x)
    lr, lf = n1_loss(d, label, True), n1_loss(d, label, False)
    r1 = r1_penalty(D, x)
    check("pérdidas N+1 y R1 finitas", all(bool(torch.isfinite(t.detach())) for t in (lr, lf, r1)),
          f"real {lr.item():.3f}, falso {lf.item():.3f}, R1 {r1.item():.2e}")
    lm = labelmix_masks(label)
    check("máscara de LabelMix binaria y constante por región", set(torch.unique(lm).tolist()) <= {0.0, 1.0})
    check("realness: una puntuación por imagen", tuple(realness(d).shape) == (2,))


# ----------------------------------------------------------------------------- 5
def build_fake_dataset(root: Path, n_per_class=6):
    """Mini HAM10000 sintético con la misma estructura de carpetas y archivos que el real."""
    img_dir, msk_dir = root / "images", root / "masks"
    img_dir.mkdir(parents=True)
    msk_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    meta, splits, s1, s2 = [], [], [], []
    k = 0
    for ci, c in enumerate(CLASSES):
        n = n_per_class * (3 if c == "mel" else 1)
        for j in range(n):
            sid = f"ISIC_{k:07d}"
            k += 1
            m = random_masks(1, seed=k)[0, 0].numpy().astype(np.uint8)
            skin = np.array([200, 160, 140]) + rng.integers(-15, 15, 3)
            lesion = np.array([40 + 25 * ci, 30 + 10 * ci, 20 + 5 * ci])
            img = np.where(m[..., None] > 0, lesion, skin).astype(np.float32)
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(img_dir / f"{sid}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(msk_dir / f"{sid}.png"), m * 255)
            split = "val" if j % 4 == 3 else "train"
            meta.append({"lesion_id": f"HAM_{k:07d}", "image_id": sid, "dx": c})
            splits.append({"image_id": sid, "lesion_id": f"HAM_{k:07d}", "dx": c, "split": split})
            if split == "train":
                s1.append(sid)
                if c == "mel":
                    s2.append(sid)
    with open(root / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lesion_id", "image_id", "dx"])
        w.writeheader()
        w.writerows(meta)
    with open(root / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "lesion_id", "dx", "split"])
        w.writeheader()
        w.writerows(splits)
    (root / "stage1.txt").write_text("\n".join(s1) + "\n")
    (root / "stage2.txt").write_text("\n".join(s2) + "\n")
    (root / "stage2_bad.txt").write_text("\n".join(s2 + s1[:1]) + "\n")
    return len(s1), len(s2)


def read_log(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_integration(device, tmp: Path, s_ckpt: Path, with_kid: bool):
    print("\n5. Integración: entrenamiento, reanudación, etapa 2 y generación")
    import generate
    import train_gan
    data = tmp / "data"
    n1, n2 = build_fake_dataset(data)
    common = ["--preset", "mac_smoke", "--images-dir", str(data / "images"), "--masks-dir", str(data / "masks"),
              "--metadata", str(data / "metadata.csv"), "--splits", str(data / "splits.csv"),
              "--s-checkpoint", str(s_ckpt), "--device", str(device), "--num-workers", "0",
              "--batch-size", "2", "--ch-g", "8", "--ch-d", "8", "--bn-batches", "2", "--subset", "0"]
    kid = ["--kid-every", "10", "--kid-n", "8"] if with_kid else ["--kid-every", "0"]
    r1 = tmp / "s1"

    t = time.time()
    train_gan.main(["--stage", "1", "--out-dir", str(r1), "--train-ids", str(data / "stage1.txt"),
                    "--iters", "12", "--ada", "fixed", "--ada-p", "0.5", "--r1-interval", "4", "--lseg-warmup", "8",
                    "--log-every", "4", "--sample-every", "12", "--ckpt-every", "6", *kid, *common])
    rows = read_log(r1 / "train_log.csv")
    check("etapa 1: entrena 12 iteraciones", (r1 / "latest.pt").exists() and rows[-1]["iter"] == "12",
          f"{time.time() - t:.1f} s, {n1} imágenes")
    check("etapa 1: pérdidas finitas", all(np.isfinite(float(r[k])) for r in rows
                                         for k in ("loss_D_real", "loss_D_fake", "loss_G_adv", "loss_seg")))
    check("etapa 1: L_seg activa y λ con incremento lineal",
          float(rows[0]["loss_seg"]) > 0 and float(rows[0]["lambda_seg"]) < float(rows[-1]["lambda_seg"]) == 1.0,
          f"λ: {rows[0]['lambda_seg']} → {rows[-1]['lambda_seg']}")
    check("etapa 1: R1 calculado", any(float(r["r1"]) > 0 for r in rows))
    check("etapa 1: ADA fijo mantiene p = 0.5", all(abs(float(r["ada_p"]) - 0.5) < 1e-9 for r in rows))
    check("etapa 1: mosaico guardado", (r1 / "samples" / "it0000012.png").exists())
    ck = torch.load(r1 / "latest.pt", map_location="cpu", weights_only=True)
    check("checkpoint con G, D, G_ema, optimizadores y estado",
          all(k in ck for k in ("G", "D", "G_ema", "opt_G", "opt_D", "iter", "stage", "ada_p", "config")))
    if with_kid:
        check("KID registrado", len(read_log(r1 / "kid_log.csv")) > 0 and (r1 / "best_kid.pt").exists())

    check("checkpoint con estado aleatorio, de ADA y copia anterior",
          all(k in ck for k in ("rng", "ada_state", "best_kid_iter")) and (r1 / "latest_prev.pt").exists()
          and int(torch.load(r1 / "latest_prev.pt", map_location="cpu", weights_only=True)["iter"]) == 6)

    # Simulación de un corte de luz: latest.pt queda truncado a la mitad y el registro
    # termina con una línea incompleta y bytes nulos.
    raw = (r1 / "latest.pt").read_bytes()
    (r1 / "latest.pt").write_bytes(raw[: len(raw) // 2])
    with open(r1 / "train_log.csv", "ab") as f:
        f.write(b"16,0.03,2.1,2.0" + b"\x00" * 64)
    resume_args = ["--stage", "1", "--out-dir", str(r1), "--train-ids", str(data / "stage1.txt"),
                   "--iters", "16", "--resume", "auto", "--ada", "fixed", "--ada-p", "0.5", "--r1-interval", "4",
                   "--lseg-warmup", "8", "--log-every", "4", "--sample-every", "0", "--ckpt-every", "8",
                   "--kid-every", "0", *common]
    train_gan.main(resume_args)
    rows = read_log(r1 / "train_log.csv")
    its = [int(r["iter"]) for r in rows]
    check("corte de luz: ignora latest.pt dañado y reanuda desde latest_prev.pt (it. 6)", its == [4, 8, 12, 16], str(its))
    ev = read_log(r1 / "eventos.csv")
    check("corte de luz: la reanudación queda en eventos.csv",
          any(e["evento"] == "reanudación" and e["iter"] == "6" and e["detalle"] == "latest_prev.pt" for e in ev))
    ck = torch.load(r1 / "latest.pt", map_location="cpu", weights_only=True)
    check("corte de luz: termina con latest.pt íntegro en la iteración 16", int(ck["iter"]) == 16)

    train_gan.main(resume_args)
    check("--resume auto sobre una ejecución terminada no repite iteraciones",
          [int(r["iter"]) for r in read_log(r1 / "train_log.csv")] == [4, 8, 12, 16])
    try:
        bad = list(resume_args)
        bad[bad.index("--lseg-warmup") + 1] = "4"
        train_gan.main(bad)
        code = 0
    except SystemExit as e:
        code = e.code
    check("--resume auto rechaza argumentos distintos a los del checkpoint (código 4)", code == 4, f"código {code}")

    ra = tmp / "s1_sin_lseg"
    train_gan.main(["--stage", "1", "--out-dir", str(ra), "--train-ids", str(data / "stage1.txt"), "--iters", "4",
                    "--no-lseg", "--log-every", "4", "--sample-every", "0", "--kid-every", "0", *common])
    rows = read_log(ra / "train_log.csv")
    check("ablación sin L_seg (B2/B4): L_seg = 0 y λ = 0",
          float(rows[-1]["loss_seg"]) == 0 and float(rows[-1]["lambda_seg"]) == 0)

    r2 = tmp / "s2"
    train_gan.main(["--stage", "2", "--out-dir", str(r2), "--train-ids", str(data / "stage2.txt"),
                    "--init-from", str(r1 / "latest.pt"), "--iters", "12", "--ada-kimg", "0.02",
                    "--log-every", "4", "--sample-every", "0", "--ckpt-every", "12", "--kid-every", "0", *common])
    rows = read_log(r2 / "train_log.csv")
    ck2 = torch.load(r2 / "latest.pt", map_location="cpu", weights_only=True)
    check("etapa 2: inicia desde la etapa 1 y entrena", ck2["stage"] == 2 and rows[-1]["iter"] == "12",
          f"{n2} melanomas")
    ps = [float(r["ada_p"]) for r in rows]
    check("etapa 2: ADA adaptativo ajusta p", any(p != 0.0 for p in ps), "p = " + ", ".join(f"{p:.3f}" for p in ps))
    try:
        train_gan.main(["--stage", "2", "--out-dir", str(tmp / "bad"), "--train-ids", str(data / "stage2_bad.txt"),
                        "--init-from", str(r1 / "latest.pt"), "--iters", "1", "--kid-every", "0", *common])
        rejected = False
    except ValueError:
        rejected = True
    check("etapa 2: rechaza listas con IDs que no son melanoma", rejected)

    out = tmp / "gen"
    generate.main(["--checkpoint", str(r2 / "latest.pt"), "--masks-dir", str(data / "masks"),
                   "--ids", str(data / "stage2.txt"), "--class", "mel", "--n-per-mask", "2", "--limit", "3",
                   "--out-dir", str(out), "--device", str(device), "--batch-size", "2"])
    pngs = sorted((out / "images").glob("*.png"))
    man = read_log(out / "manifest.csv")
    check("generate.py: 3 máscaras × 2 = 6 imágenes con su manifiesto", len(pngs) == 6 and len(man) == 6)
    im = cv2.imread(str(pngs[0]))
    check("generate.py: imágenes RGB de 256 × 256", im is not None and im.shape == (256, 256, 3))
    # Reproducibilidad: misma semilla => misma imagen
    out2 = tmp / "gen2"
    generate.main(["--checkpoint", str(r2 / "latest.pt"), "--masks-dir", str(data / "masks"),
                   "--ids", str(data / "stage2.txt"), "--class", "mel", "--n-per-mask", "2", "--limit", "3",
                   "--out-dir", str(out2), "--device", str(device), "--batch-size", "2"])
    same = all(np.array_equal(cv2.imread(str(a)), cv2.imread(str(out2 / "images" / a.name))) for a in pngs)
    check("generate.py: reproducible con la misma semilla", same)

    # eval_masks.py con un E aleatorio (DeepLabV3+; requiere segmentation-models-pytorch)
    try:
        import segmentation_models_pytorch  # noqa: F401
    except ImportError:
        print("  [omitido] eval_masks.py: falta segmentation-models-pytorch")
        return
    import eval_masks
    from seg.checkpoint import save_checkpoint
    from seg.models import build_model
    e_ckpt = tmp / "E_random.pt"
    save_checkpoint(e_ckpt, build_model("deeplabv3plus", pretrained_encoder=False), "deeplabv3plus",
                    {"name": "imagenet", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, 256,
                    epoch=0, metrics={}, config={"note": "checkpoint aleatorio para pruebas de humo"})
    ev = tmp / "eval"
    common_ev = ["--e-checkpoint", str(e_ckpt), "--s-checkpoint", str(s_ckpt), "--images-dir", str(data / "images"),
                 "--masks-dir", str(data / "masks"), "--metadata", str(data / "metadata.csv"),
                 "--splits", str(data / "splits.csv"), "--device", str(device), "--batch-size", "4", "--n-boot", "200"]
    eval_masks.main(["--real", "--checkpoints", f"s1={r1 / 'latest.pt'}", f"s2={r2 / 'latest.pt'}",
                     "--out-dir", str(ev), *common_ev])
    import json
    summ = json.loads((ev / "summary.json").read_text())
    n_val = sum(1 for r in read_log(data / "splits.csv") if r["split"] == "val")
    per = read_log(ev / "per_image.csv")
    check("eval_masks.py: 3 ejecuciones × máscaras de validación", len(per) == 3 * n_val, f"{len(per)} filas")
    check("eval_masks.py: IoU en [0, 1] y diferencia pareada calculada",
          all(0 <= float(r["iou_E"]) <= 1 for r in per) and "s2" in summ["paired_vs_first"])
    ev2 = tmp / "eval2"
    eval_masks.main(["--checkpoints", f"s1={r1 / 'latest.pt'}", "--out-dir", str(ev2), *common_ev])
    a1 = [r["iou_E"] for r in per if r["run"] == "s1"]
    a2 = [r["iou_E"] for r in read_log(ev2 / "per_image.csv")]
    check("eval_masks.py: reproducible (mismo z por máscara)", a1 == a2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="Omitir la prueba de integración")
    p.add_argument("--with-kid", action="store_true", help="Incluir KID (descarga Inception v3, ~100 MB)")
    p.add_argument("--s-checkpoint", type=Path, default=None, help="S real; por defecto, uno aleatorio")
    p.add_argument("--keep", action="store_true", help="Conservar la carpeta temporal")
    a = p.parse_args()
    seed_everything(0)
    device = resolve_device(a.device)
    print(f"Dispositivo: {device} | PyTorch {torch.__version__}")
    tmp = Path(tempfile.mkdtemp(prefix="dsa_smoke_"))
    try:
        s_ckpt = a.s_checkpoint
        if s_ckpt is None:
            s_ckpt = tmp / "S_random.pt"
            make_dummy_s_checkpoint(s_ckpt)
        test_models(device)
        test_ada(device)
        test_frozen_s(device, s_ckpt)
        if not a.quick:
            test_integration(device, tmp, s_ckpt, a.with_kid)
    finally:
        if a.keep:
            print(f"\nArchivos de prueba en {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nResultado: {len(PASSED)} pruebas superadas, {len(FAILED)} fallidas.")
    if FAILED:
        print("Fallidas: " + "; ".join(FAILED))
        sys.exit(1)


if __name__ == "__main__":
    main()
