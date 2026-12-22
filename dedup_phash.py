#!/usr/bin/env python3
"""
Detección de imágenes duplicadas entre los conjuntos de ENTRENAMIENTO y los
conjuntos de PRUEBA EXTERNA: búsqueda con hash perceptual (pHash) y
verificación por correlación de textura y correspondencias de puntos (ORB).

Por qué: ISIC 2018, HAM10000, PH2 y Derm7pt provienen en parte de archivos
clínicos que se han redistribuido. Si una misma lesión aparece en
entrenamiento y en prueba externa, la evaluación externa queda contaminada.

Método:
  * pHash de 64 bits (DCT de la imagen en gris a 32x32; se conservan los 8x8
    coeficientes de baja frecuencia y se binarizan respecto a su mediana).
  * Se calcula sobre las imágenes YA preprocesadas (256x256), igual para todos.
  * Para tolerar reflexiones, rotaciones y recortes, cada imagen de prueba se
    compara en sus 8 orientaciones y en 3 niveles de acercamiento central
    (1.0, 1.2, 1.4) contra los mismos 3 niveles de cada imagen de entrenamiento,
    y se toma la distancia mínima.
  * Etapa 1 (búsqueda): pares con distancia de Hamming <= --review-threshold (10).
    El pHash solo resume la composición global; en dermatoscopia casi todas las
    imágenes tienen "mancha oscura central sobre piel clara", por lo que por sí
    solo produce muchos falsos positivos.
  * Etapa 2 (verificación): correlación de Pearson entre las texturas finas de
    las imágenes (recorte central, 96x96, filtro pasa-banda, mejor de 8
    orientaciones). Para copias recortadas o reescaladas, se estima la
    transformación con puntos ORB y RANSAC, se alinea la imagen y se mide de
    nuevo la correlación de textura solo en la región central (sin marcos,
    reglas ni esquinas, que generan correspondencias falsas). Se confirma un
    duplicado si r >= --corr-threshold (0.95) o si la correlación tras alinear
    es >= --aligned-threshold (0.90).

  python dedup_phash.py \
      --train isic2018=data/ISIC2018/processed/ISIC2018_train \
              ham10000=data/HAM10000/processed/with_masks \
      --test  ph2=data/PH2Dataset/processed \
              derm7pt=data/derm7pt/processed \
      --out-dir results/dedup

Salida (en --out-dir):
  candidatos.csv                  pares candidatos con su distancia y correlación
  duplicados_XX.png               pares confirmados (prueba | entrenamiento)
  frontera_XX.png                 pares justo por debajo del umbral (control)
  excluir_<conjunto_prueba>.txt   IDs de prueba con duplicado confirmado
  resumen.json
Después de revisar los mosaicos, los archivos excluir_*.txt pueden editarse a mano.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def phash_bits(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    med = np.median(dct[1:])  # se excluye la componente continua
    return (dct > med)


def pack(bits: np.ndarray) -> np.uint64:
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def orientations(gray):
    out = []
    for flip in (False, True):
        g = cv2.flip(gray, 1) if flip else gray
        for k in range(4):
            out.append(np.rot90(g, k))
    return out


def load_set(spec: str):
    name, path = spec.split("=", 1)
    path = Path(path)
    idx = path / "index.csv"
    if idx.exists():
        ids = [r["id"] for r in csv.DictReader(open(idx, encoding="utf-8")) if r.get("status", "ok") == "ok"]
    else:
        ids = sorted(p.stem for p in (path / "images").glob("*.png"))
    return name, path, ids


ZOOMS = (1.0, 1.2, 1.4)  # recortes centrales: detectan copias recortadas/ampliadas


def zoom_center(g: np.ndarray, z: float) -> np.ndarray:
    if z == 1.0:
        return g
    h, w = g.shape[:2]
    ch, cw = int(round(h / z)), int(round(w / z))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(g[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)


def hashes(path: Path, ids, all_orient: bool):
    """pHash de cada imagen en varios niveles de acercamiento (y, para las de
    prueba, en sus 8 orientaciones). Devuelve (n, n_variantes)."""
    H = []
    for sid in ids:
        g = cv2.imread(str(path / "images" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise SystemExit(f"No se pudo leer {path / 'images' / (sid + '.png')}")
        variants = []
        for z in ZOOMS:
            gz = zoom_center(g, z)
            if all_orient:
                variants += [pack(phash_bits(np.ascontiguousarray(o))) for o in orientations(gz)]
            else:
                variants.append(pack(phash_bits(gz)))
        H.append(variants)
    return np.array(H, dtype=np.uint64)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x: np.ndarray) -> np.ndarray:
    """Número de bits en 1 de cada entero de 64 bits (tabla de 256 entradas)."""
    return _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1, dtype=np.uint16)


def signature(path: Path, sid: str) -> np.ndarray:
    """Firma para verificar: recorte central del 80 % (evita marcos y viñeteado),
    96x96 en gris y filtro pasa-banda (diferencia de gaussianas). El filtro quita
    la composición global (mancha central, viñeteado, tono de piel), que comparten
    casi todas las imágenes dermatoscópicas, y deja la textura fina propia de cada
    imagen; dos copias de la misma imagen conservan esa textura, dos lesiones
    distintas no."""
    img = cv2.imread(str(path / "images" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape[:2]
    m = int(0.1 * min(h, w))
    g = cv2.resize(img[m:h - m, m:w - m], (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    band = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 6.0)
    return (band - band.mean()) / (band.std() + 1e-6)


def verify_corr(sig_test: np.ndarray, sig_train: np.ndarray) -> float:
    """Correlación de Pearson máxima entre la firma de entrenamiento y las 8
    orientaciones de la firma de prueba. Una copia de la misma imagen da > 0.95;
    dos lesiones distintas con composición parecida suelen quedar muy por debajo."""
    best = -1.0
    b = sig_train.ravel()
    for flip in (False, True):
        g = sig_test[:, ::-1] if flip else sig_test
        for k in range(4):
            a = np.rot90(g, k).ravel()
            best = max(best, float(np.dot(a, b) / a.size))
    return best


_ORB = None


def orb_features(path: Path, sid: str):
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=800)
    g = cv2.imread(str(path / "images" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    return _ORB.detectAndCompute(g, None)


def orb_match(fa, fb):
    """Número de correspondencias ORB geométricamente consistentes (RANSAC con
    transformación de similitud: rotación, escala, traslación y reflexión no
    incluida). Detecta copias recortadas o reescaladas que la correlación no
    alinea. Dos lesiones distintas rara vez superan unas pocas decenas."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0, None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for pair in matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return 0, None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return (int(mask.sum()) if mask is not None else 0), M


def band(g: np.ndarray) -> np.ndarray:
    g = g.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 6.0)


def aligned_corr(path_a: Path, ida: str, flip: bool, path_b: Path, idb: str, M) -> float:
    """Correlación de textura DESPUÉS de alinear la imagen de prueba con la de
    entrenamiento usando la transformación estimada por ORB. Se mide solo en la
    región central (sin marcos, reglas ni esquinas) que ambas imágenes cubren.
    Si las correspondencias provienen de un marco o una regla compartidos, la
    lesión no queda alineada y la correlación es baja; si es la misma imagen
    recortada o reescalada, la correlación es alta."""
    if M is None:
        return 0.0
    s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if not 0.5 <= s <= 2.0:  # escalas extremas: no es una copia plausible
        return 0.0
    a = cv2.imread(str(path_a / "images" / f"{ida}.png"), cv2.IMREAD_GRAYSCALE)
    if flip:
        a = cv2.flip(a, 1)
    b = cv2.imread(str(path_b / "images" / f"{idb}.png"), cv2.IMREAD_GRAYSCALE)
    h, w = b.shape
    warped = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpAffine(np.ones_like(a, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    yy, xx = np.mgrid[:h, :w]
    central = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) <= (0.35 * min(h, w)) ** 2
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    region = valid & central
    if region.sum() < 0.5 * central.sum():
        return 0.0
    x, y = band(warped)[region], band(b)[region]
    x = (x - x.mean()) / (x.std() + 1e-6)
    y = (y - y.mean()) / (y.std() + 1e-6)
    return float(np.mean(x * y))


def pair_tile(test_path, tid, train_path, rid, dist, corr, acorr=0.0):
    a = cv2.imread(str(test_path / "images" / f"{tid}.png"))
    b = cv2.imread(str(train_path / "images" / f"{rid}.png"))
    gap = np.full((a.shape[0], 6, 3), 255, np.uint8)
    t = np.hstack([a, gap, b])
    cv2.rectangle(t, (0, 0), (t.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(t, f"{tid} | {rid}  r={corr:.2f} ra={acorr:.2f}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return t


def write_mosaics(cands, paths, out_dir: Path, prefix: str, max_pairs=96, per_page=12, cols=2):
    for old in out_dir.glob(f"{prefix}_*.png"):
        old.unlink()
    cands = cands[:max_pairs]
    for k in range(0, len(cands), per_page):
        tiles = [pair_tile(paths[c["test_set"]], c["test_id"], paths[c["train_set"]], c["train_id"],
                           c["hamming"], c["corr"], c.get("aligned_corr", 0.0)) for c in cands[k:k + per_page]]
        h, wdt = tiles[0].shape[:2]
        while len(tiles) % cols:
            tiles.append(np.full((h, wdt, 3), 255, np.uint8))
        page = np.vstack([np.hstack([tiles[i], np.full((h, 10, 3), 255, np.uint8), tiles[i + 1]])
                          for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(out_dir / f"{prefix}_{k // per_page + 1:02d}.png"), page)
    return -(-len(cands) // per_page)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, help="nombre=carpeta_preprocesada")
    p.add_argument("--test", nargs="+", required=True, help="nombre=carpeta_preprocesada")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--review-threshold", type=int, default=10,
                   help="Etapa 1: distancia de Hamming máxima para considerar un par candidato")
    p.add_argument("--corr-threshold", type=float, default=0.95,
                   help="Etapa 2: correlación mínima para confirmar un duplicado")
    p.add_argument("--min-inliers", type=int, default=12,
                   help="Etapa 2: correspondencias ORB mínimas para intentar alinear el par")
    p.add_argument("--aligned-threshold", type=float, default=0.90,
                   help="Etapa 2: correlación de textura mínima tras alinear para confirmar un duplicado")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_sets = [load_set(s) for s in args.train]
    test_sets = [load_set(s) for s in args.test]
    paths = {n: pth for n, pth, _ in train_sets + test_sets}
    print("[info] Etapa 1: pHash (búsqueda de candidatos)...")
    train_h = {n: hashes(pth, ids, all_orient=False) for n, pth, ids in train_sets}  # (n_train, n_zooms)
    candidates = []
    for tname, tpath, tids in test_sets:
        th = hashes(tpath, tids, all_orient=True)  # (n_test, 8 * n_zooms)
        for rname, rpath, rids in train_sets:
            rh = train_h[rname]
            for i in range(0, len(tids), 8):  # por bloques para limitar memoria
                blk = th[i:i + 8]
                d = None
                for zt in range(rh.shape[1]):  # cada nivel de acercamiento de entrenamiento
                    dz = popcount64(blk[:, :, None] ^ rh[None, None, :, zt]).min(axis=1)  # (b, n_train)
                    d = dz if d is None else np.minimum(d, dz)
                for bi, row in enumerate(d):
                    for j in np.nonzero(row <= args.review_threshold)[0]:
                        candidates.append({"test_set": tname, "test_id": tids[i + bi], "train_set": rname,
                                           "train_id": rids[j], "hamming": int(row[j])})

    print(f"[info] Etapa 2: verificación por correlación de {len(candidates)} candidatos...")
    cache = {}
    def sig(name, sid):
        key = (name, sid)
        if key not in cache:
            cache[key] = signature(paths[name], sid)
        return cache[key]
    orb_cache = {}
    def orb(name, sid, flip=False):
        key = (name, sid, flip)
        if key not in orb_cache:
            if flip:
                g = cv2.flip(cv2.imread(str(paths[name] / "images" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), 1)
                global _ORB
                if _ORB is None:
                    _ORB = cv2.ORB_create(nfeatures=800)
                orb_cache[key] = _ORB.detectAndCompute(g, None)
            else:
                orb_cache[key] = orb_features(paths[name], sid)
        return orb_cache[key]
    for n, c in enumerate(candidates, 1):
        c["corr"] = round(verify_corr(sig(c["test_set"], c["test_id"]), sig(c["train_set"], c["train_id"])), 4)
        ftr = orb(c["train_set"], c["train_id"])
        best_inl, best_ac = 0, 0.0
        for flip in (False, True):
            inl, M = orb_match(orb(c["test_set"], c["test_id"], flip=flip), ftr)
            if inl >= args.min_inliers:
                ac = aligned_corr(paths[c["test_set"]], c["test_id"], flip, paths[c["train_set"]], c["train_id"], M)
                if ac > best_ac:
                    best_ac = ac
            best_inl = max(best_inl, inl)
        c["orb_inliers"] = best_inl
        c["aligned_corr"] = round(best_ac, 4)
        c["duplicado"] = int(c["corr"] >= args.corr_threshold or c["aligned_corr"] >= args.aligned_threshold)
        if n % 2000 == 0:
            print(f"       {n}/{len(candidates)}")

    summary = {"review_threshold": args.review_threshold, "corr_threshold": args.corr_threshold,
               "min_inliers": args.min_inliers, "aligned_threshold": args.aligned_threshold, "pares": {}}
    print(f"\n   {'prueba':8s} {'entrenam.':9s} | candidatos pHash | duplicados confirmados | imágenes de prueba afectadas")
    for tname, _, tids in test_sets:
        excl = set()
        for rname, _, _ in train_sets:
            sel = [c for c in candidates if c["test_set"] == tname and c["train_set"] == rname]
            dups = [c for c in sel if c["duplicado"]]
            uniq = {c["test_id"] for c in dups}
            excl |= uniq
            summary["pares"][f"{tname} vs {rname}"] = {"candidatos": len(sel), "duplicados": len(dups),
                                                       "imagenes_prueba": len(uniq)}
            print(f"   {tname:8s} {rname:9s} | {len(sel):16d} | {len(dups):22d} | {len(uniq):6d} de {len(tids)}")
        (args.out_dir / f"excluir_{tname}.txt").write_text("".join(f"{x}\n" for x in sorted(excl)), encoding="utf-8")
        summary[f"excluir_{tname}"] = len(excl)

    # Distribución de la correlación: si hay duplicados reales, aparece un grupo separado cerca de 1
    bins = [-1, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01]
    hist = np.histogram([c["corr"] for c in candidates], bins=bins)[0] if candidates else [0] * 7
    labels = ["<0.5", "0.5-0.7", "0.7-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.98", ">=0.98"]
    summary["histograma_corr"] = dict(zip(labels, map(int, hist)))
    print("\n   Distribución de la correlación entre candidatos:")
    for lab, n in zip(labels, hist):
        print(f"     {lab:>9s}: {int(n)}")

    # Distribución de la correlación tras alinear (solo pares con suficientes correspondencias ORB)
    al = [c["aligned_corr"] for c in candidates if c["orb_inliers"] >= args.min_inliers]
    abins = [-1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01]
    ahist = np.histogram(al, bins=abins)[0] if al else [0] * 6
    alabels = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.8", "0.8-0.9", ">=0.9"]
    summary["histograma_corr_alineada"] = dict(zip(alabels, map(int, ahist)))
    print(f"\n   Correlación tras alinear con ORB ({len(al)} pares con >= {args.min_inliers} correspondencias):")
    for lab, n in zip(alabels, ahist):
        print(f"     {lab:>9s}: {int(n)}")

    candidates.sort(key=lambda r: (-r["duplicado"], -max(r["corr"], r["aligned_corr"]), r["hamming"]))
    with open(args.out_dir / "candidatos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["test_set", "test_id", "train_set", "train_id", "hamming", "corr", "orb_inliers", "aligned_corr", "duplicado"])
        w.writeheader()
        w.writerows(candidates)
    confirmed = [c for c in candidates if c["duplicado"]]
    border = [c for c in candidates if not c["duplicado"] and
              max(c["corr"], c["aligned_corr"]) >= min(args.corr_threshold, args.aligned_threshold) - 0.15]
    n1 = write_mosaics(confirmed, paths, args.out_dir, "duplicados")
    n2 = write_mosaics(border, paths, args.out_dir, "frontera")
    for old in args.out_dir.glob("pares_*.png"):
        old.unlink()
    with open(args.out_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[ok] candidatos.csv, excluir_*.txt y mosaicos en {args.out_dir}:")
    print(f"     duplicados_XX.png ({n1} hojas): pares confirmados, de mayor a menor correlación")
    print(f"     frontera_XX.png ({n2} hojas): pares justo debajo del umbral, para validar que no se escapan duplicados")
    print("     Izquierda: imagen de prueba | derecha: imagen de entrenamiento")


if __name__ == "__main__":
    main()