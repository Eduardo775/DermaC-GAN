"""
Preprocesamiento común a todos los conjuntos (ISIC 2018, PH2, HAM10000).

Decisión clave: TODAS las imágenes que verá el segmentador (para entrenar,
evaluar o generar máscaras) pasan por la misma función `preprocess_image`.
Las imágenes reales que use el GAN deben preprocesarse con esta misma
función, para que S reciba siempre imágenes con la misma geometría y color.

Pasos:
  1. Lectura en color (OpenCV lee en BGR; se guarda en PNG sin pérdida).
  2. (Opcional, desactivado por defecto) eliminación de vello tipo DullRazor.
  3. Redimensionamiento directo a 256 x 256 (INTER_AREA). No se conserva la
     relación de aspecto: es la opción del plan ("Resizing to 256x256") y se
     aplica igual a todos los conjuntos, por lo que la deformación es
     consistente entre entrenamiento, evaluación y generación.
  4. Máscaras: binarización a la mitad del valor máximo, redimensionamiento
     bilineal y umbral en 128, guardadas como PNG 0/255.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def remove_hair(img_bgr: np.ndarray) -> np.ndarray:
    """
    Eliminación de vello tipo DullRazor (black-hat morfológico + inpainting).
    Se aplica a una resolución intermedia para limitar el costo.
    PENDIENTE DE DECISIÓN en el plan: si se activa, debe activarse igual para
    ISIC 2018, PH2, HAM10000 y para las imágenes reales del GAN.
    """
    h, w = img_bgr.shape[:2]
    k = max(9, int(round(min(h, w) / 40)) | 1)  # tamaño impar proporcional a la imagen
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img_bgr, hair_mask, 3, cv2.INPAINT_TELEA)


def preprocess_image(img_bgr: np.ndarray, size: int, hair_removal: bool = False) -> np.ndarray:
    """Devuelve la imagen BGR uint8 de size x size."""
    if hair_removal:
        inter = cv2.resize(img_bgr, (2 * size, 2 * size), interpolation=cv2.INTER_AREA)
        inter = remove_hair(inter)
        return cv2.resize(inter, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)


def preprocess_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Devuelve la máscara binaria uint8 {0, 255} de size x size."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    peak = int(mask.max())
    binary = (mask > peak / 2).astype(np.uint8) * 255 if peak > 0 else np.zeros_like(mask, np.uint8)
    resized = cv2.resize(binary, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.where(resized >= 128, 255, 0).astype(np.uint8)


def process_item(item: Dict, out_dir: str, size: int, hair_removal: bool) -> Dict:
    """Procesa un par (imagen, máscara opcional). Se ejecuta en procesos paralelos."""
    out = Path(out_dir)
    img = cv2.imread(item["image_path"], cv2.IMREAD_COLOR)
    if img is None:
        return {**item, "status": "error_lectura_imagen"}
    h, w = img.shape[:2]
    crop = int(item.get("crop", 0) or 0)  # p. ej., Derm7pt: borde negro de escaneo
    if crop and h > 4 * crop and w > 4 * crop:
        img = img[crop:-crop, crop:-crop]
    cv2.imwrite(str(out / "images" / f"{item['id']}.png"), preprocess_image(img, size, hair_removal))

    row = {
        "id": item["id"],
        "source_image": item["image_path"],
        "orig_height": h,
        "orig_width": w,
        "has_mask": 0,
        "mask_fraction": "",
        "hair_removal": int(hair_removal),
        "status": "ok",
    }
    if item.get("mask_path"):
        m = cv2.imread(item["mask_path"], cv2.IMREAD_GRAYSCALE)
        if m is None:
            row["status"] = "error_lectura_mascara"
            return row
        m256 = preprocess_mask(m, size)
        cv2.imwrite(str(out / "masks" / f"{item['id']}.png"), m256)
        row["has_mask"] = 1
        row["mask_fraction"] = round(float((m256 > 0).mean()), 6)
        if m256.max() == 0:
            row["status"] = "mascara_vacia"
    return row


# --------------------------------------------------------------------------
# Localización de archivos de cada conjunto
# --------------------------------------------------------------------------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_isic2018(images_dir: Path, masks_dir: Optional[Path]) -> Tuple[list, list]:
    """ISIC 2018 Task 1: ISIC_XXXXXXX.jpg y ISIC_XXXXXXX_segmentation.png."""
    items, missing = [], []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS or not p.stem.startswith("ISIC_"):
            continue
        item = {"id": p.stem, "image_path": str(p), "mask_path": ""}
        if masks_dir is not None:
            mp = masks_dir / f"{p.stem}_segmentation.png"
            if mp.exists():
                item["mask_path"] = str(mp)
            else:
                missing.append(p.stem)
                continue
        items.append(item)
    return items, missing


def list_ph2(root: Path) -> Tuple[list, list]:
    """PH2: IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp y IMDxxx/IMDxxx_lesion/IMDxxx_lesion.bmp."""
    items, missing = [], []
    for img_path in sorted(root.rglob("*_Dermoscopic_Image/*.bmp")):
        if img_path.name.startswith("."):   # archivos ocultos de macOS (._IMD002.bmp)
            continue
        case_id = img_path.stem
        mask_path = img_path.parent.parent / f"{case_id}_lesion" / f"{case_id}_lesion.bmp"
        if mask_path.exists():
            items.append({"id": case_id, "image_path": str(img_path), "mask_path": str(mask_path)})
        else:
            missing.append(case_id)
    return items, missing


def list_derm7pt(root: Path, crop: int = 25) -> Tuple[list, list]:
    """
    Derm7pt (Kawahara et al., 2019): solo las imágenes DERMATOSCÓPICAS (columna
    'derm' de meta/meta.csv; las clínicas se ignoran). El identificador es
    D7_<fila> (la fila coincide con los índices de train/valid/test_indexes.csv).
    Se recorta un borde de `crop` píxeles, como en el cargador oficial, porque
    varias imágenes escaneadas tienen un marco negro.
    """
    import csv
    meta = root / "meta" / "meta.csv"
    rows = list(csv.DictReader(open(meta, newline="", encoding="utf-8")))
    split_of = {}
    for name in ("train", "valid", "test"):
        f = root / "meta" / f"{name}_indexes.csv"
        if f.exists():
            for r in csv.DictReader(open(f, newline="", encoding="utf-8")):
                split_of[int(r["indexes"])] = name
    items, missing = [], []
    for i, r in enumerate(rows):
        sid = f"D7_{i:04d}"
        img_path = root / "images" / r["derm"]
        if not img_path.exists():
            missing.append(sid)
            continue
        diag = r["diagnosis"].strip()
        items.append({"id": sid, "image_path": str(img_path), "mask_path": "", "crop": crop,
                      "diagnosis": diag, "melanoma": int(diag.lower().startswith("melanoma")),
                      "official_split": split_of.get(i, "")})
    return items, missing


def list_images_only(images_dirs) -> Tuple[list, list]:
    """HAM10000 u otro conjunto sin máscaras: todas las imágenes de uno o varios directorios."""
    items, seen = [], set()
    for d in images_dirs:
        for p in sorted(Path(d).iterdir()):
            if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".") and p.stem not in seen:
                seen.add(p.stem)
                items.append({"id": p.stem, "image_path": str(p), "mask_path": ""})
    return items, []


def list_generic(images_dir: Path, masks_dir: Path, mask_suffix: str) -> Tuple[list, list]:
    """Conjunto genérico: <id>.<ext> en images_dir y <id><mask_suffix> en masks_dir."""
    items, missing = [], []
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("."):
            continue
        mp = masks_dir / f"{p.stem}{mask_suffix}"
        if mp.exists():
            items.append({"id": p.stem, "image_path": str(p), "mask_path": str(mp)})
        else:
            missing.append(p.stem)
    return items, missing
