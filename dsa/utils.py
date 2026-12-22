"""Utilidades: dispositivo, semillas, registro y checkpoints."""
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """auto: CUDA (RTX) > MPS (Mac Apple Silicon) > CPU."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jsonable(d: Dict) -> Dict:
    return json.loads(json.dumps(d, default=str))


def _fsync_replace(tmp: Path, path: Path, attempts: int = 10) -> None:
    """os.replace con reintentos: en Windows, el antivirus o el indexador pueden bloquear el archivo unos instantes."""
    import time
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.5 * (i + 1))


def save_json(path: Path, data: Dict) -> None:
    """Escritura atómica: un corte de luz deja el archivo anterior o el nuevo, nunca uno a medias."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(data), f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    _fsync_replace(tmp, path)


class CsvLogger:
    def __init__(self, path: Path, fields: Sequence[str], append: bool = False):
        self.path, self.fields = path, list(fields)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not (append and path.exists())
        self.f = open(path, "a" if not new else "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def log(self, row: Dict) -> None:
        self.w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        self.f.flush()


def load_ckpt(path: Path) -> Dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def atomic_torch_save(obj: Dict, path: Path, keep_prev: bool = False) -> None:
    """
    Guarda un checkpoint de forma segura ante cortes de luz.
    1. Escribe en <nombre>.tmp y fuerza el volcado a disco (fsync).
    2. Si keep_prev, el checkpoint anterior pasa a <nombre>_prev.pt.
    3. Renombra el .tmp al nombre final (operación atómica en NTFS y en APFS/ext4).
    En cualquier instante del proceso queda al menos un checkpoint completo en disco.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if keep_prev and path.exists():
        _fsync_replace(path, prev_path(path))
    _fsync_replace(tmp, path)


def prev_path(path: Path) -> Path:
    return path.with_name(path.stem + "_prev" + path.suffix)


def try_load_ckpt(path: Path):
    """Carga un checkpoint; devuelve None si no existe o está dañado (p. ej., por un corte de luz)."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        ck = load_ckpt(path)
        return ck if isinstance(ck, dict) and "iter" in ck and "G" in ck else None
    except Exception as e:  # archivo truncado o corrupto
        print(f"[aviso] No se pudo leer {path.name} ({type(e).__name__}); se ignora.")
        return None


def find_resume_checkpoint(out_dir: Path):
    """
    Busca el checkpoint completo más avanzado de una ejecución: latest.pt, su copia
    anterior latest_prev.pt y un latest.pt.tmp que haya quedado completo si el corte
    ocurrió justo entre los dos renombrados. Devuelve (ruta, checkpoint) o (None, None).
    """
    best = (None, None)
    for name in ("latest.pt", "latest.pt.tmp", "latest_prev.pt"):
        ck = try_load_ckpt(out_dir / name)
        if ck is not None and (best[1] is None or int(ck["iter"]) > int(best[1]["iter"])):
            best = (out_dir / name, ck)
    return best


def truncate_csv(path: Path, max_iter: int) -> int:
    """
    Al reanudar, elimina del registro las filas posteriores al checkpoint (se repetirán)
    y las líneas incompletas o con bytes nulos que deja un corte de luz. Devuelve las filas conservadas.
    """
    if not path.exists():
        return 0
    raw = path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore")
    lines = raw.splitlines()
    if not lines:
        return 0
    header, n_fields, keep = lines[0], len(lines[0].split(",")), [lines[0]]
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) != n_fields:
            continue
        try:
            if int(float(parts[0])) <= max_iter:
                keep.append(ln)
        except ValueError:
            continue
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(keep) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return len(keep) - 1


def get_rng_state() -> Dict:
    """Estado de los generadores aleatorios en tipos que admite torch.load(weights_only=True)."""
    py = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    st = {"torch": torch.get_rng_state(), "python": [py[0], list(py[1]), py[2]],
          "numpy": {"keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos),
                    "has_gauss": int(has_gauss), "cached": float(cached)}}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: Dict) -> None:
    try:
        torch.set_rng_state(st["torch"])
        v, k, g = st["python"]
        random.setstate((v, tuple(k), g))
        n = st["numpy"]
        np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached"]))
        if "cuda" in st and torch.cuda.is_available() and len(st["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(st["cuda"])
    except Exception as e:  # p. ej., checkpoint de MPS reanudado en CUDA
        print(f"[aviso] No se restauró por completo el estado aleatorio ({type(e).__name__}).")
