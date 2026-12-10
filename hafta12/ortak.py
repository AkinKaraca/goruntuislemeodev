import csv
import json
from pathlib import Path

import cv2
import numpy as np


KLASOR = Path(__file__).resolve().parent
VERI = KLASOR / "veri"
SONUCLAR = KLASOR / "sonuclar"


def oku(yol, renkli=False):
    yol = Path(yol)
    veri = np.frombuffer(yol.read_bytes(), dtype=np.uint8)
    kip = cv2.IMREAD_COLOR if renkli else cv2.IMREAD_GRAYSCALE
    goruntu = cv2.imdecode(veri, kip) if veri.size else None
    if goruntu is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    return goruntu


def kaydet(yol, goruntu):
    yol = Path(yol)
    basarili, veri = cv2.imencode(yol.suffix, goruntu)
    if not basarili:
        raise ValueError(f"Görüntü kaydedilemedi: {yol}")
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_bytes(veri.tobytes())


def json_yaz(yol, nesne):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(nesne, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def csv_yaz(yol, baslik, satirlar):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    with yol.open("w", encoding="utf-8-sig", newline="") as dosya:
        yazar = csv.writer(dosya)
        yazar.writerow(baslik)
        yazar.writerows(satirlar)
