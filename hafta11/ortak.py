from pathlib import Path

import cv2
import numpy as np


KLASOR = Path(__file__).resolve().parent
ORNEK = KLASOR / "ornekler" / "portre.jpg"
SONUCLAR = KLASOR / "sonuclar"


def gri_oku(yol):
    yol = Path(yol)
    veri = np.frombuffer(yol.read_bytes(), dtype=np.uint8)
    goruntu = cv2.imdecode(veri, cv2.IMREAD_GRAYSCALE) if veri.size else None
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
