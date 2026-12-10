import argparse
from pathlib import Path

import cv2
import numpy as np

from ortak import ORNEK, SONUCLAR, gri_oku, kaydet


def lbp_haritasi(goruntu):
    yukseklik, genislik = goruntu.shape
    dolgulu = cv2.copyMakeBorder(goruntu, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    konumlar = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    kodlar = np.zeros(goruntu.shape, dtype=np.uint8)

    for bit, (y, x) in enumerate(konumlar):
        komsu = dolgulu[y:y + yukseklik, x:x + genislik]
        kodlar |= (komsu >= goruntu).astype(np.uint8) << bit

    return kodlar


def main():
    parser = argparse.ArgumentParser(description="Komşu parlaklıklarından sekiz bitlik LBP haritası çıkarır.")
    parser.add_argument("girdi", nargs="?", type=Path, default=ORNEK)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR / "görev2.png")
    args = parser.parse_args()

    goruntu = gri_oku(args.girdi)
    kodlar = lbp_haritasi(goruntu)
    kaydet(args.cikti, kodlar)

    histogram = np.bincount(kodlar.ravel(), minlength=256)
    baskin = int(histogram.argmax())
    print(f"Kullanılan LBP kodu sayısı {np.count_nonzero(histogram)}")
    print(f"En sık LBP kodu {baskin} ({histogram[baskin]} piksel)")
    print(f"Çıktı {args.cikti}")


if __name__ == "__main__":
    main()
