import argparse
from pathlib import Path

import cv2
import numpy as np

from ortak import ORNEK, SONUCLAR, gri_oku, kaydet


def yerel_histogram_siniflari(goruntu, n=9):
    if n < 1 or n % 2 == 0:
        raise ValueError("Komşuluk boyutu pozitif bir tek sayı olmalıdır.")

    seleler = goruntu // 32
    secilen = np.zeros(goruntu.shape, dtype=np.uint8)
    en_yuksek = np.zeros(goruntu.shape, dtype=np.float64)

    for sele in range(8):
        maske = (seleler == sele).astype(np.uint8)
        sayim = cv2.boxFilter(
            maske,
            cv2.CV_64F,
            (n, n),
            normalize=False,
            borderType=cv2.BORDER_REPLICATE,
        )
        guncelle = sayim > en_yuksek
        secilen[guncelle] = sele
        en_yuksek[guncelle] = sayim[guncelle]

    return secilen


def main():
    parser = argparse.ArgumentParser(description="Yerel parlaklık histogramının baskın selesini bulur.")
    parser.add_argument("girdi", nargs="?", type=Path, default=ORNEK)
    parser.add_argument("--n", type=int, default=9, help="Pozitif tek sayı olan komşuluk boyutu.")
    parser.add_argument("--cikti", type=Path, default=SONUCLAR / "görev1.png")
    args = parser.parse_args()
    if args.n < 1 or args.n % 2 == 0:
        parser.error("--n pozitif bir tek sayı olmalıdır.")

    goruntu = gri_oku(args.girdi)
    seleler = yerel_histogram_siniflari(goruntu, args.n)
    kaydet(args.cikti, seleler * 32)

    print(f"Komşuluk {args.n} × {args.n}")
    for sele, adet in enumerate(np.bincount(seleler.ravel(), minlength=8)):
        print(f"Sele {sele} | {sele * 32}–{sele * 32 + 31} | {adet} piksel")
    print(f"Çıktı {args.cikti}")


if __name__ == "__main__":
    main()
