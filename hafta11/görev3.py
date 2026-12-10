import argparse
from pathlib import Path

import cv2
import numpy as np

from ortak import ORNEK, SONUCLAR, gri_oku, kaydet


HUCRE = 8
YON = 9


def hog_cikart(gri):
    yukseklik, genislik = gri.shape
    satir = max(2, (yukseklik + HUCRE - 1) // HUCRE)
    sutun = max(2, (genislik + HUCRE - 1) // HUCRE)
    dolgulu = np.pad(
        gri, ((0, satir * HUCRE - yukseklik), (0, sutun * HUCRE - genislik)), mode="edge"
    )

    dx = cv2.Sobel(dolgulu, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(dolgulu, cv2.CV_32F, 0, 1, ksize=1)
    buyukluk = np.hypot(dx, dy)
    aci = np.degrees(np.arctan2(dy, dx)) % 180

    dilim = aci / (180 / YON)
    alt = np.floor(dilim).astype(np.int32)
    ust_payi = dilim - alt
    y = np.arange(dolgulu.shape[0]) // HUCRE
    x = np.arange(dolgulu.shape[1]) // HUCRE
    taban = (y[:, None] * sutun + x) * YON
    alt_id = taban + alt % YON
    ust_id = taban + (alt + 1) % YON

    uzunluk = satir * sutun * YON
    histogram = np.bincount(
        alt_id.ravel(), weights=(buyukluk * (1 - ust_payi)).ravel(), minlength=uzunluk
    )
    histogram += np.bincount(
        ust_id.ravel(), weights=(buyukluk * ust_payi).ravel(), minlength=uzunluk
    )
    histogram = histogram.reshape(satir, sutun, YON).astype(np.float32)

    bloklar = np.concatenate(
        (histogram[:-1, :-1], histogram[:-1, 1:], histogram[1:, :-1], histogram[1:, 1:]), axis=-1
    )
    bloklar /= np.sqrt(np.sum(bloklar ** 2, axis=-1, keepdims=True) + 1e-12)
    np.minimum(bloklar, 0.2, out=bloklar)
    bloklar /= np.sqrt(np.sum(bloklar ** 2, axis=-1, keepdims=True) + 1e-12)
    return histogram, bloklar


def hog_ciz(gri, histogram):
    goruntu = cv2.cvtColor(gri // 4, cv2.COLOR_GRAY2BGR)
    sifirdan_buyuk = histogram[histogram > 0]
    if not sifirdan_buyuk.size:
        return goruntu

    olcek = np.percentile(sifirdan_buyuk, 95)
    acilar = np.arange(YON) * np.pi / YON
    yon_x, yon_y = np.cos(acilar), np.sin(acilar)

    for y, x, yon in np.argwhere(histogram >= olcek * 0.12):
        oran = min(histogram[y, x, yon] / olcek, 1)
        yaricap = 1.1 + oran * (HUCRE / 2 - 1.25)
        dx, dy = yaricap * yon_x[yon], yaricap * yon_y[yon]
        mx, my = x * HUCRE + HUCRE / 2, y * HUCRE + HUCRE / 2
        bas = (round(mx - dx), round(my - dy))
        son = (round(mx + dx), round(my + dy))
        parlaklik = round(110 + 145 * oran)
        cv2.line(goruntu, bas, son, (parlaklik, parlaklik, parlaklik), 1, cv2.LINE_AA)
    return goruntu


def main():
    parser = argparse.ArgumentParser(description="HOG özniteliklerini çıkarır ve yönleri çizer.")
    parser.add_argument("gorsel", type=Path, nargs="?", default=ORNEK)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR / "görev3.png")
    args = parser.parse_args()

    gri = gri_oku(args.gorsel)
    histogram, bloklar = hog_cikart(gri)
    kaydet(args.cikti, hog_ciz(gri, histogram))
    np.savez_compressed(
        args.cikti.with_suffix(".npz"),
        ozellikler=bloklar.ravel(),
        blok_bicimi=bloklar.shape,
        hucre_histogramlari=histogram,
        yon_acilari=np.arange(YON) * (180 / YON),
    )
    print(f"HOG hücre ızgarası {histogram.shape[0]} × {histogram.shape[1]}, öznitelik sayısı {bloklar.size}")


if __name__ == "__main__":
    main()
