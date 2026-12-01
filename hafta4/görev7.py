import csv
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from görev5 import laplacian_tepki, prewitt_buyukluk, sifir_gecisleri, sobel_buyukluk
from görev6 import log_tepki
from ortak import argumanlari_al, gauss_yumusat, goruntuleri_kaydet, gri_goruntu_oku, tepki_gorseli


def sentetik_ornek():
    y, x = np.indices((256, 256))
    dikdortgen = (x >= 22) & (x <= 98) & (y >= 27) & (y <= 103)
    daire = (x - 178) ** 2 + (y - 72) ** 2 <= 38 ** 2
    ucgen = np.zeros(x.shape, dtype=np.uint8)
    cv2.fillConvexPoly(ucgen, np.array([(29, 220), (125, 220), (78, 133)], dtype=np.int32), 1)
    elmas = np.abs(x - 180) + np.abs(y - 180) <= 35

    goruntu = np.full(x.shape, 38, dtype=np.uint8)
    referans = np.zeros_like(goruntu)
    cekirdek = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    for sekil, ton in zip((dikdortgen, daire, ucgen, elmas), (195, 138, 218, 99)):
        maske = sekil.astype(np.uint8)
        goruntu[maske > 0] = ton
        ic = cv2.erode(maske, cekirdek)
        referans[maske > ic] = 255

    gurultu = np.random.default_rng(42).normal(0, 9, goruntu.shape)
    gurultulu = np.clip(np.rint(goruntu + gurultu), 0, 255).astype(np.uint8)
    return gurultulu, referans


def genligi_esikle(genlik):
    gorsel = tepki_gorseli(genlik)
    _, kenar = cv2.threshold(gorsel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return kenar


def prewitt_kenari(goruntu):
    return genligi_esikle(prewitt_buyukluk(gauss_yumusat(goruntu)))


def sobel_kenari(goruntu):
    return genligi_esikle(sobel_buyukluk(gauss_yumusat(goruntu)))


def laplacian_kenari(goruntu):
    return sifir_gecisleri(laplacian_tepki(gauss_yumusat(goruntu)))


def log_kenari(goruntu):
    return sifir_gecisleri(log_tepki(goruntu))


def opencv_canny(goruntu):
    return cv2.Canny(gauss_yumusat(goruntu), 40, 100, apertureSize=3, L2gradient=True)


def karsilikli_dilimler(boyut, kayma):
    if kayma >= 0:
        return slice(0, boyut - kayma), slice(kayma, boyut)
    return slice(-kayma, boyut), slice(0, boyut + kayma)


def dogruluk_olc(tahmin, referans, tolerans=2):
    tahmin_kalan = tahmin > 0
    referans_kalan = referans > 0
    tahmin_sayisi = int(tahmin_kalan.sum())
    referans_sayisi = int(referans_kalan.sum())
    yukseklik, genislik = referans_kalan.shape
    eslesen = 0

    kaymalar = sorted(
        (y * y + x * x, y, x)
        for y in range(-tolerans, tolerans + 1)
        for x in range(-tolerans, tolerans + 1)
        if y * y + x * x <= tolerans * tolerans
    )
    for _, y, x in kaymalar:
        if abs(y) >= yukseklik or abs(x) >= genislik:
            continue
        y_tahmin, y_referans = karsilikli_dilimler(yukseklik, y)
        x_tahmin, x_referans = karsilikli_dilimler(genislik, x)
        tahmin_parcasi = tahmin_kalan[y_tahmin, x_tahmin]
        referans_parcasi = referans_kalan[y_referans, x_referans]
        ortak = tahmin_parcasi & referans_parcasi
        eslesen += int(ortak.sum())
        tahmin_parcasi[ortak] = False
        referans_parcasi[ortak] = False

    kesinlik = eslesen / tahmin_sayisi if tahmin_sayisi else 0.0
    duyarlilik = eslesen / referans_sayisi if referans_sayisi else 0.0
    f1 = 2 * eslesen / (tahmin_sayisi + referans_sayisi) if tahmin_sayisi + referans_sayisi else 0.0
    return kesinlik, duyarlilik, f1, tahmin_sayisi


def sureyi_olc(islem, goruntu, tekrar=31):
    for _ in range(3):
        islem(goruntu)
    sureler = []
    for _ in range(tekrar):
        baslangic = perf_counter()
        sonuc = islem(goruntu)
        sureler.append((perf_counter() - baslangic) * 1000)
    return sonuc, median(sureler)


def main():
    args = argumanlari_al("OpenCV Canny ile kenar tespiti ve yöntem karşılaştırması", 7)
    goruntu = gri_goruntu_oku(args.gorsel)
    sentetik, referans = sentetik_ornek()
    cv2.setNumThreads(1)
    yontemler = (
        ("Prewitt", prewitt_kenari),
        ("Sobel", sobel_kenari),
        ("Laplacian", laplacian_kenari),
        ("7×7 LoG", log_kenari),
        ("OpenCV Canny", opencv_canny),
    )

    fotograf_sonuclari = [("Orijinal gri görüntü", goruntu)]
    sentetik_sonuclari = [("Gürültülü test görüntüsü", sentetik), ("Referans kenarlar", referans)]
    satirlar = []
    print("256×256 test görüntüsü | 31 ölçümün medyanı | Eşleşme uzaklığı en çok 2 piksel")
    for ad, islem in yontemler:
        kenar, sure = sureyi_olc(islem, sentetik)
        kesinlik, duyarlilik, f1, piksel = dogruluk_olc(kenar, referans)
        satirlar.append((ad, f"{sure:.4f}", f"{kesinlik:.4f}", f"{duyarlilik:.4f}", f"{f1:.4f}", piksel))
        print(f"{ad:<14} {sure:7.3f} ms | Kesinlik {kesinlik:.3f} | Duyarlılık {duyarlilik:.3f} | F1 {f1:.3f}")
        fotograf_sonuclari.append((ad, islem(goruntu)))
        sentetik_sonuclari.append((f"{ad}\nF1 {f1:.3f}", kenar))

    goruntuleri_kaydet(fotograf_sonuclari, args.cikti, sutun_sayisi=3)
    dogruluk_ciktisi = args.cikti.with_stem(f"{args.cikti.stem}_dogruluk")
    goruntuleri_kaydet(sentetik_sonuclari, dogruluk_ciktisi, sutun_sayisi=4)

    olcum_ciktisi = args.cikti.with_name(f"{args.cikti.stem}_olcumler.csv")
    with olcum_ciktisi.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(["Yöntem", "Medyan süre (ms)", "Kesinlik", "Duyarlılık", "F1", "Tespit edilen piksel"])
        yazici.writerows(satirlar)
    print(f"Ölçümler {olcum_ciktisi}")


if __name__ == "__main__":
    main()
