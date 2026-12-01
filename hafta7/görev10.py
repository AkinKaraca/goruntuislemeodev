import csv

import numpy as np

from görev7 import dft2, idft2
from görev8 import ornek_goruntuler
from ortak import argumanlari_al, frekans_yaricaplari, goruntuleri_kaydet


def frekans_filtreleri(sekil, kesim=0.16, bant_alt=0.10, bant_ust=0.26):
    if not 0 < kesim <= 2 ** -0.5 or not 0 < bant_alt < bant_ust <= 2 ** -0.5:
        raise ValueError("Kesim ve bant sınırları geçerli uzamsal frekanslar olmalı.")

    yaricap = frekans_yaricaplari(sekil)
    low_pass = yaricap <= kesim
    band_pass = (yaricap >= bant_alt) & (yaricap <= bant_ust)
    return {
        "Low-pass": low_pass,
        "High-pass": ~low_pass,
        "Band-pass": band_pass,
        "Band-reject": ~band_pass,
    }


def frekans_filtresi_uygula(harmonikler, maske):
    if harmonikler.shape != maske.shape:
        raise ValueError("Harmonik matrisi ile maske aynı boyutta olmalı.")
    return idft2(harmonikler * maske).real


def komsu_farki(goruntu):
    satir_farki = np.abs(np.diff(goruntu, axis=0))
    sutun_farki = np.abs(np.diff(goruntu, axis=1))
    sayi = satir_farki.size + sutun_farki.size
    return (satir_farki.sum() + sutun_farki.sum()) / sayi if sayi else 0.0


def olcum_satiri(girdi_adi, filtre_adi, sonuc, referans):
    hata = np.sqrt(np.mean((sonuc - referans) ** 2))
    return girdi_adi, filtre_adi, f"{sonuc.mean():.4f}", f"{komsu_farki(sonuc):.4f}", f"{hata:.4f}"


def main():
    args = argumanlari_al("Görüntüler üzerinde dört frekans filtresi", 10, gorsel=True)
    temiz, gauss, tuz_biber = ornek_goruntuler(args.gorsel)
    maskeler = frekans_filtreleri(temiz.shape)
    referans = temiz.astype(np.float64)
    paneller = []
    olcumler = []

    for girdi_adi, goruntu in (("Orijinal", temiz), ("Gauss gürültülü", gauss), ("Tuz-biber gürültülü", tuz_biber)):
        girdi = goruntu.astype(np.float64)
        harmonikler = dft2(girdi)
        paneller.append((girdi_adi, girdi))
        olcumler.append(olcum_satiri(girdi_adi, "Girdi", girdi, referans))

        for filtre_adi, maske in maskeler.items():
            sonuc = frekans_filtresi_uygula(harmonikler, maske)
            olcumler.append(olcum_satiri(girdi_adi, filtre_adi, sonuc, referans))
            gorsel = sonuc + 128 if filtre_adi in ("High-pass", "Band-pass") else sonuc
            paneller.append((filtre_adi, np.clip(gorsel, 0, 255)))

    goruntuleri_kaydet(
        paneller, args.cikti, sutun_sayisi=5,
        alt_yazi="High-pass ve band-pass gösteriminde sıfır, 128 gri değerine karşılık gelir.",
    )

    kaydirma = tuple(boyut // 2 for boyut in temiz.shape)
    maske_panelleri = [
        (ad, 255 * np.roll(maske, kaydirma, axis=(0, 1))) for ad, maske in maskeler.items()
    ]
    goruntuleri_kaydet(maske_panelleri, args.cikti.with_stem(f"{args.cikti.stem}_maskeler"))

    tablo = args.cikti.with_name(f"{args.cikti.stem}_olcumler.csv")
    with tablo.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(("Girdi", "Filtre", "Ortalama parlaklık", "Ortalama komşu farkı", "Orijinale göre RMSE"))
        yazici.writerows(olcumler)
    print(f"Ölçüm tablosu {tablo}")
    for girdi_adi, filtre_adi, parlaklik, komsu, hata in olcumler:
        print(f"{girdi_adi} | {filtre_adi} | Ortalama {parlaklik} | Komşu farkı {komsu} | RMSE {hata}")


if __name__ == "__main__":
    main()
