import csv
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np
from matplotlib.figure import Figure

from görev2 import blok_eslestir
from ortak import argumanlari_al, disparite_ciz, fark_olc, figur_kaydet, stereo_verisi_oku


def zamanla(sol, sag, yontem, tekrar=5):
    blok_eslestir(sol, sag, yontem)
    sureler = []
    for _ in range(tekrar):
        baslangic = perf_counter_ns()
        fark = blok_eslestir(sol, sag, yontem)
        sureler.append(perf_counter_ns() - baslangic)
    return fark, median(sureler) / 1e6


def main():
    args = argumanlari_al("SAD, SSD ve ZNCC blok maliyetlerinin karşılaştırılması", 3)
    sol, sag, gercek = stereo_verisi_oku()
    cv2.setNumThreads(1)
    yontemler = ("sad", "ssd", "zncc")
    sonuclar = {yontem: zamanla(sol, sag, yontem) for yontem in yontemler}
    ortak_maske = np.isfinite(gercek)
    for fark, _ in sonuclar.values():
        ortak_maske &= np.isfinite(fark)

    figur = Figure(figsize=(9, 7), layout="constrained")
    eksenler = figur.subplots(2, 2)
    eksenler = eksenler.ravel()
    harita = disparite_ciz(eksenler[0], gercek, "Görünüm 1’e taşınan referans")
    csv_satirlari = []
    for eksen, yontem in zip(eksenler[1:], yontemler):
        fark, sure = sonuclar[yontem]
        kapsam = fark_olc(fark, gercek)["kapsama"]
        olcum = fark_olc(fark, gercek, ortak_maske)
        ad = yontem.upper()
        disparite_ciz(eksen, fark, f"{ad} · MAE {olcum['mae']:.2f} px")
        print(
            f"{ad} | ortanca süre {sure:.3f} ms | kapsama %{kapsam:.2f} | ortak {olcum['adet']} piksel | "
            f"MAE {olcum['mae']:.3f} | RMSE {olcum['rmse']:.3f} | hata >1 piksel %{olcum['bad1']:.2f}"
        )
        csv_satirlari.append((ad, f"{sure:.3f}", f"{kapsam:.2f}", olcum["adet"], f"{olcum['mae']:.3f}",
                              f"{olcum['rmse']:.3f}", f"{olcum['bad1']:.2f}"))

    figur.colorbar(harita, ax=list(eksenler), label="Fark (piksel)", shrink=0.82)
    figur_kaydet(figur, args.cikti)
    tablo = args.cikti.with_stem(f"{args.cikti.stem}_olcumler").with_suffix(".csv")
    with tablo.open("w", encoding="utf-8", newline="") as dosya:
        yazar = csv.writer(dosya)
        yazar.writerow(("Yöntem", "Ortanca süre (ms)", "Kapsama (%)", "Ortak piksel sayısı", "MAE (px)",
                        "RMSE (px)", "Bir pikselden büyük hata (%)"))
        yazar.writerows(csv_satirlari)
    print(f"Ölçümler {tablo}")


if __name__ == "__main__":
    main()
