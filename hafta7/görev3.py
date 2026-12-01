import numpy as np
from matplotlib.figure import Figure
from numpy.lib.stride_tricks import sliding_window_view

from görev2 import gercek_vektor, ornek_gurultulu_sinyal
from ortak import argumanlari_al, figur_kaydet


def kayan_pencereler(vektor, boyut):
    veri = gercek_vektor(vektor)
    if not isinstance(boyut, (int, np.integer)) or boyut < 1 or boyut % 2 == 0:
        raise ValueError("Filtre penceresi pozitif bir tek sayı olmalı.")
    kenar = boyut // 2
    dolgu = np.pad(veri, kenar, mode="reflect")
    return sliding_window_view(dolgu, boyut)


def gauss_filtrele(vektor, boyut=5, sigma=1.0):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma sonlu ve pozitif olmalı.")
    pencereler = kayan_pencereler(vektor, boyut)
    konumlar = np.arange(boyut, dtype=np.float64) - boyut // 2
    agirliklar = np.exp(-0.5 * (konumlar / sigma) ** 2)
    agirliklar /= agirliklar.sum()
    return pencereler @ agirliklar


def medyan_filtrele(vektor, boyut=3):
    pencereler = kayan_pencereler(vektor, boyut)
    orta = boyut // 2
    return np.partition(pencereler, orta, axis=-1)[:, orta]


def rmse(temiz, sonuc):
    return float(np.sqrt(np.mean((temiz - sonuc) ** 2)))


def main():
    args = argumanlari_al("Gürültülü sinyale Gauss ve medyan filtreleri", 3)
    zaman, temiz, gurultulu = ornek_gurultulu_sinyal()
    gauss = gauss_filtrele(gurultulu)
    medyan = medyan_filtrele(gurultulu)
    ard_arda = medyan_filtrele(gauss)
    sonuclar = (
        ("Gürültülü sinyal", gurultulu, "tab:orange"),
        ("Gauss · 5 örnek, σ = 1", gauss, "tab:green"),
        ("Medyan · 3 örnek", medyan, "tab:purple"),
        ("Gauss → Medyan", ard_arda, "tab:red"),
    )

    figur = Figure(figsize=(11, 6.6), layout="constrained")
    eksenler = figur.subplots(2, 2, sharex=True, sharey=True)
    for eksen, (ad, vektor, renk) in zip(eksenler.flat, sonuclar):
        hata = rmse(temiz, vektor)
        eksen.plot(zaman, temiz, color="0.35", linestyle="--", linewidth=1, label="Temiz sinyal")
        eksen.plot(zaman, vektor, color=renk, linewidth=1)
        eksen.set_title(f"{ad} | RMSE {hata:.3f}")
        eksen.grid(alpha=0.25)
        print(f"{ad} RMSE {hata:.3f}")
    eksenler[0, 0].legend(loc="upper right")
    for eksen in eksenler[:, 0]:
        eksen.set_ylabel("Genlik")
    for eksen in eksenler[1, :]:
        eksen.set_xlabel("Zaman (s)")

    en_iyi = min(sonuclar[1:], key=lambda sonuc: rmse(temiz, sonuc[1]))
    print(f"Bu örnekte temiz sinyale en yakın filtre sonucu {en_iyi[0]}.")
    print("Gauss komşu örnekleri ağırlıklı ortalar. Medyan, tekil sıçramaların etkisini azaltır.")
    figur_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
