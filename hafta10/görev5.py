import csv
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from matplotlib.figure import Figure
from numpy.lib.stride_tricks import sliding_window_view

from görev1 import opencv_sgbm
from görev2 import blok_eslestir
from ortak import argumanlari_al, disparite_ciz, fark_olc, figur_kaydet, stereo_verisi_oku


def seyrek_eslestir(sol, sag, blok=9, en_buyuk_fark=31):
    if sol.shape != sag.shape or sol.ndim != 2 or not sol.size:
        raise ValueError("Görüntüler aynı boyutlu ve boş olmayan gri tonlu diziler olmalı.")
    if sol.dtype != np.uint8 or sag.dtype != np.uint8:
        raise ValueError("Canny için görüntülerin veri tipi uint8 olmalı.")
    if not isinstance(blok, (int, np.integer)) or blok < 3 or blok % 2 == 0:
        raise ValueError("Blok boyutu en az 3 olan bir tek sayı olmalı.")
    if not isinstance(en_buyuk_fark, (int, np.integer)) or en_buyuk_fark < 0:
        raise ValueError("En büyük fark negatif olmayan bir tam sayı olmalı.")

    sol_kenar = cv2.Canny(sol, 60, 150)
    sag_kenar = cv2.Canny(sag, 60, 150)
    sonuc = np.full(sol.shape, np.nan, dtype=np.float32)
    yukseklik, genislik = sol.shape
    if min(sol.shape) < blok:
        return sonuc, sol_kenar, sag_kenar

    r = blok // 2
    y, x = np.nonzero(sol_kenar[r:yukseklik - r, r:genislik - r])
    y += r
    x += r
    farklar = np.arange(min(en_buyuk_fark, genislik - blok) + 1)
    sol_pencereler = sliding_window_view(sol, (blok, blok))
    sag_pencereler = sliding_window_view(sag, (blok, blok))
    sag_kenar_destegi = cv2.dilate(sag_kenar, np.ones((1, 3), dtype=np.uint8)) != 0

    for bas in range(0, len(y), 512):
        p_y = y[bas:bas + 512]
        p_x = x[bas:bas + 512]
        sag_x = p_x[:, None] - farklar
        uygun = (sag_x >= r) & sag_kenar_destegi[p_y[:, None], np.maximum(sag_x, 0)]
        kenar_indisi, fark_indisi = np.nonzero(uygun)
        satir = p_y[kenar_indisi] - r
        sol_blok = sol_pencereler[satir, p_x[kenar_indisi] - r].astype(np.int16)
        sag_blok = sag_pencereler[satir, sag_x[kenar_indisi, fark_indisi] - r].astype(np.int16)
        sad = np.abs(sol_blok - sag_blok).sum(axis=(1, 2), dtype=np.int32)

        maliyet = np.full(uygun.shape, np.inf, dtype=np.float32)
        maliyet[kenar_indisi, fark_indisi] = sad
        eslesen = uygun.any(axis=1)
        en_iyi = maliyet.argmin(axis=1)
        sonuc[p_y[eslesen], p_x[eslesen]] = farklar[en_iyi[eslesen]]

    return sonuc, sol_kenar, sag_kenar


def sureleri_olc(yontemler, tekrar=7):
    sonuclar = [islem() for _, islem in yontemler]
    sureler = [[] for _ in yontemler]
    for tur in range(tekrar):
        for j in range(len(yontemler)):
            i = (tur + j) % len(yontemler)
            baslangic = perf_counter()
            sonuclar[i] = yontemler[i][1]()
            sureler[i].append((perf_counter() - baslangic) * 1000)
    return sonuclar, [median(yontem_sureleri) for yontem_sureleri in sureler]


def karsilastirmayi_kaydet(cikti, adlar, haritalar, sureler, gercek, sol_kenar, sag_kenar):
    kenar_alani = sol_kenar != 0
    ortak_alan = kenar_alani & np.isfinite(gercek)
    for harita in haritalar:
        ortak_alan &= np.isfinite(harita)

    figur = Figure(figsize=(10.8, 6.8), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    eksenler = figur.subplots(2, 3)
    for eksen, goruntu, baslik in zip(
        eksenler[0], (sol_kenar, sag_kenar, ortak_alan),
        ("Sol Canny kenarları", "Sağ Canny kenarları", f"Ortak ölçüm alanı · {ortak_alan.sum()} piksel"),
    ):
        eksen.imshow(goruntu, cmap="gray", interpolation="nearest")
        eksen.set_title(baslik)
        eksen.axis("off")

    satirlar = []
    for eksen, ad, harita, sure in zip(eksenler[1], adlar, haritalar, sureler):
        tum = fark_olc(harita, gercek)
        kenar = fark_olc(harita, gercek, maske=kenar_alani)
        ortak = fark_olc(harita, gercek, maske=ortak_alan)
        satirlar.append((ad, sure, tum["kapsama"], kenar["kapsama"], ortak["adet"],
                         ortak["mae"], ortak["rmse"], ortak["bad1"]))
        baslik = f"{ad} · {sure:.2f} ms\nOrtak kenar MAE {ortak['mae']:.2f} px"
        renkler = disparite_ciz(eksen, harita, baslik)
        print(f"{ad} | {sure:.3f} ms | Tüm kapsama %{tum['kapsama']:.2f} | Kenar kapsama %{kenar['kapsama']:.2f}")
        print(f"Ortak kenar | {ortak['adet']} piksel | MAE {ortak['mae']:.3f} px | RMSE {ortak['rmse']:.3f} px | Bad1 %{ortak['bad1']:.2f}")

    figur.colorbar(renkler, ax=list(eksenler[1]), shrink=0.75, label="Disparite (px)")
    figur.supxlabel("Kapsama geçerli referansa göredir. Hata aynı kenar piksellerinde ölçülür.", fontsize=10)
    figur_kaydet(figur, cikti)

    harita_yolu = cikti.with_name(f"{cikti.stem}_haritalar.npz")
    np.savez_compressed(
        harita_yolu, seyrek=haritalar[0], yogun_sad=haritalar[1], sgbm=haritalar[2],
        sol_kenar=sol_kenar, sag_kenar=sag_kenar, ortak_alan=ortak_alan,
    )

    tablo = cikti.with_name(f"{cikti.stem}_olcum.csv")
    with tablo.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(("Yöntem", "Ortanca süre (ms)", "Tüm kapsama (%)", "Kenar kapsama (%)",
                         "Ortak kenar pikseli", "Ortak MAE (px)", "Ortak RMSE (px)", "Ortak Bad1 (%)"))
        for ad, sure, tum, kenar, adet, mae, rmse, bad1 in satirlar:
            yazici.writerow((ad, f"{sure:.4f}", f"{tum:.4f}", f"{kenar:.4f}", adet,
                             f"{mae:.4f}", f"{rmse:.4f}", f"{bad1:.4f}"))
    print(f"Ölçüm tablosu {tablo}")


def main():
    args = argumanlari_al("Seyrek ve yoğun stereo eşleştirme karşılaştırması", 5)
    sol, sag, gercek = stereo_verisi_oku()
    yontemler = (
        ("Seyrek SAD", lambda: seyrek_eslestir(sol, sag)),
        ("Yoğun blok SAD", lambda: blok_eslestir(sol, sag, yontem="sad")),
        ("OpenCV StereoSGBM", lambda: opencv_sgbm(sol, sag)),
    )
    onceki_thread = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        sonuclar, sureler = sureleri_olc(yontemler)
    finally:
        cv2.setNumThreads(onceki_thread)

    seyrek, sol_kenar, sag_kenar = sonuclar[0]
    print("Süreler yedi ölçümün ortancasıdır. Seyrek süreye Canny dahildir.")
    karsilastirmayi_kaydet(
        args.cikti, [ad for ad, _ in yontemler], [seyrek, *sonuclar[1:]],
        sureler, gercek, sol_kenar, sag_kenar,
    )


if __name__ == "__main__":
    main()
