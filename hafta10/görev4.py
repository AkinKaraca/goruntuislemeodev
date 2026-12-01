from time import perf_counter

import numpy as np
from matplotlib.figure import Figure

from görev2 import blok_maliyetleri
from ortak import argumanlari_al, disparite_ciz, fark_olc, figur_kaydet, stereo_verisi_oku


def yol_adimi(simdiki, onceki, p1, p2):
    onceki_en_dusuk = onceki.min(axis=-1, keepdims=True)
    gecis = np.minimum(onceki, onceki_en_dusuk + p2)
    np.minimum(gecis[:, 1:], onceki[:, :-1] + p1, out=gecis[:, 1:])
    np.minimum(gecis[:, :-1], onceki[:, 1:] + p1, out=gecis[:, :-1])
    return simdiki + (gecis - onceki_en_dusuk)


def yonu_biriktir(maliyet, gecerli, toplam, ileri, yanal, p1, p2, gecersiz):
    satir_sayisi, genislik, _ = maliyet.shape
    satirlar = range(satir_sayisi) if ileri else range(satir_sayisi - 1, -1, -1)
    bas = max(yanal, 0)
    son = genislik + min(yanal, 0)
    simdiki_dilim = slice(bas, son)
    onceki_dilim = slice(bas - yanal, son - yanal)
    onceki = None

    for i in satirlar:
        simdiki = maliyet[i].copy()
        if onceki is not None:
            simdiki[simdiki_dilim] = yol_adimi(
                simdiki[simdiki_dilim], onceki[onceki_dilim], p1, p2
            )
            simdiki[~gecerli[i]] = gecersiz
        toplam[i] += simdiki
        onceki = simdiki


def yollari_topla(maliyet, p1, p2):
    maliyet = np.asarray(maliyet, dtype=np.float32)
    if maliyet.ndim != 3 or maliyet.size == 0:
        raise ValueError("Maliyet hacmi boş olmayan üç boyutlu bir dizi olmalıdır.")
    if not np.isfinite(p1) or not np.isfinite(p2) or not 0 <= p1 <= p2:
        raise ValueError("Cezalar sonlu olmalı ve 0 ≤ P1 ≤ P2 koşulunu sağlamalıdır.")

    gecerli = np.isfinite(maliyet)
    en_yuksek = maliyet.max(where=gecerli, initial=0.0)
    ust_sinir = float(en_yuksek) + 2 * float(p2) + 1.0
    if ust_sinir > np.finfo(np.float32).max / 8:
        raise ValueError("Maliyetler ve cezalar float32 toplama sınırını aşıyor.")
    gecersiz = np.float32(ust_sinir)
    maliyet = np.where(gecerli, maliyet, gecersiz)
    toplam = np.zeros_like(maliyet)

    for ileri in (True, False):
        for yanal in (-1, 0, 1):
            yonu_biriktir(maliyet, gecerli, toplam, ileri, yanal, p1, p2, gecersiz)
        yonu_biriktir(
            maliyet.swapaxes(0, 1), gecerli.swapaxes(0, 1), toplam.swapaxes(0, 1),
            ileri, 0, p1, p2, gecersiz,
        )

    toplam[~gecerli] = np.inf
    return toplam


def farki_sec(toplam):
    fark = toplam.argmin(axis=-1).astype(np.float32)
    fark[~np.isfinite(toplam.min(axis=-1))] = np.nan
    return fark


def yari_global_eslestir(sol, sag, p1=2.0, p2=12.0, blok=9, en_buyuk_fark=31):
    maliyet = blok_maliyetleri(sol, sag, "sad", blok, en_buyuk_fark)
    return farki_sec(yollari_topla(maliyet, p1, p2))


def main():
    args = argumanlari_al("Sekiz yönde yarı küresel blok eşleştirme", 4)
    sol, sag, gercek = stereo_verisi_oku()
    maliyet = blok_maliyetleri(sol, sag, "sad", 9, 31)
    figur = Figure(figsize=(10, 7), layout="constrained")
    eksenler = figur.subplots(2, 2)
    renk = disparite_ciz(eksenler[0, 0], gercek, "1. görünüme taşınan referans")
    ayarlar = [("Cezasız", 0, 0), ("Orta düzey", 2, 12), ("Güçlü", 8, 40)]
    haritalar = []

    for eksen, (ad, p1, p2) in zip(eksenler.flat[1:], ayarlar):
        baslangic = perf_counter()
        fark = farki_sec(yollari_topla(maliyet, p1, p2))
        sure = (perf_counter() - baslangic) * 1000
        haritalar.append(fark)
        sonuc = fark_olc(fark, gercek)
        disparite_ciz(
            eksen, fark, f"{ad} · P1={p1}, P2={p2}\nMAE {sonuc['mae']:.2f} px"
        )
        print(
            f"{ad} | MAE {sonuc['mae']:.3f} px | RMSE {sonuc['rmse']:.3f} px | "
            f"Bad-1 %{sonuc['bad1']:.2f} | Kapsama %{sonuc['kapsama']:.2f} | {sure:.1f} ms"
        )

    figur.suptitle("Elle yazılan yarı küresel blok eşleştirme · 8 yön")
    figur.colorbar(renk, ax=eksenler.ravel().tolist(), label="Disparite (piksel)", shrink=0.83)
    figur_kaydet(figur, args.cikti)
    harita_yolu = args.cikti.with_name(f"{args.cikti.stem}_haritalar.npz")
    np.savez_compressed(harita_yolu, farklar=haritalar, cezalar=[(p1, p2) for _, p1, p2 in ayarlar])


if __name__ == "__main__":
    main()
