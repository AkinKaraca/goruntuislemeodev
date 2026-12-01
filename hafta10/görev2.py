import cv2
import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, disparite_ciz, fark_olc, figur_kaydet, stereo_verisi_oku


def blok_ortalamasi(degerler, blok):
    return cv2.boxFilter(degerler, -1, (blok, blok), normalize=True, borderType=cv2.BORDER_CONSTANT)


def sad_maliyeti(sol, sag, blok):
    return blok_ortalamasi(np.abs(sol - sag), blok)


def ssd_maliyeti(sol, sag, blok):
    fark = sol - sag
    return blok_ortalamasi(fark * fark, blok)


def zncc_maliyeti(sol, sag, blok):
    sol_orta = blok_ortalamasi(sol, blok)
    sag_orta = blok_ortalamasi(sag, blok)
    kovaryans = blok_ortalamasi(sol * sag, blok) - sol_orta * sag_orta
    sol_varyans = np.maximum(blok_ortalamasi(sol * sol, blok) - sol_orta ** 2, 0)
    sag_varyans = np.maximum(blok_ortalamasi(sag * sag, blok) - sag_orta ** 2, 0)
    payda = np.sqrt(sol_varyans * sag_varyans)

    gecerli = (sol_varyans > 1e-8) & (sag_varyans > 1e-8)
    benzerlik = np.divide(kovaryans, payda, out=np.zeros_like(kovaryans), where=gecerli)
    maliyet = 1 - np.clip(benzerlik, -1, 1)
    maliyet[~gecerli] = np.inf
    return maliyet


def blok_maliyetleri(sol, sag, yontem="sad", blok=9, en_buyuk_fark=31):
    sol = np.asarray(sol)
    sag = np.asarray(sag)
    if sol.ndim != 2 or sol.shape != sag.shape or not sol.size:
        raise ValueError("Stereo görüntüler aynı boyutta iki boyutlu diziler olmalı.")
    if not isinstance(blok, (int, np.integer)) or blok < 1 or blok % 2 == 0:
        raise ValueError("Blok boyutu pozitif tek sayı olmalı.")
    if not isinstance(en_buyuk_fark, (int, np.integer)) or en_buyuk_fark < 0:
        raise ValueError("En büyük fark negatif olmayan bir tam sayı olmalı.")

    maliyet_fonksiyonlari = {"sad": sad_maliyeti, "ssd": ssd_maliyeti, "zncc": zncc_maliyeti}
    if yontem not in maliyet_fonksiyonlari:
        raise ValueError("Yöntem sad, ssd veya zncc olmalı.")
    maliyet_fonksiyonu = maliyet_fonksiyonlari[yontem]
    islem_turu = np.float64 if yontem == "zncc" else np.float32
    sol = sol.astype(islem_turu, copy=False)
    sag = sag.astype(islem_turu, copy=False)

    yukseklik, genislik = sol.shape
    yari = blok // 2
    maliyet = np.full((yukseklik, genislik, en_buyuk_fark + 1), np.inf, dtype=np.float32)
    if yukseklik < blok or genislik < blok:
        return maliyet

    y = slice(yari, yukseklik - yari)
    son_fark = min(en_buyuk_fark, genislik - blok)
    for fark in range(son_fark + 1):
        genislik_ortak = genislik - fark
        sol_bloklar = sol[:, fark:]
        sag_bloklar = sag[:, :genislik_ortak]
        karsilastirma = maliyet_fonksiyonu(sol_bloklar, sag_bloklar, blok)
        maliyet[y, fark + yari:genislik - yari, fark] = karsilastirma[y, yari:genislik_ortak - yari]
    return maliyet


def blok_eslestir(sol, sag, yontem="sad", blok=9, en_buyuk_fark=31):
    maliyet = blok_maliyetleri(sol, sag, yontem, blok, en_buyuk_fark)
    indis = np.argmin(maliyet, axis=2)
    en_iyi = np.take_along_axis(maliyet, indis[..., None], axis=2)[..., 0]
    fark = indis.astype(np.float32)
    fark[~np.isfinite(en_iyi)] = np.nan
    return fark


def main():
    args = argumanlari_al("SAD ile elle yoğun blok eşleştirme", 2)
    sol, sag, gercek = stereo_verisi_oku()
    fark = blok_eslestir(sol, sag)
    olcum = fark_olc(fark, gercek)
    print(
        f"SAD · 9×9 blok · 0–31 piksel | kapsama %{olcum['kapsama']:.2f} | "
        f"MAE {olcum['mae']:.3f} piksel | RMSE {olcum['rmse']:.3f} piksel | "
        f"hata >1 piksel %{olcum['bad1']:.2f}"
    )

    figur = Figure(figsize=(9, 7), layout="constrained")
    eksenler = figur.subplots(2, 2)
    for eksen, goruntu, ad in zip(eksenler[0], (sol, sag), ("Görünüm 1 (sol)", "Görünüm 3 (sağ)")):
        eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=255)
        eksen.set_title(ad)
        eksen.axis("off")
    harita = disparite_ciz(eksenler[1, 0], fark, "Elle blok eşleştirme · SAD")
    disparite_ciz(eksenler[1, 1], gercek, "Görünüm 1’e taşınan referans")
    figur.colorbar(harita, ax=list(eksenler[1]), label="Fark (piksel)", shrink=0.86)
    figur_kaydet(figur, args.cikti)
    np.savez_compressed(args.cikti.with_stem(f"{args.cikti.stem}_harita").with_suffix(".npz"), fark=fark)


if __name__ == "__main__":
    main()
