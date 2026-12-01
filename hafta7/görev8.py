import numpy as np
from matplotlib.figure import Figure

from görev7 import dft2, goruntu_dizisi, spektrum_gorseli
from ortak import argumanlari_al, figur_kaydet, frekans_yaricaplari, gri_goruntu_oku


GAUSS_SAPMASI = 22.0
TUZ_BIBER_ORANI = 0.10


def gri_duzeyler(goruntu):
    dizi = goruntu_dizisi(goruntu)
    if np.iscomplexobj(dizi) or dizi.min() < 0 or dizi.max() > 255:
        raise ValueError("Gri piksel değerleri 0 ile 255 arasında olmalı.")
    return dizi.astype(np.float64)


def gauss_gurultusu_ekle(goruntu, standart_sapma, rng=None):
    if not np.isfinite(standart_sapma) or standart_sapma < 0:
        raise ValueError("Standart sapma sonlu ve sıfırdan büyük veya sıfıra eşit olmalı.")
    dizi = gri_duzeyler(goruntu)
    rng = np.random.default_rng() if rng is None else rng
    gurultulu = dizi + rng.normal(0, standart_sapma, dizi.shape)
    return np.rint(np.clip(gurultulu, 0, 255)).astype(np.uint8)


def tuz_biber_gurultusu_ekle(goruntu, oran, rng=None):
    if not np.isfinite(oran) or not 0 <= oran <= 1:
        raise ValueError("Tuz-biber gürültü oranı 0 ile 1 arasında olmalı.")
    dizi = np.rint(gri_duzeyler(goruntu)).astype(np.uint8)
    rng = np.random.default_rng() if rng is None else rng
    adet = round(oran * dizi.size)
    indisler = rng.choice(dizi.size, size=adet, replace=False)
    dizi.flat[indisler[:adet // 2]] = 0
    dizi.flat[indisler[adet // 2:]] = 255
    return dizi


def ornek_goruntuler(gorsel=None):
    temiz = gri_goruntu_oku(gorsel)
    gauss = gauss_gurultusu_ekle(temiz, GAUSS_SAPMASI, np.random.default_rng(2027))
    tuz_biber = tuz_biber_gurultusu_ekle(temiz, TUZ_BIBER_ORANI, np.random.default_rng(2028))
    return temiz, gauss, tuz_biber


def yuksek_frekans_enerji_orani(harmonikler, sinir=0.18):
    enerji = np.abs(harmonikler) ** 2
    toplam = enerji.sum() - enerji[0, 0]
    secim = frekans_yaricaplari(harmonikler.shape) >= sinir
    return float(enerji[secim].sum() / toplam) if toplam > 0 else 0.0


def main():
    args = argumanlari_al("Gauss ve tuz-biber gürültüsünün 2B DFT karşılaştırması", 8, gorsel=True)
    goruntuler = ornek_goruntuler(args.gorsel)
    adlar = ("Orijinal", f"Gauss, σ = {GAUSS_SAPMASI:g}", f"Tuz-biber, %{100 * TUZ_BIBER_ORANI:g}")
    harmonikler = [dft2(goruntu) for goruntu in goruntuler]
    spektrumlar = [spektrum_gorseli(harmonik) for harmonik in harmonikler]
    ust_sinir = max(float(spektrum.max()) for spektrum in spektrumlar) or 1.0

    figur = Figure(figsize=(11, 7), layout="constrained")
    eksenler = figur.subplots(2, 3)
    for i, (ad, goruntu, spektrum) in enumerate(zip(adlar, goruntuler, spektrumlar)):
        eksenler[0, i].imshow(goruntu, cmap="gray", vmin=0, vmax=255)
        eksenler[0, i].set_title(ad)
        eksenler[0, i].axis("off")
        gosterim = eksenler[1, i].imshow(spektrum, cmap="magma", vmin=0, vmax=ust_sinir)
        eksenler[1, i].set_title("Merkezlenmiş spektrum")
        eksenler[1, i].axis("off")
        oran = yuksek_frekans_enerji_orani(harmonikler[i])
        print(f"{ad} | ≥0,18 çevrim/piksel enerji payı, DC hariç %{100 * oran:.2f}")

    figur.colorbar(gosterim, ax=eksenler[1, :], label="log(1 + büyüklük)")
    figur_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
