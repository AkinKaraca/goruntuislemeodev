from functools import lru_cache

import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, figur_kaydet, gri_goruntu_oku


def goruntu_dizisi(goruntu):
    dizi = np.asarray(goruntu)
    if dizi.ndim != 2 or dizi.size == 0:
        raise ValueError("Görüntü boş olmayan iki boyutlu bir matris olmalı.")
    if not np.issubdtype(dizi.dtype, np.number) or not np.isfinite(dizi).all():
        raise ValueError("Matris sonlu sayılardan oluşmalı.")
    return dizi


@lru_cache(maxsize=8)
def dft_katsayilari(boyut):
    indisler = np.arange(boyut, dtype=np.float64)
    acilar = -2j * np.pi * indisler[:, None] * indisler[None, :] / boyut
    agirliklar = np.exp(acilar)
    agirliklar.flags.writeable = False
    return agirliklar


def dft2(goruntu):
    dizi = goruntu_dizisi(goruntu)
    yukseklik, genislik = dizi.shape
    satir_donusumu = dizi @ dft_katsayilari(genislik).T
    return dft_katsayilari(yukseklik) @ satir_donusumu


def idft2(harmonikler):
    dizi = goruntu_dizisi(harmonikler)
    yukseklik, genislik = dizi.shape
    satir_donusumu = dizi @ dft_katsayilari(genislik).conj().T
    return (dft_katsayilari(yukseklik).conj() @ satir_donusumu) / dizi.size


def spektrum_gorseli(harmonikler):
    merkez = tuple(boyut // 2 for boyut in harmonikler.shape)
    kaydirilmis = np.roll(harmonikler, merkez, axis=(0, 1))
    return np.log1p(np.abs(kaydirilmis))


def main():
    args = argumanlari_al("Görüntünün iki boyutlu ayrık Fourier dönüşümü", 7, gorsel=True)
    goruntu = gri_goruntu_oku(args.gorsel)
    harmonikler = dft2(goruntu)
    yeniden_uretilen = idft2(harmonikler)
    hata = np.max(np.abs(yeniden_uretilen - goruntu))

    figur = Figure(figsize=(8.6, 4.2), layout="constrained")
    eksenler = figur.subplots(1, 2)
    eksenler[0].imshow(goruntu, cmap="gray", vmin=0, vmax=255)
    eksenler[0].set_title("Gri görüntü")
    eksenler[0].axis("off")
    yukseklik, genislik = harmonikler.shape
    sol, alt = -(genislik // 2), -(yukseklik // 2)
    spektrum = eksenler[1].imshow(
        spektrum_gorseli(harmonikler), cmap="magma", origin="lower",
        extent=(sol - 0.5, sol + genislik - 0.5, alt - 0.5, alt + yukseklik - 0.5),
    )
    eksenler[1].set_title("Merkezlenmiş 2B DFT")
    eksenler[1].set_xlabel("Yatay frekans indisi")
    eksenler[1].set_ylabel("Dikey frekans indisi")
    figur.colorbar(spektrum, ax=eksenler[1], label="log(1 + büyüklük)")
    figur_kaydet(figur, args.cikti)

    dizi_yolu = args.cikti.with_name(f"{args.cikti.stem}_harmonikler.npz")
    np.savez_compressed(dizi_yolu, harmonikler=harmonikler)
    print(f"Harmonik matrisi {harmonikler.shape}, en büyük ters dönüşüm farkı {hata:.2e}")
    print(f"Karmaşık harmonikler {dizi_yolu}")


if __name__ == "__main__":
    main()
