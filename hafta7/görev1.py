import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, figur_kaydet


ORNEKLEME_HIZI = 256.0
ORNEK_UZUNLUK = 256
ORNEK_FREKANS = 8.0
ORNEK_GENLIK = 3.0
ORNEK_FAZ = np.pi / 6


def sinus_doldur(vektor, faz, genlik, *, frekans=None, periyot=None, ornekleme_hizi=ORNEKLEME_HIZI):
    if not isinstance(vektor, np.ndarray) or not np.issubdtype(vektor.dtype, np.floating):
        raise ValueError("Vektör ondalıklı değerleri saklayabilen bir NumPy dizisi olmalı.")
    boyut = vektor.size
    if vektor.ndim != 1 or boyut == 0 or boyut & (boyut - 1):
        raise ValueError("Vektör tek boyutlu olmalı ve uzunluğu 2'nin kuvveti olmalı.")
    if not vektor.flags.writeable:
        raise ValueError("Vektör yazılabilir olmalı.")
    if (frekans is None) == (periyot is None):
        raise ValueError("Frekans ve periyot seçeneklerinden birini verin.")
    if not np.isfinite([faz, genlik, ornekleme_hizi]).all() or genlik < 0 or ornekleme_hizi <= 0:
        raise ValueError("Faz sonlu, genlik sonlu ve negatif olmayan, örnekleme hızı pozitif olmalı.")

    if periyot is not None:
        if not np.isfinite(periyot) or periyot <= 0:
            raise ValueError("Periyot sonlu ve pozitif olmalı.")
        frekans = 1.0 / periyot
    if not np.isfinite(frekans) or frekans < 0:
        raise ValueError("Frekans sonlu ve negatif olmayan bir değer olmalı.")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        zaman = np.arange(boyut, dtype=np.float64) / ornekleme_hizi
        degerler = (genlik * np.sin(2 * np.pi * frekans * zaman + faz)).astype(vektor.dtype)
    if not np.isfinite(degerler).all():
        raise ValueError("Hesaplanan örnekler bu vektörde sonlu değerler olarak saklanamıyor.")
    vektor[:] = degerler
    return vektor


def ornek_sinus():
    zaman = np.arange(ORNEK_UZUNLUK) / ORNEKLEME_HIZI
    vektor = np.zeros(ORNEK_UZUNLUK)
    sinus_doldur(vektor, ORNEK_FAZ, ORNEK_GENLIK, frekans=ORNEK_FREKANS)
    return zaman, vektor


def main():
    args = argumanlari_al("Sinüs vektörünü doldurma ve görselleştirme", 1)
    zaman, vektor = ornek_sinus()
    sik_hiz = 8 * ORNEKLEME_HIZI
    sik_vektor = np.zeros(8 * vektor.size)
    sinus_doldur(sik_vektor, ORNEK_FAZ, ORNEK_GENLIK, frekans=ORNEK_FREKANS, ornekleme_hizi=sik_hiz)
    sik_zaman = np.arange(sik_vektor.size) / sik_hiz

    figur = Figure(figsize=(10, 4.6), layout="constrained")
    eksen = figur.subplots()
    eksen.plot(sik_zaman, sik_vektor, color="tab:blue", label="Sinüs dalgası")
    eksen.scatter(zaman, vektor, s=14, color="tab:orange", label="Vektör örnekleri", zorder=3)
    eksen.set(title="Doldurulan sinüs vektörü", xlabel="Zaman (s)", ylabel="Genlik", xlim=(0, zaman[-1]))
    eksen.grid(alpha=0.25)
    eksen.legend(loc="upper right")
    print("256 örnek · 256 Hz örnekleme · 8 Hz sinüs · Genlik 3 · Faz π/6 rad")
    figur_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
