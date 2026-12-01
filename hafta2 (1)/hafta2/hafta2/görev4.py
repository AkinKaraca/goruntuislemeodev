import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, dorde_bol, gri_goruntu_oku, parcalari_isle, sonucu_kaydet


def histogram_hesapla(parca):
    return np.bincount(parca.ravel(), minlength=256)


def histogramlari_hesapla(girdiler, thread_sayisi):
    parca_histogramlari = parcalari_isle(histogram_hesapla, girdiler, thread_sayisi)
    ana_histogram = np.sum(parca_histogramlari, axis=0)
    return np.vstack([*parca_histogramlari, ana_histogram])


def histogram_ciz(eksen, histogram, baslik):
    eksen.step(np.arange(256), histogram, where="mid", color="dimgray")
    eksen.set(xlim=(0, 255), ylim=(0, None), title=baslik)
    eksen.set_xticks([0, 64, 128, 192, 255])
    eksen.set_xlabel("Piksel değeri")
    eksen.set_ylabel("Piksel sayısı")


def main():
    args = argumanlari_al("Dört thread ile görüntü histogramı", "görev4.png")
    gri = gri_goruntu_oku(args.gorsel)
    girdiler = [(parca,) for parca in dorde_bol(gri)]
    *parca_histogramlari, ana_histogram = histogramlari_hesapla(girdiler, 4)
    if not np.array_equal(ana_histogram, histogram_hesapla(gri)):
        raise RuntimeError("Birleşik histogram tüm görüntünün histogramıyla uyuşmuyor.")

    figur = Figure(figsize=(12, 6), layout="constrained")
    alan = figur.add_gridspec(2, 3)
    konumlar = ("Sol üst", "Sağ üst", "Sol alt", "Sağ alt")
    ust_sinir = max(histogram.max() for histogram in parca_histogramlari) * 1.08
    for i, (konum, histogram) in enumerate(zip(konumlar, parca_histogramlari)):
        eksen = figur.add_subplot(alan[i // 2, i % 2])
        histogram_ciz(eksen, histogram, f"{konum} histogramı")
        eksen.set_ylim(0, ust_sinir)
    histogram_ciz(figur.add_subplot(alan[:, 2]), ana_histogram, "Ana histogram")

    print(f"Ana histogramın toplamı {ana_histogram.sum()} piksel.")
    sonucu_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
