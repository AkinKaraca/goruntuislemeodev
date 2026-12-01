import numpy as np

from görev1 import KANALLAR, histogramlari_ciz, opencv_kanal_histogramlari
from ortak import argumanlari_al, cpuya_al, figur_kaydet, islem_modulu, renkli_goruntu_oku


def calchist(kanal, xp=np):
    if xp is np:
        histogram = np.zeros(256, dtype=np.int64)
        for piksel in kanal.ravel():
            histogram[piksel] += 1
        return histogram

    histogram = xp.zeros(256, dtype=xp.int32)
    histogram.scatter_add(kanal.ravel().astype(xp.int32), xp.int32(1))
    return histogram.astype(xp.int64)


def elle_kanal_histogramlari(goruntu, mod="cpu"):
    xp = islem_modulu(mod)
    pikseller = xp.asarray(goruntu)
    histogramlar = [calchist(pikseller[:, :, i], xp) for i in range(3)]
    return cpuya_al(xp.stack(histogramlar))


def main():
    args = argumanlari_al("Elle yazılan calcHist ile RGB histogramları", 2)
    goruntu = renkli_goruntu_oku(args.gorsel)
    histogramlar = elle_kanal_histogramlari(goruntu, args.mod)
    referans = opencv_kanal_histogramlari(goruntu)
    hatalar = np.abs(histogramlar - referans).sum(axis=1)
    for (kanal, _), hata in zip(KANALLAR, hatalar):
        print(f"{kanal} kanalının mutlak fark toplamı {hata}")

    ozet = f"Elle calcHist · OpenCV ile toplam mutlak fark {hatalar.sum()}"
    print(ozet)
    figur_kaydet(histogramlari_ciz(goruntu, histogramlar, ozet), args.cikti)


if __name__ == "__main__":
    main()
