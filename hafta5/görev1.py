import cv2
import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, cpuya_al, figur_kaydet, islem_modulu, renkli_goruntu_oku


KANALLAR = (("Kırmızı (R)", "tab:red"), ("Yeşil (G)", "tab:green"), ("Mavi (B)", "tab:blue"))


def opencv_kanal_histogramlari(goruntu):
    histogramlar = []
    for i in range(3):
        histogram = cv2.calcHist([goruntu], [i], None, [256], [0, 256])
        histogramlar.append(histogram.ravel().astype(np.int64))
    return np.stack(histogramlar)


def kanal_histogramlari(goruntu, mod="cpu"):
    if mod == "cpu":
        return opencv_kanal_histogramlari(goruntu)

    xp = islem_modulu(mod)
    pikseller = xp.asarray(goruntu).reshape(-1, 3)
    histogramlar = [xp.bincount(pikseller[:, i], minlength=256) for i in range(3)]
    return cpuya_al(xp.stack(histogramlar))


def histogramlari_ciz(goruntu, histogramlar, baslik):
    figur = Figure(figsize=(12, 3.5), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.13, h_pad=0.12)
    eksenler = figur.subplots(1, 4)
    eksenler[0].imshow(goruntu)
    eksenler[0].set_title("RGB görüntü")
    eksenler[0].axis("off")
    ust_sinir = max(1, histogramlar.max()) * 1.05

    for eksen, histogram, (kanal, renk) in zip(eksenler[1:], histogramlar, KANALLAR):
        eksen.plot(np.arange(256), histogram, color=renk, linewidth=1)
        eksen.set_title(kanal)
        eksen.set_xlabel("Piksel değeri")
        eksen.set_ylabel("Piksel sayısı")
        eksen.set_xticks((0, 64, 128, 192, 255))
        eksen.set_xlim(0, 255)
        eksen.set_ylim(0, ust_sinir)

    figur.supxlabel(baslik)
    return figur


def main():
    args = argumanlari_al("RGB görüntünün kanal histogramları", 1)
    goruntu = renkli_goruntu_oku(args.gorsel)
    histogramlar = kanal_histogramlari(goruntu, args.mod)
    piksel_sayilari = histogramlar.sum(axis=1)
    for (kanal, _), piksel_sayisi in zip(KANALLAR, piksel_sayilari):
        print(f"{kanal} kanalındaki piksel sayısı {piksel_sayisi}")

    if args.mod == "cuda":
        hata = np.abs(histogramlar - opencv_kanal_histogramlari(goruntu)).sum()
        print(f"OpenCV ile toplam mutlak fark {hata}")

    yontem = "OpenCV calcHist" if args.mod == "cpu" else "CUDA kanal histogramı"
    figur_kaydet(histogramlari_ciz(goruntu, histogramlar, yontem), args.cikti)


if __name__ == "__main__":
    main()
