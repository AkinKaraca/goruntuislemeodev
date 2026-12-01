import cv2
import numpy as np

from ortak import argumanlari_al, bgr_oku, goruntu_kaydet, goruntuleri_kaydet


def hsi_donustur(bgr):
    mavi, yesil, kirmizi = np.moveaxis(bgr.astype(np.float32) / 255, -1, 0)
    toplam = kirmizi + yesil + mavi
    en_kucuk = np.minimum(np.minimum(kirmizi, yesil), mavi)
    oran = np.divide(3 * en_kucuk, toplam, out=np.ones_like(toplam), where=toplam > 0)
    doygunluk = 1 - oran
    aci = np.arctan2(np.sqrt(3) * (yesil - mavi), 2 * kirmizi - yesil - mavi)
    tur = 2 * np.pi
    ton = np.mod(aci, tur) / tur
    ton = np.where(np.maximum(np.maximum(kirmizi, yesil), mavi) > en_kucuk, ton, 0)
    return np.stack((
        np.minimum(np.floor(256 * ton), 255),
        np.rint(np.clip(doygunluk, 0, 1) * 255),
        np.rint(toplam * 85),
    ), axis=-1).astype(np.uint8)


def main():
    args = argumanlari_al("BMP görüntüsünü HSV, HSI, YUV ve CIE Lab uzaylarına dönüştür", 4, gorsel=True)
    bgr = bgr_oku(args.gorsel)
    klasor = args.cikti.with_name(f"{args.cikti.stem}_dosyalar")
    donusumler = (
        ("HSV", ("H", "S", "V"), cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)),
        ("HSI", ("H", "S", "I"), hsi_donustur(bgr)),
        ("YUV", ("Y", "U", "V"), cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)),
        ("Lab", ("L*", "a*", "b*"), cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)),
    )

    isaretler = []
    for ad, kanallar, dizi in donusumler:
        yol = klasor / f"{ad}.bmp"
        goruntu_kaydet(dizi, yol)
        print(f"{ad} bileşenleri kaydedildi ({yol})")
        for i, kanal in enumerate(kanallar):
            isaretler.append((f"{ad} · {kanal}", dizi[:, :, i]))

    kodlama = "\n".join((
        "Her BMP pikselinde üç adet 8 bit alan bulunur. OpenCV dosyayı yeniden okuduğunda alanlar aşağıdaki bileşen sırasını verir.",
        "HSV (H, S, V) | H 0–179, her adım 2° | S ve V 0–255",
        "HSI (H, S, I) | H 0–255, her adım 360°/256 | S ve I 0–255 | I, RGB aritmetik ortalamasıdır.",
        "YUV (Y, U, V) | Y 0–255 | U ve V renk farkı bileşenleri, nötr değer 128",
        "CIE Lab (L*, a*, b*) | L* 0–100 aralığından 0–255'e ölçeklidir | a* ve b* için 128 eklenir.",
        "Standart BMP görüntüleyicileri sayısal alanları renk kanalı olarak yorumlar. Önizleme her bileşeni gri düzeyde ayrı ayrı gösterir.",
        "OpenCV dönüşümleri https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html",
    ))
    (klasor / "kanal_kodlari.txt").write_text(kodlama + "\n", encoding="utf-8")
    goruntuleri_kaydet(isaretler, args.cikti, "Dönüştürülmüş bileşenlerin 8 bit kodları", sutun_sayisi=3)


if __name__ == "__main__":
    main()
