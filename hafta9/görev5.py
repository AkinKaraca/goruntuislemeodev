import cv2
import numpy as np

from ortak import argumanlari_al, bgr_oku, goruntuleri_kaydet


def ten_maskesi(goruntu, yontem="ycbcr"):
    if yontem == "rgb":
        mavi, yesil, kirmizi = cv2.split(goruntu.astype(np.int16))
        aciklik = goruntu.max(axis=2) - goruntu.min(axis=2)
        return (
            (kirmizi > 95) & (yesil > 40) & (mavi > 20)
            & (kirmizi > yesil) & (kirmizi > mavi)
            & (kirmizi - yesil > 15) & (aciklik > 15)
        )

    if yontem == "ycbcr":
        y, cr, cb = cv2.split(cv2.cvtColor(goruntu, cv2.COLOR_BGR2YCrCb))
        return (y >= 35) & (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)

    if yontem == "hsv":
        h, s, v = cv2.split(cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV))
        kirmizi_turuncu = (h <= 25) | (h >= 170)
        return kirmizi_turuncu & (s >= 45) & (s <= 205) & (v >= 50)

    raise ValueError(f"Bilinmeyen ten maskesi yöntemi {yontem}")


def ten_disini_kirmizi_yap(goruntu, maske):
    sonuc = goruntu.copy()
    sonuc[~maske] = (0, 0, 255)
    return sonuc


def main():
    args = argumanlari_al("RGB, YCbCr ve HSV ile ten maskesi", 5, gorsel=True)
    goruntu = bgr_oku(args.gorsel, ornek="ten")
    paneller = [("Orijinal", goruntu)]
    for ad, yontem in (("RGB", "rgb"), ("YCbCr", "ycbcr"), ("HSV", "hsv")):
        maske = ten_maskesi(goruntu, yontem)
        adet = int(maske.sum())
        oran = 100 * adet / maske.size
        paneller.append((f"{ad} · %{oran:.2f} ten adayı", ten_disini_kirmizi_yap(goruntu, maske)))
        print(f"{ad} | Ten adayı {adet} / {maske.size} piksel (%{oran:.2f})")

    print("Sabit eşikler ışık, beyaz dengesi ve arka plandaki benzer renklerden etkilenir.")
    goruntuleri_kaydet(paneller, args.cikti, sutun_sayisi=2)


if __name__ == "__main__":
    main()
