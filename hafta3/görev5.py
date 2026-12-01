import cv2
import numpy as np

from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    islem_modulu,
    satirlari_calistir,
)


def medyan_5x5(goruntu, mod="tek"):
    xp = islem_modulu(mod)
    yukseklik, genislik = goruntu.shape
    kenarli = xp.pad(xp.asarray(goruntu), 2, mode="edge")

    def filtrele(baslangic, bitis):
        pencere = [
            kenarli[baslangic + y:bitis + y, x:x + genislik]
            for y in range(5)
            for x in range(5)
        ]
        medyan = xp.zeros((bitis - baslangic, genislik), dtype=xp.uint8)
        for adim in (128, 64, 32, 16, 8, 4, 2, 1):
            aday = medyan + adim
            adaydan_kucuk = xp.zeros_like(medyan)
            for piksel in pencere:
                adaydan_kucuk += piksel < aday
            medyan = xp.where(adaydan_kucuk <= 12, aday, medyan)
        return medyan

    parcalar = satirlari_calistir(yukseklik, mod, filtrele)
    return cpuya_al(xp.concatenate(parcalar, axis=0))


def main():
    args = argumanlari_al("5×5 medyan filtresiyle tuz ve biber gürültüsünü bastırma", 5)
    gurultulu = gri_goruntu_oku(args.gorsel, "tuz_biber")
    opencv_sonucu = cv2.medianBlur(gurultulu, 5)
    medyan_sonucu = medyan_5x5(gurultulu, args.mod)
    fark = np.abs(opencv_sonucu.astype(np.int16) - medyan_sonucu.astype(np.int16))
    ozet = f"Farklı piksel sayısı {np.count_nonzero(fark)}   En büyük fark {fark.max()}"
    print(ozet)
    goruntuleri_kaydet(
        [
            ("Tuz ve biber gürültüsü", gurultulu),
            ("OpenCV 5×5 medyan", opencv_sonucu),
            ("Elle 5×5 medyan", medyan_sonucu),
        ],
        args.cikti,
        alt_yazi=ozet,
    )


if __name__ == "__main__":
    main()
