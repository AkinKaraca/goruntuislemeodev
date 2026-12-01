import numpy as np

from ortak import argumanlari_al, cekirdek_uygula, gauss_yumusat, goruntuleri_kaydet, gri_goruntu_oku, tepki_gorseli


SOBEL_X = (
    (-1, 0, 1),
    (-2, 0, 2),
    (-1, 0, 1),
)
SOBEL_Y = (
    (-1, -2, -1),
    (0, 0, 0),
    (1, 2, 1),
)


def sobel_bilesenleri(goruntu):
    gx = cekirdek_uygula(goruntu, SOBEL_X)
    gy = cekirdek_uygula(goruntu, SOBEL_Y)
    return gx, gy


def main():
    args = argumanlari_al("Gauss yumuşatma sonrası yatay ve dikey Sobel filtreleri", 3)
    gri = gri_goruntu_oku(args.gorsel)
    yumusak = gauss_yumusat(gri)
    gx, gy = sobel_bilesenleri(yumusak)
    buyukluk = np.hypot(gx, gy)
    goruntuleri_kaydet(
        [
            ("Gri görüntü", gri),
            ("5×5 Gauss", yumusak),
            ("Sobel X |Gx|", tepki_gorseli(gx)),
            ("Sobel Y |Gy|", tepki_gorseli(gy)),
            ("Gradyan büyüklüğü", tepki_gorseli(buyukluk)),
        ],
        args.cikti,
        "Sobel X dikey, Sobel Y yatay kenarları vurgular. Büyüklük her iki bileşeni birleştirir.",
    )


if __name__ == "__main__":
    main()
