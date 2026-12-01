from ortak import argumanlari_al, cekirdek_uygula, gauss_yumusat, goruntuleri_kaydet, gri_goruntu_oku, tepki_gorseli


PREWITT_Y = (
    (-1, -1, -1),
    (0, 0, 0),
    (1, 1, 1),
)


def prewitt_y(goruntu):
    return cekirdek_uygula(goruntu, PREWITT_Y)


def main():
    args = argumanlari_al("Gauss yumuşatma sonrası Prewitt Y filtresi", 2)
    gri = gri_goruntu_oku(args.gorsel)
    yumusak = gauss_yumusat(gri)
    tepki = prewitt_y(yumusak)
    goruntuleri_kaydet(
        [("Gri görüntü", gri), ("5×5 Gauss", yumusak), ("Prewitt Y |Gy|", tepki_gorseli(tepki))],
        args.cikti,
        "Y yönündeki parlaklık değişimi yatay kenarları belirginleştirir.",
    )


if __name__ == "__main__":
    main()
