from ortak import argumanlari_al, cekirdek_uygula, gauss_yumusat, goruntuleri_kaydet, gri_goruntu_oku, tepki_gorseli


PREWITT_X = (
    (-1, 0, 1),
    (-1, 0, 1),
    (-1, 0, 1),
)


def prewitt_x(goruntu):
    return cekirdek_uygula(goruntu, PREWITT_X)


def main():
    args = argumanlari_al("Gauss yumuşatma sonrası Prewitt X filtresi", 1)
    gri = gri_goruntu_oku(args.gorsel)
    yumusak = gauss_yumusat(gri)
    tepki = prewitt_x(yumusak)
    goruntuleri_kaydet(
        [("Gri görüntü", gri), ("5×5 Gauss", yumusak), ("Prewitt X |Gx|", tepki_gorseli(tepki))],
        args.cikti,
        "X yönündeki parlaklık değişimi dikey kenarları belirginleştirir.",
    )


if __name__ == "__main__":
    main()
