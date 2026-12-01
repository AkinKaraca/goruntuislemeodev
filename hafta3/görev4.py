from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    islem_modulu,
    satirlari_calistir,
)


def ortalama_3x3(goruntu, mod="tek"):
    xp = islem_modulu(mod)
    yukseklik, genislik = goruntu.shape
    kenarli = xp.pad(xp.asarray(goruntu), 1, mode="edge")

    def filtrele(baslangic, bitis):
        toplam = xp.zeros((bitis - baslangic, genislik), dtype=xp.uint16)
        for y in range(3):
            for x in range(3):
                toplam += kenarli[baslangic + y:bitis + y, x:x + genislik]
        return ((toplam + 4) // 9).astype(xp.uint8)

    parcalar = satirlari_calistir(yukseklik, mod, filtrele)
    return cpuya_al(xp.concatenate(parcalar, axis=0))


def main():
    args = argumanlari_al("3×3 ortalama filtresiyle gürültüyü bastırma", 4)
    gurultulu = gri_goruntu_oku(args.gorsel, "gauss")
    filtreli = ortalama_3x3(gurultulu, args.mod)
    goruntuleri_kaydet(
        [("Gürültülü görüntü", gurultulu), ("3×3 ortalama filtresi", filtreli)],
        args.cikti,
    )


if __name__ == "__main__":
    main()
