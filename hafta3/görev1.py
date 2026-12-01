from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    islem_modulu,
    satirlari_calistir,
)


def dogrusal_olcekle(goruntu, mod="tek"):
    xp = islem_modulu(mod)
    kaynak = xp.asarray(goruntu)
    yukseklik = kaynak.shape[0]

    def sinirlari_bul(bas, son):
        parca = kaynak[bas:son]
        return int(parca.min()), int(parca.max())

    sinirlar = satirlari_calistir(yukseklik, mod, sinirlari_bul)
    en_kucuk = min(alt for alt, _ in sinirlar)
    en_buyuk = max(ust for _, ust in sinirlar)
    aralik = en_buyuk - en_kucuk
    if aralik == 0:
        return cpuya_al(xp.zeros_like(kaynak)), en_kucuk, en_buyuk

    def parcayi_olcekle(bas, son):
        parca = kaynak[bas:son].astype(xp.int32) - en_kucuk
        return ((parca * 255 + aralik // 2) // aralik).astype(xp.uint8)

    parcalar = satirlari_calistir(yukseklik, mod, parcayi_olcekle)
    return cpuya_al(xp.concatenate(parcalar, axis=0)), en_kucuk, en_buyuk


def main():
    args = argumanlari_al("Düşük kontrastlı görüntüyü doğrusal ölçekleme", 1)
    goruntu = gri_goruntu_oku(args.gorsel, "kontrast")
    sonuc, en_kucuk, en_buyuk = dogrusal_olcekle(goruntu, args.mod)
    ozet = f"Girdi aralığı {en_kucuk}–{en_buyuk} | Çıktı aralığı {sonuc.min()}–{sonuc.max()}"
    print(ozet)
    goruntuleri_kaydet([
        ("Düşük kontrastlı görüntü", goruntu),
        ("Doğrusal ölçekleme", sonuc),
    ], args.cikti, ozet)


if __name__ == "__main__":
    main()
