from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    gri_png_kaydet,
    islem_modulu,
    satirlari_calistir,
)


def histogrami_hesapla(goruntu, mod, xp):
    def parcayi_say(bas, son):
        histogram = xp.zeros(256, dtype=xp.int32)
        pikseller = goruntu[bas:son].ravel()
        if mod == "cuda":
            histogram.scatter_add(pikseller, 1)
        else:
            xp.add.at(histogram, pikseller, 1)
        return histogram

    parcalar = satirlari_calistir(goruntu.shape[0], mod, parcayi_say)
    histogram = xp.zeros(256, dtype=xp.int64)
    for parca in parcalar:
        histogram += parca
    return histogram


def kumulatif_dagilimi_hesapla(histogram):
    kumulatif = histogram.copy()
    adim = 1
    while adim < len(kumulatif):
        kumulatif[adim:] = kumulatif[adim:] + kumulatif[:-adim]
        adim *= 2
    return kumulatif


def histogram_esitle(goruntu, mod="tek"):
    xp = islem_modulu(mod)
    kaynak = xp.asarray(goruntu)
    histogram = histogrami_hesapla(kaynak, mod, xp)
    kumulatif = kumulatif_dagilimi_hesapla(histogram)
    ilk_dolu = int((histogram > 0).argmax())
    en_kucuk_cdf = int(kumulatif[ilk_dolu])
    aralik = kaynak.size - en_kucuk_cdf
    if aralik == 0:
        return cpuya_al(kaynak.copy()), cpuya_al(histogram), cpuya_al(kumulatif)

    degerler = xp.maximum(kumulatif - en_kucuk_cdf, 0)
    tablo = ((degerler * 255 + aralik // 2) // aralik).astype(xp.uint8)

    def parcayi_esitle(bas, son):
        return tablo[kaynak[bas:son]]

    parcalar = satirlari_calistir(kaynak.shape[0], mod, parcayi_esitle)
    sonuc = xp.concatenate(parcalar, axis=0)
    return cpuya_al(sonuc), cpuya_al(histogram), cpuya_al(kumulatif)


def main():
    args = argumanlari_al("Histogram ve kümülatif dağılım ile görüntüyü eşitleme", 2)
    goruntu = gri_goruntu_oku(args.gorsel, "kontrast")
    sonuc, histogram, kumulatif = histogram_esitle(goruntu, args.mod)
    ozet = f"Histogramda {len(histogram)} kutu var. Son CDF değeri {kumulatif[-1]} piksel."
    print(ozet)
    gri_png_kaydet(sonuc, args.cikti)
    karsilastirma_yolu = args.cikti.with_stem(f"{args.cikti.stem}_karsilastirma")
    goruntuleri_kaydet([
        ("Düşük kontrastlı görüntü", goruntu),
        ("Histogram eşitleme", sonuc),
    ], karsilastirma_yolu, ozet)


if __name__ == "__main__":
    main()
