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


def yansiyan_indisler(uzunluk, ek, xp):
    if uzunluk == 1:
        return xp.zeros(uzunluk + ek, dtype=xp.int32)
    donem = 2 * (uzunluk - 1)
    indisler = xp.arange(uzunluk + ek, dtype=xp.int32) % donem
    return xp.minimum(indisler, donem - indisler)


def karo_tablolari(karolar, ust_sinir, xp):
    tonlar = xp.arange(256, dtype=xp.int32)[None, :]
    histogramlar = xp.zeros((len(karolar), 256), dtype=xp.int32)
    indisler = (xp.arange(len(karolar))[:, None], karolar.astype(xp.int32))
    if xp is np:
        np.add.at(histogramlar, indisler, 1)
    else:
        histogramlar.scatter_add(indisler, 1)

    if ust_sinir > 0:
        kirpilmis = xp.minimum(histogramlar, ust_sinir)
        fazlalik = (histogramlar - kirpilmis).sum(axis=1, keepdims=True)
        kalan = fazlalik % 256
        adim = 256 // xp.maximum(kalan, 1)
        ek = (tonlar % adim == 0) & (tonlar // adim < kalan)
        histogramlar = kirpilmis + fazlalik // 256 + ek

    dagilim = histogramlar.copy()
    adim = 1
    while adim < 256:
        dagilim[:, adim:] += dagilim[:, :-adim].copy()
        adim *= 2
    olcek = xp.float32(255 / karolar.shape[1])
    return xp.rint(dagilim.astype(xp.float32) * olcek).astype(xp.uint8)


def karo_agirliklari(ilk, son, karo_boyu, karo_sayisi, xp):
    konum = xp.arange(ilk, son, dtype=xp.float32) * xp.float32(1 / karo_boyu)
    konum -= xp.float32(0.5)
    alt = xp.floor(konum).astype(xp.int32)
    oran = konum - alt.astype(xp.float32)
    return xp.maximum(alt, 0), xp.minimum(alt + 1, karo_sayisi - 1), oran


def elle_clahe(goruntu, mod="tek", kirpma=2.0, izgara=(8, 8)):
    xp = islem_modulu(mod)
    gri = xp.asarray(goruntu)
    yukseklik, genislik = gri.shape
    karo_sutunlari, karo_satirlari = izgara
    uzatilmis = gri
    if yukseklik % karo_satirlari or genislik % karo_sutunlari:
        ek_y = karo_satirlari - yukseklik % karo_satirlari
        ek_x = karo_sutunlari - genislik % karo_sutunlari
        y = yansiyan_indisler(yukseklik, ek_y, xp)
        x = yansiyan_indisler(genislik, ek_x, xp)
        uzatilmis = gri[y[:, None], x[None, :]]

    karo_y = uzatilmis.shape[0] // karo_satirlari
    karo_x = uzatilmis.shape[1] // karo_sutunlari
    alan = karo_y * karo_x
    ust_sinir = max(1, int(kirpma * alan / 256)) if kirpma > 0 else 0
    karolar = uzatilmis.reshape(karo_satirlari, karo_y, karo_sutunlari, karo_x)
    karolar = karolar.transpose(0, 2, 1, 3).reshape(-1, alan)

    def tablo_parcasi(ilk, son):
        return karo_tablolari(karolar[ilk:son], ust_sinir, xp)

    tablolar = xp.concatenate(satirlari_calistir(len(karolar), mod, tablo_parcasi))
    tablolar = tablolar.reshape(karo_satirlari, karo_sutunlari, 256)
    x1, x2, sag = karo_agirliklari(0, genislik, karo_x, karo_sutunlari, xp)
    sol = 1 - sag

    def goruntu_parcasi(ilk, son):
        y1, y2, alt = karo_agirliklari(ilk, son, karo_y, karo_satirlari, xp)
        degerler = gri[ilk:son]
        ust_sira = tablolar[y1[:, None], x1, degerler] * sol
        ust_sira += tablolar[y1[:, None], x2, degerler] * sag
        alt_sira = tablolar[y2[:, None], x1, degerler] * sol
        alt_sira += tablolar[y2[:, None], x2, degerler] * sag
        sonuc = ust_sira * (1 - alt[:, None]) + alt_sira * alt[:, None]
        return xp.rint(sonuc).astype(xp.uint8)

    parcalar = satirlari_calistir(yukseklik, mod, goruntu_parcasi)
    return cpuya_al(xp.concatenate(parcalar))


def main():
    args = argumanlari_al("OpenCV ve elle yazılan CLAHE karşılaştırması", 3)
    gri = gri_goruntu_oku(args.gorsel, "kontrast")
    kirpma = 2.0
    izgara = (8, 8)
    opencv = cv2.createCLAHE(clipLimit=kirpma, tileGridSize=izgara).apply(gri)
    elle = elle_clahe(gri, args.mod, kirpma, izgara)
    fark = np.abs(elle.astype(np.int16) - opencv.astype(np.int16))
    ozet = (
        f"Ortalama mutlak fark {fark.mean():.4f} | En büyük fark {fark.max()} | "
        f"Farklı piksel {np.count_nonzero(fark)}/{fark.size}"
    )
    print(ozet)
    goruntuleri_kaydet(
        [("Düşük kontrastlı görüntü", gri), ("OpenCV CLAHE", opencv), ("Elle CLAHE", elle)],
        args.cikti,
        ozet,
    )


if __name__ == "__main__":
    main()
