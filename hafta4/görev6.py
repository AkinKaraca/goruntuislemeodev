import numpy as np

from görev5 import laplacian_tepki, prewitt_buyukluk, sifir_gecisleri, sobel_buyukluk
from ortak import (
    argumanlari_al,
    cekirdek_uygula,
    gauss_yumusat,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    tepki_gorseli,
)


def log_cekirdegi(sigma=1.2):
    y, x = np.mgrid[-3:4, -3:4]
    yaricap_kare = x * x + y * y
    varyans = sigma * sigma
    gauss = np.exp(-yaricap_kare / (2 * varyans)) / (2 * np.pi * varyans)
    cekirdek = gauss * (yaricap_kare - 2 * varyans) / (varyans * varyans)
    cekirdek -= cekirdek.mean()
    return (cekirdek / np.abs(cekirdek).sum()).astype(np.float32)


def log_tepki(goruntu):
    return cekirdek_uygula(goruntu, log_cekirdegi())


def ortak_olcekli_goruntuler(birinci, ikinci):
    birlesik = tepki_gorseli(np.concatenate((birinci, ikinci), axis=0))
    return birlesik[:len(birinci)], birlesik[len(birinci):]


def main():
    args = argumanlari_al("7×7 LoG ve Gauss ön işleminin karşılaştırılması", 6)
    gri = gri_goruntu_oku(args.gorsel)
    yumusak = gauss_yumusat(gri)

    prewitt, prewitt_gauss = ortak_olcekli_goruntuler(
        prewitt_buyukluk(gri), prewitt_buyukluk(yumusak)
    )
    sobel, sobel_gauss = ortak_olcekli_goruntuler(sobel_buyukluk(gri), sobel_buyukluk(yumusak))
    laplacian = sifir_gecisleri(laplacian_tepki(gri))
    laplacian_gauss = sifir_gecisleri(laplacian_tepki(yumusak))
    log_kenar = sifir_gecisleri(log_tepki(gri))

    goruntuleri_kaydet([
        ("Gri görüntü", gri),
        ("Prewitt · Gauss öncesi", prewitt),
        ("Sobel · Gauss öncesi", sobel),
        ("Laplacian · Gauss öncesi", laplacian),
        ("7×7 LoG · σ = 1,2", log_kenar),
        ("Prewitt · Gauss sonrası", prewitt_gauss),
        ("Sobel · Gauss sonrası", sobel_gauss),
        ("Laplacian · Gauss sonrası", laplacian_gauss),
    ], args.cikti, alt_yazi="Prewitt ve Sobel çiftleri kendi içinde aynı parlaklık ölçeğinde.", sutun_sayisi=4)


if __name__ == "__main__":
    main()
