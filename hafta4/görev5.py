import cv2
import numpy as np

from görev1 import prewitt_x
from görev2 import prewitt_y
from görev3 import sobel_bilesenleri
from ortak import (
    argumanlari_al,
    cekirdek_uygula,
    gauss_yumusat,
    goruntuleri_kaydet,
    gri_goruntu_oku,
    tepki_gorseli,
)


LAPLACIAN = np.array([
    [0, 1, 0],
    [1, -4, 1],
    [0, 1, 0],
], dtype=np.float32)


def laplacian_tepki(goruntu):
    return cekirdek_uygula(goruntu, LAPLACIAN)


def prewitt_buyukluk(goruntu):
    return np.hypot(prewitt_x(goruntu), prewitt_y(goruntu))


def sobel_buyukluk(goruntu):
    yatay, dikey = sobel_bilesenleri(goruntu)
    return np.hypot(yatay, dikey)


def sifir_gecisleri(tepki, esik_orani=0.12):
    komsuluk = np.ones((3, 3), dtype=np.uint8)
    yerel_alt = cv2.erode(tepki, komsuluk, borderType=cv2.BORDER_REPLICATE)
    yerel_ust = cv2.dilate(tepki, komsuluk, borderType=cv2.BORDER_REPLICATE)
    yerel_fark = yerel_ust - yerel_alt
    tolerans = 1e-4
    esik = max(tolerans, esik_orani * float(yerel_fark.max()))
    kenar = (
        (tepki <= tolerans)
        & (yerel_alt < -tolerans)
        & (yerel_ust > tolerans)
        & (yerel_fark >= esik)
    )
    return kenar.astype(np.uint8) * 255


def main():
    args = argumanlari_al("3×3 Laplacian, Sobel ve Prewitt kenar karşılaştırması", 5)
    gri = gri_goruntu_oku(args.gorsel)
    yumusak = gauss_yumusat(gri)
    laplacian = laplacian_tepki(yumusak)
    goruntuleri_kaydet([
        ("Gri görüntü", gri),
        ("Prewitt gradyan büyüklüğü", tepki_gorseli(prewitt_buyukluk(yumusak))),
        ("Sobel gradyan büyüklüğü", tepki_gorseli(sobel_buyukluk(yumusak))),
        ("Laplacian sıfır geçişleri", sifir_gecisleri(laplacian)),
    ], args.cikti, alt_yazi="Üç kenar filtresinden önce 5×5 Gauss uygulandı.", sutun_sayisi=2)


if __name__ == "__main__":
    main()
