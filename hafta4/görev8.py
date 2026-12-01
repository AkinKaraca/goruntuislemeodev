from collections import deque

import numpy as np

from ortak import argumanlari_al, goruntuleri_kaydet, gri_goruntu_oku, tepki_gorseli


def cekirdekle_isle(goruntu, cekirdek):
    yukseklik, genislik = goruntu.shape
    yari_y, yari_x = cekirdek.shape[0] // 2, cekirdek.shape[1] // 2
    kenarli = np.pad(goruntu.astype(np.float32), ((yari_y, yari_y), (yari_x, yari_x)), mode="reflect")
    sonuc = np.zeros((yukseklik, genislik), dtype=np.float32)
    for y, satir in enumerate(cekirdek):
        for x, katsayi in enumerate(satir):
            sonuc += katsayi * kenarli[y:y + yukseklik, x:x + genislik]
    return sonuc


def gurultuyu_bastir(goruntu):
    agirliklar = np.array([1, 4, 6, 4, 1], dtype=np.float32)
    cekirdek = agirliklar[:, None] * agirliklar[None, :] / 256
    return cekirdekle_isle(goruntu, cekirdek)


def sobel_gradyani(goruntu):
    cekirdek_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    gx = cekirdekle_isle(goruntu, cekirdek_x)
    gy = cekirdekle_isle(goruntu, cekirdek_x.T)
    buyukluk = np.hypot(gx, gy)
    yon = np.degrees(np.arctan2(gy, gx)) % 180
    return buyukluk, yon


def en_buyuk_olmayanlari_bastir(buyukluk, yon):
    merkez = buyukluk[1:-1, 1:-1]
    aci = yon[1:-1, 1:-1]
    yonler = (
        ((aci < 22.5) | (aci >= 157.5), buyukluk[1:-1, :-2], buyukluk[1:-1, 2:]),
        ((aci >= 22.5) & (aci < 67.5), buyukluk[:-2, :-2], buyukluk[2:, 2:]),
        ((aci >= 67.5) & (aci < 112.5), buyukluk[:-2, 1:-1], buyukluk[2:, 1:-1]),
        ((aci >= 112.5) & (aci < 157.5), buyukluk[:-2, 2:], buyukluk[2:, :-2]),
    )

    korunacak = np.zeros_like(merkez, dtype=bool)
    for yon_maskesi, onceki, sonraki in yonler:
        korunacak |= yon_maskesi & (merkez > onceki) & (merkez >= sonraki)

    sonuc = np.zeros_like(buyukluk)
    sonuc[1:-1, 1:-1] = np.where(korunacak, merkez, 0)
    return sonuc


def histerezis_esikleme(bastirilmis, dusuk, yuksek):
    if not 0 <= dusuk <= yuksek or yuksek <= 0:
        raise ValueError("Eşikler 0 ≤ düşük ≤ yüksek koşulunu sağlamalı ve yüksek eşik pozitif olmalı.")

    kenar = bastirilmis >= yuksek
    aday = (bastirilmis >= dusuk) & (bastirilmis > 0)
    kuyruk = deque(zip(*np.nonzero(kenar)))
    yukseklik, genislik = kenar.shape
    while kuyruk:
        y, x = kuyruk.popleft()
        for satir in range(max(0, y - 1), min(yukseklik, y + 2)):
            for sutun in range(max(0, x - 1), min(genislik, x + 2)):
                if aday[satir, sutun] and not kenar[satir, sutun]:
                    kenar[satir, sutun] = True
                    kuyruk.append((satir, sutun))
    return kenar.astype(np.uint8) * 255


def canny_asamalari(goruntu, dusuk, yuksek):
    yumusatilmis = gurultuyu_bastir(goruntu)
    buyukluk, yon = sobel_gradyani(yumusatilmis)
    bastirilmis = en_buyuk_olmayanlari_bastir(buyukluk, yon)
    kenarlar = histerezis_esikleme(bastirilmis, dusuk, yuksek)
    return yumusatilmis, buyukluk, bastirilmis, kenarlar


def elle_canny(goruntu, dusuk=40, yuksek=100):
    _, _, _, kenarlar = canny_asamalari(goruntu, dusuk, yuksek)
    return kenarlar


def main():
    args = argumanlari_al("Canny kenar tespitini sıfırdan uygulama", 8)
    gri = gri_goruntu_oku(args.gorsel)
    dusuk, yuksek = 40, 100
    yumusatilmis, buyukluk, bastirilmis, kenarlar = canny_asamalari(gri, dusuk, yuksek)
    goruntuleri_kaydet(
        [
            ("Gri görüntü", gri),
            ("5×5 Gauss", yumusatilmis),
            ("Sobel gradyan büyüklüğü", tepki_gorseli(buyukluk)),
            ("Maksimum olmayanların bastırılması", tepki_gorseli(bastirilmis)),
            ("Histerezis sonucu", kenarlar),
        ],
        args.cikti,
        alt_yazi=f"Düşük eşik {dusuk} | Yüksek eşik {yuksek} | Kenar pikseli {np.count_nonzero(kenarlar)}",
        sutun_sayisi=3,
    )


if __name__ == "__main__":
    main()
