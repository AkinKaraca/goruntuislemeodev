import cv2
import numpy as np

from ortak import argumanlari_al, canny_kenari, goruntuleri_kaydet, renkli_goruntu_oku


def aci_tablosu():
    acilar = np.deg2rad(np.arange(360, dtype=np.float64))
    return np.cos(acilar), np.sin(acilar)


def yaricap_ofsetleri(yaricap, cos_degerleri, sin_degerleri):
    dx = np.rint(yaricap * cos_degerleri).astype(np.int32)
    dy = np.rint(yaricap * sin_degerleri).astype(np.int32)
    ofsetler = np.unique(np.column_stack((dx, dy)), axis=0)
    return ofsetler[:, 0], ofsetler[:, 1]


def yaricap_oylari(kenar_x, kenar_y, sekil, dx, dy):
    yukseklik, genislik = sekil
    oylar = np.zeros(sekil, dtype=np.uint16)
    for fark_x, fark_y in zip(dx, dy):
        merkez_x = kenar_x - fark_x
        merkez_y = kenar_y - fark_y
        gecerli = (
            (merkez_x >= 0) & (merkez_x < genislik)
            & (merkez_y >= 0) & (merkez_y < yukseklik)
        )
        np.add.at(oylar, (merkez_y[gecerli], merkez_x[gecerli]), 1)
    return oylar


def cember_oylari(kenar, yaricaplar):
    yaricaplar = np.asarray(yaricaplar, dtype=np.int32)
    cos_degerleri, sin_degerleri = aci_tablosu()
    kenar_y, kenar_x = np.nonzero(kenar)
    kenar_x = kenar_x.astype(np.int32)
    kenar_y = kenar_y.astype(np.int32)
    oylar = np.zeros((len(yaricaplar), *kenar.shape), dtype=np.uint16)
    cevre_sayilari = np.zeros(len(yaricaplar), dtype=np.int32)
    for i, yaricap in enumerate(yaricaplar):
        dx, dy = yaricap_ofsetleri(yaricap, cos_degerleri, sin_degerleri)
        oylar[i] = yaricap_oylari(kenar_x, kenar_y, kenar.shape, dx, dy)
        cevre_sayilari[i] = len(dx)
    return oylar, cevre_sayilari


def cemberleri_sec(oransal_oylar, yaricaplar, esik):
    yaricap_i, yler, xler = np.nonzero(oransal_oylar >= esik)
    skorlar = oransal_oylar[yaricap_i, yler, xler]
    aday_sirasi = np.argsort(-skorlar, kind="stable")
    bulunanlar = []
    for i in aday_sirasi:
        x, y = int(xler[i]), int(yler[i])
        yaricap = int(yaricaplar[yaricap_i[i]])
        benzer = any(
            (x - mx) ** 2 + (y - my) ** 2 <= 6 ** 2 and abs(yaricap - mr) <= 5
            for mx, my, mr, _ in bulunanlar
        )
        if not benzer:
            bulunanlar.append((x, y, yaricap, float(skorlar[i])))
    return bulunanlar


def cemberleri_ciz(goruntu, cemberler, renk=(65, 245, 177)):
    sonuc = goruntu.copy()
    for x, y, yaricap, _ in cemberler:
        merkez = (int(x), int(y))
        cv2.circle(sonuc, merkez, int(yaricap), renk, 2, cv2.LINE_AA)
        cv2.circle(sonuc, merkez, 2, renk, -1, cv2.LINE_AA)
    return sonuc


def main():
    args = argumanlari_al("Elle Hough çember oylaması", 4, esik=0.50, yaricap=True)
    if not 0 < args.esik <= 1:
        raise SystemExit("Çember oy oranı eşiği 0 ile 1 arasında olmalı.")

    goruntu = renkli_goruntu_oku(args.gorsel, "cember")
    kenar = canny_kenari(goruntu)
    yaricaplar = np.arange(args.min_yaricap, args.max_yaricap + 1, dtype=np.int32)
    oylar, cevre_sayilari = cember_oylari(kenar, yaricaplar)
    oranlar = oylar / cevre_sayilari[:, None, None].astype(np.float32)
    cemberler = cemberleri_sec(oranlar, yaricaplar, args.esik)
    merkez_oylari = np.rint(255 * oranlar.max(axis=0)).astype(np.uint8)

    print(f"Oylama matrisi {oylar.shape} (yarıçap, y, x). Eşik {args.esik:.2f}. {len(cemberler)} çember.")
    for x, y, yaricap, skor in cemberler:
        print(f"Merkez ({x}, {y}) | Yarıçap {yaricap} | Oy oranı {skor:.3f}")
    goruntuleri_kaydet([
        ("Orijinal RGB", goruntu),
        ("Canny kenarları", kenar),
        ("Yarıçaplar boyunca en yüksek oy oranı", merkez_oylari),
        (f"Elle Hough · {len(cemberler)} çember", cemberleri_ciz(goruntu, cemberler)),
    ], args.cikti, alt_yazi=f"Merkez oyu eşiği {args.esik:.2f}", sutun_sayisi=2)

    oylama_yolu = args.cikti.with_name(f"{args.cikti.stem}_oylar.npz")
    np.savez_compressed(oylama_yolu, oylar=oylar, yaricaplar=yaricaplar, cevre_sayilari=cevre_sayilari)
    print(f"Üç boyutlu oylama matrisi {oylama_yolu}")


if __name__ == "__main__":
    main()
