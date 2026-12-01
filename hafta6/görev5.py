import numpy as np
from matplotlib.figure import Figure

from görev4 import aci_tablosu, cemberleri_ciz, yaricap_ofsetleri, yaricap_oylari
from ortak import argumanlari_al, canny_kenari, figur_kaydet, renkli_goruntu_oku


EN_AZ_YARICAP_FARKI = 7


def es_merkez_oylari(kenar, yaricaplar, en_az_fark=EN_AZ_YARICAP_FARKI):
    yaricaplar = tuple(yaricaplar)
    kenar_y, kenar_x = np.nonzero(kenar)
    cos_degerleri, sin_degerleri = aci_tablosu()
    boyut = (len(yaricaplar), *kenar.shape)
    halka_oylari = np.zeros(boyut, dtype=np.float32)
    ortak_oylar = np.zeros(boyut, dtype=np.float32)

    for i, yaricap in enumerate(yaricaplar):
        dx, dy = yaricap_ofsetleri(yaricap, cos_degerleri, sin_degerleri)
        oylar = yaricap_oylari(kenar_x, kenar_y, kenar.shape, dx, dy)
        halka_oylari[i] = oylar / len(dx)

        for j in range(i):
            if abs(yaricap - yaricaplar[j]) < en_az_fark:
                continue
            cift_oyu = np.minimum(halka_oylari[i], halka_oylari[j])
            np.maximum(ortak_oylar[i], cift_oyu, out=ortak_oylar[i])
            np.maximum(ortak_oylar[j], cift_oyu, out=ortak_oylar[j])

    return ortak_oylar


def es_merkezleri_bul(oylar, yaricaplar, esik, en_az_fark=EN_AZ_YARICAP_FARKI, merkez_araligi=8):
    if not 0 < esik <= 1:
        raise ValueError("Ortak oy eşiği 0'dan büyük ve 1'den küçük veya eşit olmalı.")

    yaricaplar = np.asarray(yaricaplar)
    merkez_oylari = oylar.max(axis=0)
    aday_y, aday_x = np.nonzero(merkez_oylari >= esik)
    sira = np.argsort(-merkez_oylari[aday_y, aday_x], kind="stable")
    merkezler = []
    cemberler = []

    for i in sira:
        x, y = int(aday_x[i]), int(aday_y[i])
        if any((x - mx)**2 + (y - my)**2 < merkez_araligi**2 for mx, my in merkezler):
            continue

        merkezdeki_oylar = oylar[:, y, x]
        secilenler = []
        for r in np.argsort(-merkezdeki_oylar, kind="stable"):
            puan = float(merkezdeki_oylar[r])
            if puan < esik:
                break
            yaricap = int(yaricaplar[r])
            if all(abs(yaricap - onceki) >= en_az_fark for onceki, _ in secilenler):
                secilenler.append((yaricap, puan))

        if len(secilenler) >= 2:
            merkezler.append((x, y))
            cemberler.extend((x, y, yaricap, puan) for yaricap, puan in sorted(secilenler))

    return cemberler


def sonuclari_kaydet(goruntu, kenar, oylar, cemberler, esik, cikti):
    figur = Figure(figsize=(9, 7), layout="constrained")
    eksenler = figur.subplots(2, 2).ravel()
    eksenler[0].imshow(goruntu)
    eksenler[0].set_title("Orijinal görüntü")
    eksenler[1].imshow(kenar, cmap="gray", vmin=0, vmax=255)
    eksenler[1].set_title("Canny kenarları")
    harita = eksenler[2].imshow(oylar.max(axis=0), cmap="magma", vmin=0, vmax=1)
    eksenler[2].set_title("Yarıçaplar boyunca en yüksek ortak oy")
    figur.colorbar(harita, ax=eksenler[2], fraction=0.05, pad=0.03)
    eksenler[3].imshow(cemberleri_ciz(goruntu, cemberler))
    eksenler[3].set_title("Eş merkezli çemberler")
    for eksen in eksenler:
        eksen.axis("off")

    merkez_sayisi = len({(x, y) for x, y, _, _ in cemberler})
    figur.supxlabel(f"Ortak oy eşiği {esik:.2f}   |   Merkez {merkez_sayisi}   |   Çember {len(cemberler)}")
    figur_kaydet(figur, cikti)


def main():
    args = argumanlari_al("Ortak merkez oylamasıyla eş merkezli çemberler", 5, esik=0.45, yaricap=True)
    if not 0 < args.esik <= 1:
        raise SystemExit("Ortak oy eşiği 0'dan büyük ve 1'den küçük veya eşit olmalı.")
    if args.max_yaricap - args.min_yaricap < EN_AZ_YARICAP_FARKI:
        raise SystemExit(f"Yarıçap aralığı en az {EN_AZ_YARICAP_FARKI} piksel olmalı.")

    goruntu = renkli_goruntu_oku(args.gorsel, "es_merkez")
    kenar = canny_kenari(goruntu)
    yaricaplar = np.arange(args.min_yaricap, args.max_yaricap + 1)
    oylar = es_merkez_oylari(kenar, yaricaplar)
    cemberler = es_merkezleri_bul(oylar, yaricaplar, args.esik)

    for x, y, yaricap, puan in cemberler:
        print(f"Merkez ({x}, {y})  yarıçap {yaricap}  ortak oy {puan:.3f}")
    print(f"Eşiği geçen eş merkezli çember sayısı {len(cemberler)}")
    sonuclari_kaydet(goruntu, kenar, oylar, cemberler, args.esik, args.cikti)

    oy_yolu = args.cikti.with_name(f"{args.cikti.stem}_oylar.npz")
    np.savez_compressed(oy_yolu, oylar=oylar, yaricaplar=yaricaplar)
    print(f"3B ortak oylama matrisi {oylar.shape}  {oy_yolu}")


if __name__ == "__main__":
    main()
