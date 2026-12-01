import csv

import cv2
import numpy as np
from matplotlib.figure import Figure

from ortak import KLASOR, argumanlari_al, bgr_oku, figur_kaydet


GORSEL_UZANTILARI = {".bmp", ".jpeg", ".jpg", ".png", ".ppm", ".webp"}
ACILAR = np.linspace(0, 2 * np.pi, 72, endpoint=False)
KOSINUS = np.cos(ACILAR)
SINUS = np.sin(ACILAR)


def kirmizi_maskeleri(goruntu):
    renk, doygunluk, deger = cv2.split(cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV))
    hsv = ((renk <= 12) | (renk >= 168)) & (doygunluk >= 75) & (deger >= 45)

    _, cr, cb = cv2.split(cv2.cvtColor(goruntu, cv2.COLOR_BGR2YCrCb))
    ycbcr = (cr >= 147) & (cr.astype(np.int16) - cb >= 13)
    return hsv.astype(np.uint8) * 255, ycbcr.astype(np.uint8) * 255


def islem_boyutuna_getir(goruntu):
    yukseklik, genislik = goruntu.shape[:2]
    uzun_kenar = max(genislik, yukseklik)
    oran = min(240 / uzun_kenar, 8.0)
    if uzun_kenar > 480:
        oran = 480 / uzun_kenar
    elif uzun_kenar >= 240:
        oran = 1.0
    boyut = (max(1, round(genislik * oran)), max(1, round(yukseklik * oran)))
    if boyut == (genislik, yukseklik):
        return goruntu
    yontem = cv2.INTER_AREA if oran < 1 else cv2.INTER_LINEAR
    return cv2.resize(goruntu, boyut, interpolation=yontem)


def acisal_indisler(sekil, x, y, yaricap, oranlar):
    ilerleme = yaricap * np.asarray(oranlar)[:, None]
    sutun = np.rint(x + ilerleme * KOSINUS).astype(np.intp)
    satir = np.rint(y + ilerleme * SINUS).astype(np.intp)
    yukseklik, genislik = sekil
    iceride = (sutun >= 0) & (sutun < genislik) & (satir >= 0) & (satir < yukseklik)
    return satir, sutun, iceride


def acisal_ornekler(maske, x, y, yaricap, oranlar):
    satir, sutun, iceride = acisal_indisler(maske.shape, x, y, yaricap, oranlar)
    renk = np.zeros_like(iceride)
    renk[iceride] = maske[satir[iceride], sutun[iceride]] != 0
    return renk


def halka_destegi(maske, x, y, yaricap):
    halka = acisal_ornekler(maske, x, y, yaricap, (0.84, 0.89, 0.94, 1.0, 1.06, 1.11, 1.16))
    aci_kapsamasi = halka.any(axis=0).mean()
    tek_yaricap_destegi = halka.mean(axis=1).max()
    ic = acisal_ornekler(maske, x, y, yaricap, (0.28, 0.47, 0.64)).mean()
    if aci_kapsamasi < 0.69 or tek_yaricap_destegi < 0.43 or ic > 0.79:
        return 0.0
    return float(0.7 * aci_kapsamasi + 0.3 * tek_yaricap_destegi)


def dairesel_kenar_orani(gradyan_x, gradyan_y, x, y, yaricap):
    satir, sutun, iceride = acisal_indisler(gradyan_x.shape, x, y, yaricap, np.linspace(0.75, 1.23, 22))
    satir = np.clip(satir, 0, gradyan_x.shape[0] - 1)
    sutun = np.clip(sutun, 0, gradyan_x.shape[1] - 1)
    gx = gradyan_x[satir, sutun]
    gy = gradyan_y[satir, sutun]
    genlik = np.hypot(gx, gy)
    radyal = np.abs(gx * KOSINUS + gy * SINUS)
    uygun = iceride & (genlik >= 200) & (radyal >= 0.97 * genlik)
    return float(uygun.any(axis=0).mean())


def hough_cemberleri(maske, en_kucuk_yaricap, en_buyuk_yaricap):
    kisa_kenar = min(maske.shape)
    if kisa_kenar < 14 or cv2.countNonZero(maske) < 20:
        return []
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kapanmis = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)
    yumusak = cv2.GaussianBlur(kapanmis, (5, 5), 1.0)
    adaylar = cv2.HoughCircles(
        yumusak, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(6, kisa_kenar * 0.05),
        param1=85, param2=16, minRadius=en_kucuk_yaricap, maxRadius=en_buyuk_yaricap,
    )
    if adaylar is None:
        return []

    gradyan_x = cv2.Sobel(yumusak, cv2.CV_32F, 1, 0)
    gradyan_y = cv2.Sobel(yumusak, cv2.CV_32F, 0, 1)
    sonuclar = []
    for x, y, yaricap in adaylar[0]:
        renk_destegi = halka_destegi(maske, x, y, yaricap)
        if renk_destegi == 0:
            continue
        kenar_destegi = dairesel_kenar_orani(gradyan_x, gradyan_y, x, y, yaricap)
        if kenar_destegi >= 0.72:
            puan = 0.55 * renk_destegi + 0.45 * kenar_destegi
            sonuclar.append((float(x), float(y), float(yaricap), puan))
    return sonuclar


def perspektifi_duzelt(maske, merkez, rx, ry, aci):
    referans_yaricap = 62
    referans_merkez = 90
    radyan = np.deg2rad(aci)
    kosinus, sinus = np.cos(radyan), np.sin(radyan)
    x_orani = referans_yaricap / rx
    y_orani = referans_yaricap / ry
    donusum = np.array(((x_orani * kosinus, x_orani * sinus), (-y_orani * sinus, y_orani * kosinus)))
    kaydirma = referans_merkez - donusum @ np.asarray(merkez)
    donusum = np.column_stack((donusum, kaydirma))
    duzeltilmis = cv2.warpAffine(maske, donusum, (180, 180), flags=cv2.INTER_NEAREST)
    cemberler = hough_cemberleri(duzeltilmis, round(0.74 * referans_yaricap), round(1.15 * referans_yaricap))
    merkezdeki_cemberler = [
        (x, y, yaricap, puan) for x, y, yaricap, puan in cemberler
        if (x - referans_merkez) ** 2 + (y - referans_merkez) ** 2 <= (0.16 * referans_yaricap) ** 2
    ]
    if not merkezdeki_cemberler:
        return None

    x, y, yaricap, puan = max(merkezdeki_cemberler, key=lambda aday: aday[3])
    gercek_x, gercek_y = cv2.invertAffineTransform(donusum) @ (x, y, 1)
    return float(gercek_x), float(gercek_y), yaricap / x_orani, yaricap / y_orani, aci, puan


def elips_adaylari(maske):
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    elipsler = []
    cokgenler = []
    for kontur in sorted(konturlar, key=cv2.contourArea, reverse=True)[:40]:
        alan = cv2.contourArea(kontur)
        if len(kontur) < 5 or alan < 80:
            continue
        merkez, caplar, aci = cv2.fitEllipse(kontur)
        rx, ry = (cap / 2 for cap in caplar)
        if min(rx, ry) < 5 or max(rx, ry) > max(maske.shape):
            continue
        yaklasim = cv2.approxPolyDP(kontur, 0.045 * min(rx, ry), True)
        if len(yaklasim) <= 8:
            cokgenler.append(kontur)
            continue
        elips_doluluk = alan / (np.pi * rx * ry)
        if 0.86 <= elips_doluluk <= 1.12 and max(rx, ry) / min(rx, ry) <= 2.1:
            aday = perspektifi_duzelt(maske, merkez, rx, ry, aci)
            if aday is not None:
                elipsler.append(aday)
    return elipsler, cokgenler


def kirmizi_cemberleri_bul(goruntu):
    calisma = islem_boyutuna_getir(goruntu)
    hsv, ycbcr = kirmizi_maskeleri(calisma)
    ortak_maske = cv2.bitwise_and(hsv, ycbcr)
    yukseklik, genislik = ortak_maske.shape
    kisa_kenar = min(yukseklik, genislik)
    elipsler, cokgenler = elips_adaylari(ortak_maske)
    cemberler = hough_cemberleri(ortak_maske, max(5, round(kisa_kenar * 0.04)), round(kisa_kenar * 0.59))
    sonuclar = sorted(elipsler, key=lambda aday: aday[-1], reverse=True)
    for x, y, yaricap, puan in sorted(cemberler, key=lambda aday: aday[-1], reverse=True):
        if not any(cv2.pointPolygonTest(kontur, (x, y), False) >= 0 for kontur in cokgenler):
            sonuclar.append((x, y, yaricap, yaricap, 0.0, puan))

    kabul_edilenler = []
    for x, y, rx, ry, aci, puan in sonuclar:
        benzer = any(
            (x - onceki_x) ** 2 + (y - onceki_y) ** 2 < (0.54 * max(rx, ry, onceki_rx, onceki_ry)) ** 2
            for onceki_x, onceki_y, onceki_rx, onceki_ry, _, _ in kabul_edilenler
        )
        if not benzer:
            kabul_edilenler.append((x, y, rx, ry, aci, puan))

    orijinal_y, orijinal_x = goruntu.shape[:2]
    x_orani, y_orani = orijinal_x / genislik, orijinal_y / yukseklik
    r_orani = np.sqrt(x_orani * y_orani)
    tespitler = [
        ((x + 0.5) * x_orani - 0.5, (y + 0.5) * y_orani - 0.5, rx * r_orani, ry * r_orani, aci, puan)
        for x, y, rx, ry, aci, puan in kabul_edilenler
    ]
    boyut = (orijinal_x, orijinal_y)
    hsv = cv2.resize(hsv, boyut, interpolation=cv2.INTER_NEAREST)
    ycbcr = cv2.resize(ycbcr, boyut, interpolation=cv2.INTER_NEAREST)
    return tespitler, hsv, ycbcr


def cemberleri_ciz(goruntu, cemberler):
    sonuc = goruntu.copy()
    kalinlik = max(1, round(min(goruntu.shape[:2]) / 150))
    for x, y, rx, ry, aci, _ in cemberler:
        merkez = (round(x), round(y))
        eksenler = (max(1, round(rx)), max(1, round(ry)))
        cv2.ellipse(sonuc, merkez, eksenler, aci, 0, 360, (0, 240, 255), kalinlik, cv2.LINE_AA)
        cv2.circle(sonuc, merkez, kalinlik, (255, 190, 0), -1, cv2.LINE_AA)
    return sonuc


def dosyalari_bul(yol):
    if yol.is_file() and yol.suffix.lower() in GORSEL_UZANTILARI:
        return [(yol.name, yol)]
    if yol.is_dir():
        yollar = sorted(gorsel for gorsel in yol.rglob("*") if gorsel.is_file() and gorsel.suffix.lower() in GORSEL_UZANTILARI)
        if yollar:
            return [(gorsel.relative_to(yol).as_posix(), gorsel) for gorsel in yollar]
    raise SystemExit(f"İşlenecek görsel bulunamadı. Kontrol edilecek konum {yol}")


def paneli_kaydet(paneller, cikti):
    figur = Figure(figsize=(10, 2.15 * len(paneller)), layout="constrained")
    eksenler = figur.subplots(len(paneller), 4, squeeze=False)
    for sira, (ad, goruntu, hsv, ycbcr, tespit, adet) in enumerate(paneller):
        satir = eksenler[sira]
        satir[0].imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
        satir[1].imshow(hsv, cmap="gray", vmin=0, vmax=255)
        satir[2].imshow(ycbcr, cmap="gray", vmin=0, vmax=255)
        satir[3].imshow(cv2.cvtColor(tespit, cv2.COLOR_BGR2RGB))
        satir[0].set_title(ad, fontsize=8)
        satir[3].set_title(f"{adet} çember", fontsize=8)
        for eksen in satir:
            eksen.axis("off")
    figur.suptitle("Trafik işaretleri · Özgün görüntü, HSV, YCbCr, Hough sonucu")
    figur_kaydet(figur, cikti)


def main():
    args = argumanlari_al("Renk maskeleri ve Hough ile kırmızı çember tespiti", 7, klasor=True)
    girdi = args.gorsel if args.gorsel is not None else KLASOR / "ornekler" / "trafik"
    dosyalar = dosyalari_bul(girdi)
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    csv_yolu = args.cikti.with_stem(args.cikti.stem + "_tespitler").with_suffix(".csv")
    paneller = []
    isaretli_sayisi = 0
    with csv_yolu.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(["dosya", "cember_sayisi", "cemberler_x_y_rx_ry_aci_puan"])
        for ad, yol in dosyalar:
            goruntu = bgr_oku(yol)
            cemberler, hsv, ycbcr = kirmizi_cemberleri_bul(goruntu)
            isaretli_sayisi += bool(cemberler)
            konumlar = " | ".join(f"{x:.1f} {y:.1f} {rx:.1f} {ry:.1f} {aci:.1f} {puan:.3f}" for x, y, rx, ry, aci, puan in cemberler)
            yazici.writerow([ad, len(cemberler), konumlar])
            if len(paneller) < 8:
                paneller.append((ad, goruntu, hsv, ycbcr, cemberleri_ciz(goruntu, cemberler), len(cemberler)))

    paneli_kaydet(paneller, args.cikti)
    print(f"Dosya sayısı {len(dosyalar)}, çember bulunan görüntü sayısı {isaretli_sayisi}")
    print(f"Tespitler {csv_yolu}")


if __name__ == "__main__":
    main()
