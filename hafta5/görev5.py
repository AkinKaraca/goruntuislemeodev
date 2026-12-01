import csv

import cv2
import numpy as np
from matplotlib.figure import Figure

from görev3 import gri_degerleri
from ortak import (
    KLASOR,
    argumanlari_al,
    cpuya_al,
    figur_kaydet,
    islem_modulu,
    png_kaydet,
    renkli_goruntu_oku,
)


DOSYA_UZANTILARI = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
KLASOR_ADLARI = {"threatsrgb", "threadsrgb"}


def xray_dosyalarini_bul(klasor):
    arama_yeri = KLASOR / "ornekler" if klasor is None else klasor
    if not arama_yeri.is_dir():
        raise SystemExit(f"Görüntü klasörüne erişilemedi. {arama_yeri}")

    if arama_yeri.name.casefold() in KLASOR_ADLARI:
        kaynak = arama_yeri
    else:
        adaylar = [
            yol for yol in arama_yeri.rglob("*")
            if yol.is_dir() and yol.name.casefold() in KLASOR_ADLARI
        ]
        if len(adaylar) > 1:
            raise SystemExit("Birden fazla X-ray klasörü bulundu. Kullanacağın klasörü doğrudan belirt.")
        if not adaylar and klasor is None:
            raise SystemExit("ThreatsRGB klasörü bulunamadı. Kaggle klasörünü betiğe argüman olarak ver.")
        kaynak = adaylar[0] if adaylar else arama_yeri

    dosyalar = sorted(
        (yol for yol in kaynak.iterdir() if yol.is_file() and yol.suffix.lower() in DOSYA_UZANTILARI),
        key=lambda yol: yol.name.casefold(),
    )
    if len(dosyalar) < 5:
        raise SystemExit(f"Görev için beş görüntü gerekiyor. {kaynak} içinde {len(dosyalar)} görüntü bulundu.")
    if len(dosyalar) > 5:
        print(f"{len(dosyalar)} görüntü bulundu. Alfabetik sıradaki ilk beş görüntü işleniyor.")
    return dosyalar[:5]


def cividis_tablosu():
    tonlar = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(tonlar, cv2.COLORMAP_CIVIDIS)
    return bgr[:, 0, ::-1].copy()


def goruntuyu_renklendir(goruntu, xp, palet):
    kaynak = xp.asarray(goruntu)
    gri = gri_degerleri(kaynak, xp)
    if xp is np:
        renkli = cv2.applyColorMap(gri, cv2.COLORMAP_CIVIDIS)[:, :, ::-1].copy()
    else:
        renkli = palet[gri]
    fark = xp.abs(renkli.astype(xp.int16) - kaynak.astype(xp.int16))
    toplam = int(fark.sum(dtype=xp.int64))
    return cpuya_al(gri), cpuya_al(renkli), toplam


def karsilastirmayi_kaydet(sonuclar, palet, cikti):
    figur = Figure(figsize=(9, 13), layout="constrained")
    satir_sayisi = len(sonuclar)
    izgara = figur.add_gridspec(satir_sayisi + 1, 3, height_ratios=[1] * satir_sayisi + [0.11])
    basliklar = ("Orijinal RGB", "Gri ton", "Cividis")
    for satir, (dosya, goruntu, gri, renkli, _) in enumerate(sonuclar):
        for sutun, (baslik, veri) in enumerate(zip(basliklar, (goruntu, gri, renkli))):
            eksen = figur.add_subplot(izgara[satir, sutun])
            if veri.ndim == 2:
                eksen.imshow(veri, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            else:
                eksen.imshow(veri, interpolation="nearest")
            if satir == 0:
                baslik = f"{baslik}\n{dosya.name}" if sutun == 0 else baslik
                eksen.set_title(baslik, fontsize=10)
            elif sutun == 0:
                eksen.set_title(dosya.name, fontsize=10)
            eksen.axis("off")

    olcek = figur.add_subplot(izgara[-1, :])
    olcek.imshow(palet[None, :, :], aspect="auto", extent=(-0.5, 255.5, 0, 1))
    olcek.set_xticks((0, 64, 128, 192, 255))
    olcek.set_yticks([])
    olcek.set_xlabel("Gri ton değeri")
    figur_kaydet(figur, cikti)


def olcumleri_kaydet(sonuclar, cikti):
    tablo = cikti.with_name(f"{cikti.stem}_olcumler.csv")
    with tablo.open("w", encoding="utf-8", newline="") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow((
            "Dosya", "Gri minimum", "Gri maksimum", "RGB mutlak fark toplamı",
            "Kanal başına ortalama mutlak fark",
        ))
        for kaynak, goruntu, gri, _, toplam in sonuclar:
            ortalama = toplam / goruntu.size
            yazici.writerow((kaynak.name, int(gri.min()), int(gri.max()), toplam, f"{ortalama:.4f}"))
            print(f"{kaynak.name} | Gri {gri.min()}–{gri.max()} | Fark toplamı {toplam} | Ortalama {ortalama:.4f}")
    print(f"Ölçüm tablosu {tablo}")


def main():
    args = argumanlari_al("Beş X-ray görüntüsünü Cividis ile renklendirme", 5, klasor=True)
    dosyalar = xray_dosyalarini_bul(args.gorsel)
    xp = islem_modulu(args.mod)
    palet = cividis_tablosu()
    islem_paleti = xp.asarray(palet)
    sonuclar = []
    for dosya in dosyalar:
        orijinal = renkli_goruntu_oku(dosya)
        gri, renkli, toplam = goruntuyu_renklendir(orijinal, xp, islem_paleti)
        sonuclar.append((dosya, orijinal, gri, renkli, toplam))

    goruntu_klasoru = args.cikti.with_name(f"{args.cikti.stem}_goruntuler")
    for sira, (dosya, _, gri, renkli, _) in enumerate(sonuclar, start=1):
        png_kaydet(gri, goruntu_klasoru / f"{sira:02d}_{dosya.stem}_gri.png")
        png_kaydet(renkli, goruntu_klasoru / f"{sira:02d}_{dosya.stem}_cividis.png")

    karsilastirmayi_kaydet(sonuclar, palet, args.cikti)
    olcumleri_kaydet(sonuclar, args.cikti)


if __name__ == "__main__":
    main()
