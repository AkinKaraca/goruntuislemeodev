from math import ceil

import cv2
import numpy as np

from görev5 import ten_maskesi
from ortak import argumanlari_al, goruntuleri_kaydet


def gri_kare(goruntu):
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gri, (5, 5), 0)


def hareketi_bul(onceki, simdiki, fark_esigi=24, en_az_oran=0.004):
    if onceki is None or onceki.shape != simdiki.shape:
        return np.zeros_like(simdiki), []

    fark = cv2.absdiff(onceki, simdiki)
    _, maske = cv2.threshold(fark, fark_esigi, 255, cv2.THRESH_BINARY)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    en_az_piksel = max(1, ceil(en_az_oran * simdiki.size))
    if cv2.countNonZero(maske) < en_az_piksel:
        return np.zeros_like(maske), []

    adet, etiketler, ozellikler, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    roiler = []
    hareket = np.zeros_like(maske)
    for i in range(1, adet):
        x, y, genislik, yukseklik, alan = (int(deger) for deger in ozellikler[i])
        if alan >= max(6, en_az_piksel // 10):
            roiler.append((x, y, genislik, yukseklik))
            bolge = np.s_[y:y + yukseklik, x:x + genislik]
            hareket_bolgesi = hareket[bolge]
            hareket_bolgesi[etiketler[bolge] == i] = 255

    if cv2.countNonZero(hareket) < en_az_piksel:
        return np.zeros_like(hareket), []
    return hareket, roiler


def roide_ten_bul(goruntu, hareket, roiler):
    ten = np.zeros(goruntu.shape[:2], dtype=bool)
    for x, y, genislik, yukseklik in roiler:
        bolge = np.s_[y:y + yukseklik, x:x + genislik]
        adaylar = ten_maskesi(goruntu[bolge], "ycbcr")
        ten[bolge] |= adaylar & (hareket[bolge] != 0)
    return ten


def hareketi_ciz(goruntu, hareket, ten, roiler):
    sonuc = cv2.convertScaleAbs(goruntu, alpha=0.35)
    sonuc[hareket != 0] = goruntu[hareket != 0]
    sonuc[ten] = (55, 235, 85)
    for x, y, genislik, yukseklik in roiler:
        cv2.rectangle(sonuc, (x, y), (x + genislik - 1, y + yukseklik - 1), (0, 220, 255), 1)
    return sonuc


def videoyu_ac(yol, fps, goruntu):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yukseklik, genislik = goruntu.shape[:2]
    yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"MJPG"), fps, (genislik, yukseklik))
    if not yazici.isOpened():
        yazici.release()
        raise SystemExit(f"AVI çıktısı açılamadı ({yol}).")
    return yazici


def main():
    args = argumanlari_al("Hareketli bölgede ten tespiti", 6, video=True)
    if args.video_cikti is not None and args.video_cikti.suffix.lower() != ".avi":
        raise SystemExit("Video çıktısının uzantısı .avi olmalı.")
    if args.video is not None and args.video_cikti is not None:
        if args.video.resolve() == args.video_cikti.resolve():
            raise SystemExit("Video girdisi ile çıktısı farklı dosyalar olmalı.")

    kaynak = args.kamera if args.video is None else str(args.video)
    yakalama = cv2.VideoCapture(kaynak)
    if not yakalama.isOpened():
        yakalama.release()
        raise SystemExit(f"Video kaynağı açılamadı ({kaynak}). Bir video için --video seçeneğini kullanabilirsiniz.")

    fps = yakalama.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    gecikme = 1 if args.video is None else max(1, round(1000 / fps))
    pencere = "Hareket ve ROI icinde ten | q / Esc"
    onceki = None
    yazici = None
    secilen = None
    en_iyi = (-1, -1)
    kare_sayisi = 0
    hareketli_kareler = 0
    try:
        while args.kare_siniri is None or kare_sayisi < args.kare_siniri:
            okundu, goruntu = yakalama.read()
            if not okundu:
                break

            kare_sayisi += 1
            simdiki = gri_kare(goruntu)
            hareket, roiler = hareketi_bul(onceki, simdiki)
            onceki = simdiki
            ten = roide_ten_bul(goruntu, hareket, roiler)
            isaretli = hareketi_ciz(goruntu, hareket, ten, roiler)
            hareketli = cv2.countNonZero(hareket)
            ten_adedi = int(ten.sum())
            hareketli_kareler += int(hareketli > 0)

            if (ten_adedi, hareketli) > en_iyi:
                en_iyi = (ten_adedi, hareketli)
                secilen = (kare_sayisi, goruntu.copy(), hareket, ten, isaretli)

            if args.video_cikti is not None:
                if yazici is None:
                    yazici = videoyu_ac(args.video_cikti, fps, goruntu)
                yazici.write(isaretli)

            if not args.ekransiz:
                cv2.imshow(pencere, isaretli)
                tus = cv2.waitKey(gecikme) & 255
                if tus in (27, ord("q")):
                    break
                if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        yakalama.release()
        if yazici is not None:
            yazici.release()
        if not args.ekransiz:
            cv2.destroyAllWindows()

    if secilen is None:
        raise SystemExit("Video kaynağından görüntü okunamadı.")

    sira, goruntu, hareket, ten, isaretli = secilen
    print(f"Okunan kare {kare_sayisi} | Hareketli kare {hareketli_kareler}")
    print(f"Örnek kare {sira} | Hareketli piksel {en_iyi[1]} | ROI içindeki ten adayı {en_iyi[0]}")
    if yazici is not None:
        print(f"İşaretlenmiş video {args.video_cikti}")
    paneller = [
        ("Orijinal kare", goruntu),
        ("Hareket maskesi", hareket),
        ("ROI içindeki ten maskesi", ten.astype(np.uint8) * 255),
        ("Arka plan koyu, ten adayı yeşil", isaretli),
    ]
    goruntuleri_kaydet(paneller, args.cikti, sutun_sayisi=2)


if __name__ == "__main__":
    main()
