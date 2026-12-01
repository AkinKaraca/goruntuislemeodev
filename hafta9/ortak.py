import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent
ORNEKLER = {"bitmap": "renkli_1000.bmp", "ten": "ten_ornegi.jpg"}


def argumanlari_al(aciklama, gorev_no, *, gorsel=False, goster=False, video=False, klasor=False):
    parser = argparse.ArgumentParser(description=aciklama)
    if gorsel or klasor:
        girdi = "Görüntü veya görüntü klasörünün yolu" if klasor else "İşlenecek görüntünün yolu"
        parser.add_argument("gorsel", nargs="?", type=Path, help=girdi)
    parser.add_argument("--cikti", type=Path, default=KLASOR / "sonuclar" / f"görev{gorev_no}.png")
    if goster:
        parser.add_argument("--goster", action="store_true", help="Sonucu OpenCV penceresinde göster")
    if video:
        parser.add_argument("--video", type=Path, help="Web kamerası yerine açılacak video")
        parser.add_argument("--kamera", type=int, default=0, help="Web kamerası numarası")
        parser.add_argument("--ekransiz", action="store_true", help="Video penceresi açma")
        parser.add_argument("--kare-siniri", type=int, help="İşlenecek en fazla kare sayısı")
        parser.add_argument("--video-cikti", type=Path, help="İşaretlenmiş videoyu AVI olarak kaydet")

    args = parser.parse_args()
    if args.cikti.suffix.lower() != ".png":
        parser.error("Karşılaştırma görselinin uzantısı .png olmalı.")
    if video and args.kamera < 0:
        parser.error("Kamera numarası negatif olamaz.")
    if video and args.kare_siniri is not None and args.kare_siniri < 1:
        parser.error("Kare sınırı pozitif olmalı.")
    if video and args.video_cikti is not None and args.video_cikti.suffix.lower() != ".avi":
        parser.error("Video çıktı dosyasının uzantısı .avi olmalı.")
    return args


def bgr_oku(gorsel=None, ornek="bitmap"):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / ORNEKLER[ornek]
    try:
        veri = gorsel.read_bytes()
    except OSError as hata:
        raise SystemExit(f"Görüntü dosyası okunamadı ({gorsel})") from hata

    goruntu = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_COLOR) if veri else None
    if goruntu is None:
        raise SystemExit(f"OpenCV görüntüyü açamadı ({gorsel})")
    return goruntu


def goruntu_kaydet(goruntu, yol):
    basarili, veri = cv2.imencode(yol.suffix.lower(), goruntu)
    if not basarili:
        raise RuntimeError(f"OpenCV çıktı görüntüsünü kaydedemedi ({yol}).")
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_bytes(veri.tobytes())


def figur_kaydet(figur, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None, sutun_sayisi=None):
    sutun = sutun_sayisi or len(goruntuler)
    satir = (len(goruntuler) + sutun - 1) // sutun
    figur = Figure(figsize=(3.5 * sutun, 3.5 * satir), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    for eksen in figur.subplots(satir, sutun, squeeze=False).flat:
        eksen.axis("off")
    for eksen, (baslik, goruntu) in zip(figur.axes, goruntuler):
        if goruntu.ndim == 2:
            eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        else:
            eksen.imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB), interpolation="nearest")
        eksen.set_title(baslik)
    if alt_yazi:
        figur.supxlabel(alt_yazi, fontsize=10)
    figur_kaydet(figur, cikti)


def ekranda_goster(goruntuler):
    for baslik, goruntu in goruntuler:
        cv2.namedWindow(baslik, cv2.WINDOW_NORMAL)
        cv2.imshow(baslik, goruntu)
        yukseklik, genislik = goruntu.shape[:2]
        oran = min(1.0, 680 / max(yukseklik, genislik))
        cv2.resizeWindow(baslik, round(genislik * oran), round(yukseklik * oran))
    try:
        cv2.waitKey(0)
    finally:
        cv2.destroyAllWindows()
