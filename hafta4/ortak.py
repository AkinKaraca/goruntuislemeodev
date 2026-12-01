import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent


def argumanlari_al(aciklama, gorev_no):
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument("gorsel", nargs="?", type=Path, help="İşlenecek görüntünün yolu")
    parser.add_argument("--cikti", type=Path, help="PNG çıktı dosyasının yolu")
    args = parser.parse_args()
    if args.cikti is None:
        args.cikti = KLASOR / "sonuclar" / f"görev{gorev_no}.png"
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı dosyasının uzantısı .png olmalı.")
    return args


def gri_goruntu_oku(gorsel):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / "gri_goruntu.png"
    try:
        veri = gorsel.read_bytes()
    except OSError as hata:
        raise SystemExit(f"Görüntü dosyası okunamadı ({gorsel})") from hata

    goruntu = None
    if veri:
        goruntu = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if goruntu is None:
        raise SystemExit(f"OpenCV görüntüyü açamadı ({gorsel})")
    return goruntu


def gauss_yumusat(goruntu):
    return cv2.GaussianBlur(goruntu, (5, 5), 1.0, borderType=cv2.BORDER_REFLECT_101)


def cekirdek_uygula(goruntu, cekirdek):
    agirliklar = np.asarray(cekirdek, dtype=np.float32)
    return cv2.filter2D(goruntu, cv2.CV_32F, agirliklar, borderType=cv2.BORDER_REFLECT_101)


def tepki_gorseli(tepki):
    genlik = np.abs(tepki.astype(np.float32))
    tepe = genlik.max()
    if tepe == 0:
        return np.zeros(genlik.shape, dtype=np.uint8)
    return np.rint(genlik / tepe * 255).astype(np.uint8)


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None, sutun_sayisi=None):
    sutun = sutun_sayisi or len(goruntuler)
    satir = (len(goruntuler) + sutun - 1) // sutun
    figur = Figure(figsize=(3.5 * sutun, 3.8 * satir), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    eksenler = figur.subplots(satir, sutun, squeeze=False).flat
    for eksen in eksenler:
        eksen.axis("off")

    for eksen, (baslik, goruntu) in zip(figur.axes, goruntuler):
        eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        eksen.set_title(baslik)

    if alt_yazi:
        figur.supxlabel(alt_yazi)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")
