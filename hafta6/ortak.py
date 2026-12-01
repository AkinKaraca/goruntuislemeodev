import argparse
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent
ORNEKLER = {"cizgi": "cizgiler.png", "cember": "cemberler.png", "es_merkez": "es_merkezli.png"}


def argumanlari_al(aciklama, gorev_no, *, cuda=False, esik=None, yaricap=False):
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument("gorsel", nargs="?", type=Path, help="İşlenecek görüntünün yolu")
    parser.add_argument("--cikti", type=Path, help="PNG çıktı dosyasının yolu")
    if cuda:
        parser.add_argument("--mod", choices=("cpu", "cuda"), default="cpu")
    else:
        parser.set_defaults(mod="cpu")
    if esik is not None:
        parser.add_argument("--esik", type=float, default=esik, help="Kabul edilen en düşük oy")
    if yaricap:
        parser.add_argument("--min-yaricap", type=int, default=16)
        parser.add_argument("--max-yaricap", type=int, default=58)

    args = parser.parse_args()
    if esik is not None and (not isfinite(args.esik) or args.esik <= 0):
        parser.error("Eşik sonlu ve pozitif olmalı.")
    if yaricap and not 1 <= args.min_yaricap <= args.max_yaricap:
        parser.error("Yarıçap aralığı 1 ≤ en küçük ≤ en büyük koşulunu sağlamalı.")
    if args.cikti is None:
        ek = "_cuda" if args.mod == "cuda" else ""
        args.cikti = KLASOR / "sonuclar" / f"görev{gorev_no}{ek}.png"
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı dosyası .png uzantılı olmalı.")
    return args


def renkli_goruntu_oku(gorsel, ornek):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / ORNEKLER[ornek]
    try:
        veri = gorsel.read_bytes()
    except OSError as hata:
        raise SystemExit(f"Görüntü dosyası okunamadı ({gorsel})") from hata

    bgr = None
    if veri:
        bgr = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"OpenCV görüntüyü açamadı ({gorsel})")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def canny_kenari(goruntu):
    gri = cv2.cvtColor(goruntu, cv2.COLOR_RGB2GRAY)
    yumusak = cv2.GaussianBlur(gri, (3, 3), 0.8, borderType=cv2.BORDER_REFLECT_101)
    return cv2.Canny(yumusak, 45, 110, L2gradient=True)


def figur_kaydet(figur, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None, sutun_sayisi=None):
    sutun = sutun_sayisi or len(goruntuler)
    satir = (len(goruntuler) + sutun - 1) // sutun
    figur = Figure(figsize=(3.5 * sutun, 3.1 * satir), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    for eksen in figur.subplots(satir, sutun, squeeze=False).flat:
        eksen.axis("off")
    for eksen, (baslik, goruntu) in zip(figur.axes, goruntuler):
        if goruntu.ndim == 2:
            eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        else:
            eksen.imshow(goruntu, interpolation="nearest")
        eksen.set_title(baslik)
    if alt_yazi:
        figur.supxlabel(alt_yazi)
    figur_kaydet(figur, cikti)


def png_kaydet(goruntu, cikti):
    dizi = cv2.cvtColor(goruntu, cv2.COLOR_RGB2BGR) if goruntu.ndim == 3 else goruntu
    basarili, veri = cv2.imencode(".png", dizi)
    if not basarili:
        raise RuntimeError("OpenCV çıktıyı PNG olarak kodlayamadı.")
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_bytes(veri.tobytes())
