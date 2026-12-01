import argparse
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent


def argumanlari_al(aciklama, gorev_no, *, gorsel=False, esik=None):
    parser = argparse.ArgumentParser(description=aciklama)
    if gorsel:
        parser.add_argument("gorsel", nargs="?", type=Path, help="İşlenecek görüntünün yolu")
    parser.add_argument("--cikti", type=Path, default=KLASOR / "sonuclar" / f"görev{gorev_no}.png")
    if esik is not None:
        parser.add_argument("--esik", type=float, default=esik, help="Korunacak en küçük harmonik genliği")
    args = parser.parse_args()
    if esik is not None and (not isfinite(args.esik) or args.esik < 0):
        parser.error("Eşik sonlu ve sıfırdan büyük veya eşit olmalı.")
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı dosyası .png uzantılı olmalı.")
    return args


def vektoru_dogrula(vektor):
    dizi = np.asarray(vektor)
    boyut = dizi.size
    if dizi.ndim != 1 or boyut < 1 or boyut & (boyut - 1):
        raise ValueError("Vektör tek boyutlu olmalı ve uzunluğu 2'nin kuvveti olmalı.")
    if not np.issubdtype(dizi.dtype, np.number) or not np.isfinite(dizi).all():
        raise ValueError("Vektör sonlu sayılardan oluşmalı.")
    return dizi


def gri_goruntu_oku(gorsel):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / "gri_goruntu.png"
    try:
        veri = gorsel.read_bytes()
    except OSError as hata:
        raise SystemExit(f"Görüntü dosyası okunamadı ({gorsel})") from hata

    gri = None
    if veri:
        gri = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gri is None:
        raise SystemExit(f"OpenCV görüntüyü açamadı ({gorsel})")
    return gri


def frekans_ekseni(boyut):
    indisler = np.arange(boyut)
    isaretli = np.where(indisler <= (boyut - 1) // 2, indisler, indisler - boyut)
    return isaretli / boyut


def frekans_yaricaplari(sekil):
    yukseklik, genislik = sekil
    fy = frekans_ekseni(yukseklik)
    fx = frekans_ekseni(genislik)
    return np.hypot(fy[:, None], fx[None, :])


def figur_kaydet(figur, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None, sutun_sayisi=None):
    sutun = sutun_sayisi or len(goruntuler)
    satir = (len(goruntuler) + sutun - 1) // sutun
    figur = Figure(figsize=(3.1 * sutun, 3.2 * satir), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    for eksen in figur.subplots(satir, sutun, squeeze=False).flat:
        eksen.axis("off")
    for eksen, (baslik, goruntu) in zip(figur.axes, goruntuler):
        eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        eksen.set_title(baslik)
    if alt_yazi:
        figur.supxlabel(alt_yazi, fontsize=10)
    figur_kaydet(figur, cikti)
