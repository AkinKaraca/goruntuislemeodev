import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent


def argumanlari_al(aciklama, gorev_no, klasor=False):
    parser = argparse.ArgumentParser(description=aciklama)
    girdi_yardimi = "ThreatsRGB klasörünün yolu" if klasor else "İşlenecek renkli görüntünün yolu"
    parser.add_argument("gorsel", nargs="?", type=Path, help=girdi_yardimi)
    parser.add_argument("--mod", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cikti", type=Path, help="PNG çıktı dosyasının yolu")
    args = parser.parse_args()
    if args.cikti is None:
        args.cikti = KLASOR / "sonuclar" / f"görev{gorev_no}_{args.mod}.png"
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı dosyasının uzantısı .png olmalı.")
    return args


def renkli_goruntu_oku(gorsel):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / "renkli_goruntu.jpg"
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


def islem_modulu(mod):
    if mod != "cuda":
        return np

    try:
        import cupy
    except ImportError:
        raise SystemExit("CUDA modu için CUDA sürümüne uygun CuPy paketi gerekiyor.") from None

    try:
        aygit_sayisi = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as hata:
        raise SystemExit(f"CUDA başlatılamadı ({hata})") from None
    if aygit_sayisi == 0:
        raise SystemExit("CUDA destekli erişilebilir bir NVIDIA aygıtı bulunamadı.")
    return cupy


def cpuya_al(goruntu):
    return goruntu if isinstance(goruntu, np.ndarray) else goruntu.get()


def figur_kaydet(figur, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None, sutun_sayisi=None):
    sutun = sutun_sayisi or len(goruntuler)
    satir = (len(goruntuler) + sutun - 1) // sutun
    figur = Figure(figsize=(3.5 * sutun, 3.8 * satir), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.12, h_pad=0.12)
    eksenler = figur.subplots(satir, sutun, squeeze=False).flat
    for eksen in eksenler:
        eksen.axis("off")
    for eksen, (baslik, goruntu) in zip(figur.axes, goruntuler):
        dizi = cpuya_al(goruntu)
        if dizi.ndim == 2:
            eksen.imshow(dizi, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        else:
            eksen.imshow(dizi, interpolation="nearest")
        eksen.set_title(baslik)
    if alt_yazi:
        figur.supxlabel(alt_yazi)
    figur_kaydet(figur, cikti)


def png_kaydet(goruntu, cikti):
    dizi = cpuya_al(goruntu)
    if dizi.ndim == 3:
        dizi = cv2.cvtColor(dizi, cv2.COLOR_RGB2BGR)
    basarili, veri = cv2.imencode(".png", dizi)
    if not basarili:
        raise RuntimeError("OpenCV çıktı görüntüsünü PNG olarak kodlayamadı.")
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_bytes(veri.tobytes())
