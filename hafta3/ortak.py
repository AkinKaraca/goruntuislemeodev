import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure


KLASOR = Path(__file__).resolve().parent
ORNEKLER = {
    "kontrast": "dusuk_kontrast.png",
    "gauss": "gauss_gurultulu.png",
    "tuz_biber": "tuz_biber_gurultulu.png",
}


def argumanlari_al(aciklama, gorev_no):
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument("gorsel", nargs="?", type=Path, help="İşlenecek görüntünün yolu")
    parser.add_argument("--mod", choices=("tek", "thread", "cuda"), default="tek")
    parser.add_argument("--cikti", type=Path, help="PNG çıktı dosyasının yolu")
    args = parser.parse_args()
    if args.cikti is None:
        args.cikti = KLASOR / "sonuclar" / f"görev{gorev_no}_{args.mod}.png"
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı dosyasının uzantısı .png olmalı.")
    return args


def gri_goruntu_oku(gorsel, ornek_turu):
    if gorsel is None:
        gorsel = KLASOR / "ornekler" / ORNEKLER[ornek_turu]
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


def satirlari_calistir(satir_sayisi, mod, islem):
    if mod != "thread" or satir_sayisi < 2:
        return [islem(0, satir_sayisi)]

    thread_sayisi = min(4, satir_sayisi)

    def parcayi_isle(i):
        bas = i * satir_sayisi // thread_sayisi
        son = (i + 1) * satir_sayisi // thread_sayisi
        return islem(bas, son)

    with ThreadPoolExecutor(max_workers=thread_sayisi) as havuz:
        return list(havuz.map(parcayi_isle, range(thread_sayisi)))


def cpuya_al(goruntu):
    return goruntu if isinstance(goruntu, np.ndarray) else goruntu.get()


def goruntuleri_kaydet(goruntuler, cikti, alt_yazi=None):
    figur = Figure(figsize=(4 * len(goruntuler), 4.7), layout="constrained")
    figur.get_layout_engine().set(w_pad=0.10, h_pad=0.14)
    eksenler = figur.subplots(1, len(goruntuler), squeeze=False)[0]
    for eksen, (baslik, goruntu) in zip(eksenler, goruntuler):
        eksen.imshow(cpuya_al(goruntu), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        eksen.set_title(baslik)
        eksen.axis("off")
    if alt_yazi:
        figur.supxlabel(alt_yazi)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli: {cikti}")


def gri_png_kaydet(goruntu, cikti):
    basarili, veri = cv2.imencode(".png", cpuya_al(goruntu))
    if not basarili:
        raise RuntimeError("OpenCV çıktı görüntüsünü PNG olarak kodlayamadı.")
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_bytes(veri.tobytes())
    print(f"Çıktı görüntüsü: {cikti}")
