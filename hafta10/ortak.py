import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps


KLASOR = Path(__file__).resolve().parent
ORNEKLER = KLASOR / "ornekler"
OLCEK = 8


def argumanlari_al(aciklama, gorev_no):
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument("--cikti", type=Path, default=KLASOR / "sonuclar" / f"görev{gorev_no}.png")
    args = parser.parse_args()
    if args.cikti.suffix.lower() != ".png":
        parser.error("Çıktı görseli .png uzantılı olmalı.")
    return args


def gri_oku(yol):
    try:
        veri = yol.read_bytes()
    except OSError as hata:
        raise SystemExit(f"Tsukuba dosyası okunamadı ({yol}).") from hata
    goruntu = None
    if veri:
        goruntu = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if goruntu is None:
        raise SystemExit(f"OpenCV dosyayı açamadı ({yol}).")
    return goruntu


def gercegi_sola_tasi(ham_referans):
    y, sag_x = np.nonzero(ham_referans)
    farklar = ham_referans[y, sag_x].astype(np.float32) / OLCEK
    sol_x = np.rint(sag_x + farklar).astype(np.intp)
    sinirda = (sol_x >= 0) & (sol_x < ham_referans.shape[1])
    sonuc = np.full(ham_referans.shape, -np.inf, dtype=np.float32)
    np.maximum.at(sonuc, (y[sinirda], sol_x[sinirda]), farklar[sinirda])
    sonuc[~np.isfinite(sonuc)] = np.nan
    return sonuc


def stereo_verisi_oku():
    sol = gri_oku(ORNEKLER / "scene1.row3.col1.ppm")
    sag = gri_oku(ORNEKLER / "scene1.row3.col3.ppm")
    ham_referans = gri_oku(ORNEKLER / "truedisp.row3.col3.pgm")
    if not sol.shape == sag.shape == ham_referans.shape:
        raise ValueError("Görünümler ve referans aynı boyutta olmalı.")
    return sol, sag, gercegi_sola_tasi(ham_referans)


def fark_olc(fark, gercek, maske=None):
    if fark.shape != gercek.shape:
        raise ValueError("Disparity haritası ve referans aynı boyutta olmalı.")
    alan = np.isfinite(gercek)
    if maske is not None:
        if maske.shape != gercek.shape:
            raise ValueError("Ölçüm maskesi ve referans aynı boyutta olmalı.")
        alan &= maske.astype(bool)
    gecerli = alan & np.isfinite(fark)
    adet = int(gecerli.sum())
    toplam = int(alan.sum())
    kapsama = 100 * adet / toplam if toplam else 0.0
    sonuc = {"adet": adet, "kapsama": kapsama, "mae": np.nan, "rmse": np.nan, "bad1": np.nan}
    if adet:
        hata = fark[gecerli].astype(np.float64) - gercek[gecerli]
        sonuc.update(
            mae=float(np.abs(hata).mean()),
            rmse=float(np.sqrt(np.mean(hata * hata))),
            bad1=float(100 * np.mean(np.abs(hata) > 1.0)),
        )
    return sonuc


def disparite_ciz(eksen, fark, baslik, ust=31):
    renkler = colormaps["viridis"].with_extremes(bad="#d5d5d5")
    harita = eksen.imshow(np.ma.masked_invalid(fark), cmap=renkler, vmin=0, vmax=ust, interpolation="nearest")
    eksen.set_title(baslik)
    eksen.axis("off")
    return harita


def figur_kaydet(figur, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    figur.savefig(cikti, dpi=150)
    print(f"Sonuç görseli {cikti}")
