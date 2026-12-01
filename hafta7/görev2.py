import numpy as np
from matplotlib.figure import Figure

from görev1 import ornek_sinus
from ortak import argumanlari_al, figur_kaydet


ORNEK_GURULTU_ORANI = 0.55


def gercek_vektor(vektor):
    veri = np.asarray(vektor)
    if veri.ndim != 1 or veri.size == 0 or veri.dtype.kind not in "iuf":
        raise ValueError("Girdi boş olmayan, tek boyutlu ve gerçek sayılı bir vektör olmalı.")
    veri = veri.astype(np.float64, copy=False)
    if not np.isfinite(veri).all():
        raise ValueError("Vektör değerleri sonlu olmalı.")
    return veri


def gurultu_ekle(vektor, oran, rng=None):
    veri = gercek_vektor(vektor)
    if not np.isfinite(oran) or not 0 <= oran <= 1:
        raise ValueError("Gürültü oranı 0 ile 1 arasında olmalı.")

    genlik = veri.max() / 2 - veri.min() / 2
    sinir = oran * genlik
    if sinir == 0:
        return veri.copy()
    rastgele = np.random.default_rng(rng)
    gurultu = rastgele.uniform(-1, 1, size=veri.size) * sinir
    return veri + gurultu


def ornek_gurultulu_sinyal():
    zaman, temiz = ornek_sinus()
    gurultulu = gurultu_ekle(temiz, ORNEK_GURULTU_ORANI, rng=np.random.default_rng(17))
    return zaman, temiz, gurultulu


def main():
    args = argumanlari_al("Örneklere rastgele gürültü ekleme", 2)
    zaman, temiz, gurultulu = ornek_gurultulu_sinyal()
    figur = Figure(figsize=(10, 6), layout="constrained")
    ust, alt = figur.subplots(2, 1, sharex=True, sharey=True)
    ust.plot(zaman, temiz, color="tab:blue")
    ust.set_title("Gürültüsüz sinyal")
    alt.plot(zaman, gurultulu, color="tab:orange")
    alt.set_title(f"Gürültülü sinyal · oran {ORNEK_GURULTU_ORANI:.2f}")
    alt.set_xlabel("Zaman (s)")
    for eksen in (ust, alt):
        eksen.set_ylabel("Genlik")
        eksen.grid(alpha=0.25)
    sinir = ORNEK_GURULTU_ORANI * (temiz.max() - temiz.min()) / 2
    print(f"Gürültü oranı {ORNEK_GURULTU_ORANI:.2f} · Gürültü aralığı ±{sinir:.3f}")
    figur_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
