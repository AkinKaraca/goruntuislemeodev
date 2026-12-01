import numpy as np

from görev7 import dft2, goruntu_dizisi, idft2
from görev8 import ornek_goruntuler
from ortak import argumanlari_al, frekans_yaricaplari, goruntuleri_kaydet


FILTRE_SAPMASI = 0.18


def zncc(birinci, ikinci):
    a = goruntu_dizisi(birinci)
    b = goruntu_dizisi(ikinci)
    if a.shape != b.shape:
        raise ValueError("ZNCC için görüntü boyutları aynı olmalı.")
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        raise ValueError("ZNCC için piksel değerleri gerçek sayılar olmalı.")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.max() == a.min() or b.max() == b.min():
        return float("nan")
    a = (a - a.mean()).ravel()
    b = (b - b.mean()).ravel()
    payda = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / payda, -1, 1)) if payda > 0 else float("nan")


def alcak_geciren_gauss(sekil, sapma=FILTRE_SAPMASI):
    if not np.isfinite(sapma) or sapma <= 0:
        raise ValueError("Filtre sapması sonlu ve pozitif olmalı.")
    yaricaplar = frekans_yaricaplari(sekil)
    return np.exp(-0.5 * (yaricaplar / sapma) ** 2)


def piksele_don(donusum):
    return np.rint(np.clip(donusum.real, 0, 255)).astype(np.uint8)


def yeniden_uret(goruntu, sapma=FILTRE_SAPMASI):
    harmonikler = dft2(goruntu)
    dogrudan = idft2(harmonikler)
    filtre = alcak_geciren_gauss(goruntu.shape, sapma)
    filtreli = idft2(harmonikler * filtre)
    hata = float(np.max(np.abs(dogrudan - goruntu)))
    return piksele_don(dogrudan), piksele_don(filtreli), hata


def main():
    args = argumanlari_al("Ters 2B DFT, gürültüyü azaltma ve ZNCC ölçümü", 9, gorsel=True)
    temiz, gauss, tuz_biber = ornek_goruntuler(args.gorsel)
    paneller = []
    for ad, gurultulu in (("Gauss", gauss), ("Tuz-biber", tuz_biber)):
        dogrudan, filtreli, hata = yeniden_uret(gurultulu)
        dogrudan_zncc = zncc(temiz, dogrudan)
        filtreli_zncc = zncc(temiz, filtreli)
        print(f"{ad} | doğrudan IDFT ZNCC {dogrudan_zncc:.4f} | filtreli IDFT ZNCC {filtreli_zncc:.4f}")
        print(f"{ad} gürültülü girdiye karşı en büyük doğrudan ters dönüşüm farkı {hata:.2e}")
        paneller.extend([
            ("Orijinal referans", temiz),
            (f"{ad} · doğrudan IDFT\nZNCC {dogrudan_zncc:.4f}", dogrudan),
            (f"{ad} · filtreli IDFT\nZNCC {filtreli_zncc:.4f}", filtreli),
        ])
    goruntuleri_kaydet(
        paneller, args.cikti, alt_yazi=f"Alçak geçiren Gauss, σ = {FILTRE_SAPMASI:g} çevrim/piksel",
        sutun_sayisi=3,
    )


if __name__ == "__main__":
    main()
