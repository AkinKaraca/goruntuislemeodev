import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, goruntu_ciz, gri_goruntu_oku, sonucu_kaydet


def main():
    args = argumanlari_al("Parlaklıkta çarpma ve ekleme karşılaştırması", "görev6.png")
    gri = gri_goruntu_oku(args.gorsel)
    degerler = gri.astype(np.float32) * 0.75
    carpilmis = np.clip(np.rint(degerler), 0, 255).astype(np.uint8)
    eklenmis = np.clip(np.rint(degerler + 20), 0, 255).astype(np.uint8)
    fark = eklenmis.astype(np.int16) - carpilmis.astype(np.int16)

    carpilmis_ortalama = carpilmis.mean()
    eklenmis_ortalama = eklenmis.mean()
    fark_ozeti = f"Piksel farkı (en az / en çok): {fark.min()} / {fark.max()}"
    print(f"x × 0,75 ortalaması: {carpilmis_ortalama:.2f}")
    print(f"x × 0,75 + 20 ortalaması: {eklenmis_ortalama:.2f}")
    print(fark_ozeti)

    figur = Figure(figsize=(8, 5), layout="constrained")
    sol, sag = figur.subplots(1, 2)
    goruntu_ciz(sol, carpilmis, f"x × 0,75\nOrtalama {carpilmis_ortalama:.2f}")
    goruntu_ciz(sag, eklenmis, f"x × 0,75 + 20\nOrtalama {eklenmis_ortalama:.2f}")
    figur.supxlabel(fark_ozeti)
    sonucu_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
