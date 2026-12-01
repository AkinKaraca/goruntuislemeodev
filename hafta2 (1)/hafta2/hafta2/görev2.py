import numpy as np
from matplotlib.figure import Figure

from ortak import (
    argumanlari_al,
    dorde_bol,
    goruntu_ciz,
    gri_goruntu_oku,
    parcalari_isle,
    sonucu_kaydet,
)


PARLAKLIK_MIKTARLARI = (30, -35, 60, -65)


def parlaklik_girdilerini_hazirla(goruntu):
    return list(zip(dorde_bol(goruntu), PARLAKLIK_MIKTARLARI))


def parlaklik_degistir(parca, miktar):
    return np.clip(parca.astype(np.int16) + miktar, 0, 255).astype(np.uint8)


def parlakligi_uygula(girdiler, thread_sayisi):
    sol_ust, sag_ust, sol_alt, sag_alt = parcalari_isle(
        parlaklik_degistir, girdiler, thread_sayisi
    )
    ust = np.concatenate((sol_ust, sag_ust), axis=1)
    alt = np.concatenate((sol_alt, sag_alt), axis=1)
    return np.concatenate((ust, alt), axis=0)


def main():
    args = argumanlari_al("Dört thread ile parça parlaklıklarını ayarlama", "görev2.png")
    gri = gri_goruntu_oku(args.gorsel)
    girdiler = parlaklik_girdilerini_hazirla(gri)
    ayarlanmis = parlakligi_uygula(girdiler, 4)

    sol_ust, sag_ust, sol_alt, sag_alt = PARLAKLIK_MIKTARLARI
    baslik = (
        f"4 thread ile parlaklık ayarı\n"
        f"Üst {sol_ust:+d} / {sag_ust:+d}   Alt {sol_alt:+d} / {sag_alt:+d}"
    )
    figur = Figure(figsize=(8, 4.5), layout="constrained")
    sol, sag = figur.subplots(1, 2)
    goruntu_ciz(sol, gri, "Orijinal gri görüntü")
    goruntu_ciz(sag, ayarlanmis, baslik)
    sonucu_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
