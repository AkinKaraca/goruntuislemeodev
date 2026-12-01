from matplotlib.figure import Figure

from ortak import argumanlari_al, goruntu_ciz, gri_goruntu_oku, sonucu_kaydet


def main():
    args = argumanlari_al("Gri görüntüyü 8 bitten 6 bite nicemleme", "görev1.png")
    gri = gri_goruntu_oku(args.gorsel)
    nicemlenmis = gri >> 2

    print(f"8-bit görüntü aralığı: {gri.min()}–{gri.max()}")
    print(f"6-bit görüntü aralığı: {nicemlenmis.min()}–{nicemlenmis.max()}")

    figur = Figure(figsize=(8, 5), layout="constrained")
    sol, sag = figur.subplots(1, 2)
    goruntu_ciz(sol, gri, "8-bit gri görüntü")
    goruntu_ciz(sag, nicemlenmis, "6-bit nicemlenmiş görüntü", 63)
    sonucu_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
