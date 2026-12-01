import numpy as np
from matplotlib.figure import Figure

from görev1 import ORNEKLEME_HIZI
from görev2 import ornek_gurultulu_sinyal
from ortak import argumanlari_al, figur_kaydet, vektoru_dogrula


def dogrudan_donustur(vektor, yon):
    degerler = vektoru_dogrula(vektor)
    uzunluk = len(degerler)
    indisler = np.arange(uzunluk)
    katsayilar = np.empty(uzunluk, dtype=np.complex128)
    aci_adimi = yon * 2j * np.pi / uzunluk

    for k in range(uzunluk):
        agirliklar = np.exp(aci_adimi * k * indisler)
        katsayilar[k] = np.dot(degerler, agirliklar)
    return katsayilar


def dft(vektor):
    return dogrudan_donustur(vektor, -1)


def idft(harmonikler):
    sonuc = dogrudan_donustur(harmonikler, 1)
    return sonuc / len(sonuc)


def tek_tarafli_genlik(harmonikler):
    uzunluk = len(harmonikler)
    genlik = np.abs(harmonikler[:uzunluk // 2 + 1]) / uzunluk
    genlik[1:-1] *= 2
    return genlik


def spektrumu_ciz(eksen, harmonikler, ornekleme_hizi, baslik):
    genlikler = tek_tarafli_genlik(harmonikler)
    frekanslar = np.arange(len(genlikler)) * ornekleme_hizi / len(harmonikler)
    eksen.stem(frekanslar, genlikler, linefmt="tab:blue", markerfmt=" ", basefmt=" ")
    eksen.set(xlim=(0, ornekleme_hizi / 2), xlabel="Frekans (Hz)", ylabel="Genlik", title=baslik)
    eksen.set_ylim(bottom=0)
    eksen.grid(axis="y", alpha=0.25)


def baskin_bilesen(harmonikler, ornekleme_hizi):
    genlikler = tek_tarafli_genlik(harmonikler)
    indis = int(np.argmax(genlikler))
    frekans = indis * ornekleme_hizi / len(harmonikler)
    return indis, frekans, genlikler[indis]


def diger_bilesenlerin_payi(harmonikler, baskin_indis):
    enerji = np.abs(harmonikler) ** 2
    toplam = enerji.sum()
    if toplam == 0:
        return 0.0
    enerji[baskin_indis] = 0
    enerji[-baskin_indis] = 0
    return 100 * enerji.sum() / toplam


def main():
    args = argumanlari_al("Gürültüsüz ve gürültülü sinyalin DFT analizi", 4)
    _, temiz, gurultulu = ornek_gurultulu_sinyal()
    temiz_dft = dft(temiz)
    gurultulu_dft = dft(gurultulu)

    figur = Figure(figsize=(10, 6.5), layout="constrained")
    eksenler = figur.subplots(2, 1, sharex=True, sharey=True)
    for eksen, ad, harmonikler in zip(
        eksenler, ("Gürültüsüz", "Gürültülü"), (temiz_dft, gurultulu_dft)
    ):
        indis, frekans, genlik = baskin_bilesen(harmonikler, ORNEKLEME_HIZI)
        pay = diger_bilesenlerin_payi(harmonikler, indis)
        print(f"{ad} | Baskın tepe {frekans:g} Hz | Genlik {genlik:.3f} | Diğer bileşenlerin enerji payı %{pay:.2f}")
        spektrumu_ciz(eksen, harmonikler, ORNEKLEME_HIZI, f"{ad} · tepe {frekans:g} Hz · diğer enerji %{pay:.2f}")

    figur_kaydet(figur, args.cikti)
    veri_ciktisi = args.cikti.with_stem(f"{args.cikti.stem}_harmonikler").with_suffix(".npz")
    np.savez_compressed(veri_ciktisi, gurultusuz=temiz_dft, gurultulu=gurultulu_dft, ornekleme_hizi=ORNEKLEME_HIZI)
    print(f"Karmaşık harmonik vektörleri {veri_ciktisi}")


if __name__ == "__main__":
    main()
