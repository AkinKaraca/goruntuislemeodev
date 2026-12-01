import numpy as np
from matplotlib.figure import Figure

from görev1 import ORNEKLEME_HIZI, sinus_doldur
from görev2 import gurultu_ekle
from görev4 import baskin_bilesen, dft, spektrumu_ciz
from ortak import argumanlari_al, figur_kaydet


def ornek_sinyaller():
    uzunluk = 256
    zaman = np.arange(uzunluk) / ORNEKLEME_HIZI
    temiz_50 = sinus_doldur(np.empty(uzunluk), np.pi / 6, 12, frekans=50)
    temiz_30 = sinus_doldur(np.empty(uzunluk), -np.pi / 5, 5, frekans=30)
    uretici = np.random.default_rng(79)
    gurultulu_50 = gurultu_ekle(temiz_50, 0.50, rng=uretici)
    gurultulu_30 = gurultu_ekle(temiz_30, 0.50, rng=uretici)
    return zaman, (temiz_50, temiz_30, temiz_50 + temiz_30), (
        gurultulu_50, gurultulu_30, gurultulu_50 + gurultulu_30,
    )


def main():
    args = argumanlari_al("İki gürültülü sinyal ve toplamlarının DFT analizi", 5)
    zaman, temiz_sinyaller, gurultulu_sinyaller = ornek_sinyaller()
    harmonikler = tuple(dft(sinyal) for sinyal in gurultulu_sinyaller)
    adlar = ("50 Hz · Genlik 12", "30 Hz · Genlik 5", "50 Hz + 30 Hz")

    figur = Figure(figsize=(11, 8), layout="constrained")
    eksenler = figur.subplots(3, 2)
    for (sol, sag), ad, sinyal, dft_degerleri in zip(eksenler, adlar, gurultulu_sinyaller, harmonikler):
        sol.plot(zaman, sinyal, color="tab:orange", linewidth=1)
        sol.set(xlabel="Zaman (s)", ylabel="Değer", title=f"{ad} · gürültülü sinyal")
        sol.grid(axis="y", alpha=0.25)
        spektrumu_ciz(sag, dft_degerleri, ORNEKLEME_HIZI, f"{ad} · tek taraflı spektrum")
        _, frekans, genlik = baskin_bilesen(dft_degerleri, ORNEKLEME_HIZI)
        print(f"{ad} | Baskın tepe {frekans:g} Hz | Genlik {genlik:.3f}")

    toplam_genlikleri = 2 * np.abs(harmonikler[-1][[30, 50]]) / len(zaman)
    print(f"Toplam sinyalde 30 Hz genliği {toplam_genlikleri[0]:.3f}, 50 Hz genliği {toplam_genlikleri[1]:.3f}.")
    figur_kaydet(figur, args.cikti)
    veri_ciktisi = args.cikti.with_stem(f"{args.cikti.stem}_harmonikler").with_suffix(".npz")
    np.savez_compressed(
        veri_ciktisi,
        zaman=zaman,
        temiz_sinyaller=temiz_sinyaller,
        gurultulu_sinyaller=gurultulu_sinyaller,
        harmonikler=harmonikler,
        ornekleme_hizi=ORNEKLEME_HIZI,
    )
    print(f"Sinyaller ve karmaşık harmonik vektörleri {veri_ciktisi}")


if __name__ == "__main__":
    main()
