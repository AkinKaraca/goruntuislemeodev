import numpy as np
from matplotlib.figure import Figure

from görev4 import dft, idft, tek_tarafli_genlik
from görev5 import ornek_sinyaller
from ortak import argumanlari_al, figur_kaydet, vektoru_dogrula


def frekanslari_filtrele(harmonikler, esik):
    if not np.isfinite(esik) or esik < 0:
        raise ValueError("Genlik eşiği sıfır veya pozitif olmalıdır.")
    dizi = vektoru_dogrula(harmonikler)
    genlikler = tek_tarafli_genlik(dizi)
    indisler = np.arange(len(dizi))
    cift_indisleri = np.minimum(indisler, len(dizi) - indisler)
    return np.where(genlikler[cift_indisleri] >= esik, dizi, 0)


def rmse(referans, sinyal):
    return float(np.sqrt(np.mean((referans - sinyal) ** 2)))


def main():
    args = argumanlari_al("Harmonik genlik eşiğiyle sinyali yeniden üretme", 6, esik=1.50)
    zaman, temiz_sinyaller, gurultulu_sinyaller = ornek_sinyaller()
    figur = Figure(figsize=(11, 8), layout="constrained")
    eksenler = figur.subplots(3, 1, sharex=True)
    adlar = ("50 Hz", "30 Hz", "50 Hz + 30 Hz")

    for eksen, ad, temiz, gurultulu in zip(eksenler, adlar, temiz_sinyaller, gurultulu_sinyaller):
        filtreli = frekanslari_filtrele(dft(gurultulu), args.esik)
        geri = idft(filtreli).real
        normal_hata = rmse(temiz, gurultulu)
        yeni_hata = rmse(temiz, geri)
        bilesen_sayisi = int(np.count_nonzero(tek_tarafli_genlik(filtreli)))
        eksen.plot(zaman, gurultulu, color="tab:orange", alpha=0.55, linewidth=1, label="Gürültülü")
        eksen.plot(zaman, temiz, color="black", linestyle="--", linewidth=1.2, label="Gürültüsüz referans")
        eksen.plot(zaman, geri, color="tab:blue", linewidth=1.2, label="Ters DFT sonucu")
        eksen.set(ylabel="Değer", title=f"{ad} · RMSE {normal_hata:.3f} → {yeni_hata:.3f}")
        eksen.grid(axis="y", alpha=0.20)
        print(f"{ad} | Korunan tek taraflı bileşen {bilesen_sayisi} | RMSE {normal_hata:.4f} → {yeni_hata:.4f}")

    eksenler[0].legend(loc="upper right", ncols=3, fontsize=9)
    eksenler[-1].set_xlabel("Zaman (s)")
    figur.suptitle(f"Frekans filtresi · genlik eşiği {args.esik:g}")
    figur_kaydet(figur, args.cikti)


if __name__ == "__main__":
    main()
