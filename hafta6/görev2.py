import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure

from görev1 import kutupsal_dogrulari_ciz
from ortak import argumanlari_al, canny_kenari, figur_kaydet, goruntuleri_kaydet, renkli_goruntu_oku


def cizgi_oylari(kenar, mod="cpu"):
    yukseklik, genislik = kenar.shape
    rho_max = int(np.ceil(np.hypot(genislik - 1, yukseklik - 1)))
    rho_degerleri = np.arange(-rho_max, rho_max + 1, dtype=np.int32)
    theta_dereceleri = np.arange(180, dtype=np.float64)
    aci_radyan = np.deg2rad(theta_dereceleri)
    cos_degerleri = np.cos(aci_radyan).astype(np.float32)
    sin_degerleri = np.sin(aci_radyan).astype(np.float32)
    y_noktalari, x_noktalari = (dizi.astype(np.int32) for dizi in np.nonzero(kenar))

    if mod == "cuda":
        from cuda_hough import cuda_cizgi_oylari

        oylar = cuda_cizgi_oylari(x_noktalari, y_noktalari, cos_degerleri, sin_degerleri, rho_max)
        return oylar, rho_degerleri, theta_dereceleri

    oylar = np.zeros((len(rho_degerleri), len(theta_dereceleri)), dtype=np.int32)
    x = x_noktalari.astype(np.float32)
    y = y_noktalari.astype(np.float32)
    for i, (kosinus, sinus) in enumerate(zip(cos_degerleri, sin_degerleri)):
        rho_indisleri = np.rint(x * kosinus + y * sinus).astype(np.int32) + rho_max
        np.add.at(oylar[:, i], rho_indisleri, 1)
    return oylar, rho_degerleri, theta_dereceleri


def esik_ustundeki_dogrular(oylar, rho_degerleri, theta_dereceleri, esik):
    rho_indisleri, theta_indisleri = np.nonzero(oylar >= esik)
    aday_oylari = oylar[rho_indisleri, theta_indisleri]
    oy_sirasi = np.argsort(-aday_oylari, kind="stable")
    bastirilanlar = np.zeros_like(oylar, dtype=bool)
    rho_sayisi, theta_sayisi = oylar.shape
    dogrular = []

    for sira in oy_sirasi:
        rho, theta = int(rho_indisleri[sira]), int(theta_indisleri[sira])
        if bastirilanlar[rho, theta]:
            continue
        dogrular.append((int(rho_degerleri[rho]), float(theta_dereceleri[theta]), int(oylar[rho, theta])))
        for komsu_theta in range(theta - 4, theta + 5):
            komsu_rho = rho
            if not 0 <= komsu_theta < theta_sayisi:
                komsu_rho = rho_sayisi - 1 - rho
            bas, son = max(0, komsu_rho - 5), min(rho_sayisi, komsu_rho + 6)
            bastirilanlar[bas:son, komsu_theta % theta_sayisi] = True
    return dogrular


def oylamayi_kaydet(oylar, rho_degerleri, dogrular, cikti):
    figur = Figure(figsize=(8, 5), layout="constrained")
    eksen = figur.subplots()
    harita = eksen.imshow(
        oylar,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        cmap="magma",
        norm=PowerNorm(gamma=0.6, vmin=0, vmax=max(1, int(oylar.max()))),
        extent=(-0.5, 179.5, rho_degerleri[0] - 0.5, rho_degerleri[-1] + 0.5),
    )
    if dogrular:
        rholar, acilar, _ = zip(*dogrular)
        eksen.scatter(
            acilar, rholar, s=65, facecolors="none", edgecolors="white",
            linewidths=0.9, label="Seçilen tepe",
        )
        eksen.legend(loc="upper right")
    eksen.set_title("Doğru Hough oylama matrisi")
    eksen.set_xlabel("θ (derece)")
    eksen.set_ylabel("ρ (piksel)")
    figur.colorbar(harita, ax=eksen, label="Oy sayısı")
    figur_kaydet(figur, cikti)


def main():
    args = argumanlari_al("Elle doğru Hough dönüşümü ve oylama matrisi", 2, cuda=True, esik=85)
    goruntu = renkli_goruntu_oku(args.gorsel, "cizgi")
    kenar = canny_kenari(goruntu)
    oylar, rho_degerleri, theta_dereceleri = cizgi_oylari(kenar, args.mod)
    if args.mod == "cuda":
        cpu_oylari, _, _ = cizgi_oylari(kenar)
        if not np.array_equal(oylar, cpu_oylari):
            farkli_hucre = np.count_nonzero(oylar != cpu_oylari)
            raise RuntimeError(f"CPU ve CUDA matrislerinde {farkli_hucre} hücre farklı çıktı.")
        print("CPU ile CUDA oylama matrisleri bütün hücrelerde eşleşti.")

    dogrular = esik_ustundeki_dogrular(oylar, rho_degerleri, theta_dereceleri, args.esik)
    kutupsal = [(rho, np.deg2rad(theta)) for rho, theta, _ in dogrular]
    isaretli = kutupsal_dogrulari_ciz(goruntu, kutupsal, (234, 56, 71))
    print(f"Oylama matrisi {oylar.shape[0]} × {oylar.shape[1]}")
    en_yuksek_oy = int(oylar.max())
    if en_yuksek_oy:
        baskin_rho, baskin_theta = np.unravel_index(int(oylar.argmax()), oylar.shape)
        print(f"En yüksek oy {en_yuksek_oy} · ρ {rho_degerleri[baskin_rho]} · θ {theta_dereceleri[baskin_theta]:g}°")
    else:
        print("Kenar pikseli ve oy sayısı 0")
    print(f"Oy eşiği {args.esik:g} · Çizilen doğru {len(dogrular)}")
    for rho, theta, oy in dogrular:
        print(f"ρ {rho:4d} · θ {theta:3g}° · {oy} oy")

    goruntuleri_kaydet([
        ("Orijinal görüntü", goruntu),
        ("Canny kenarları", kenar),
        (f"Bulunan doğrular ({len(dogrular)})", isaretli),
    ], args.cikti)
    oylamayi_kaydet(oylar, rho_degerleri, dogrular, args.cikti.with_stem(f"{args.cikti.stem}_oylama"))


if __name__ == "__main__":
    main()
