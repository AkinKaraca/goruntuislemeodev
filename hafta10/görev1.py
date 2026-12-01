import cv2
import numpy as np
from matplotlib.figure import Figure

from ortak import argumanlari_al, disparite_ciz, fark_olc, figur_kaydet, stereo_verisi_oku


def sabit_noktayi_cevir(ham, en_kucuk_fark=0):
    gecersiz = ham <= (en_kucuk_fark - 1) * 16
    sonuc = ham.astype(np.float32) / 16
    sonuc[gecersiz] = np.nan
    return sonuc


def opencv_bm(sol, sag, blok=9, aralik=32):
    eslestirici = cv2.StereoBM_create(numDisparities=aralik, blockSize=blok)
    eslestirici.setMinDisparity(0)
    eslestirici.setTextureThreshold(8)
    return sabit_noktayi_cevir(eslestirici.compute(sol, sag))


def opencv_sgbm(sol, sag, blok=5, aralik=32):
    eslestirici = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=aralik,
        blockSize=blok,
        P1=8 * blok ** 2,
        P2=32 * blok ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=50,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    return sabit_noktayi_cevir(eslestirici.compute(sol, sag))


def main():
    args = argumanlari_al("OpenCV StereoBM ve StereoSGBM ile fark haritası", 1)
    sol, sag, gercek = stereo_verisi_oku()
    bm = opencv_bm(sol, sag)
    sgbm = opencv_sgbm(sol, sag)

    figur = Figure(figsize=(9, 7), layout="constrained")
    eksenler = figur.subplots(2, 2)
    eksenler[0, 0].imshow(sol, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 0].set_title("Görünüm 1 (sol)")
    eksenler[0, 0].axis("off")
    harita = disparite_ciz(eksenler[0, 1], gercek, "Görünüm 1’e taşınan referans")

    for eksen, ad, fark in zip(eksenler[1], ("StereoBM", "StereoSGBM"), (bm, sgbm)):
        olcum = fark_olc(fark, gercek)
        print(
            f"{ad} | kapsama %{olcum['kapsama']:.2f} | MAE {olcum['mae']:.3f} piksel | "
            f"RMSE {olcum['rmse']:.3f} piksel | hata >1 piksel %{olcum['bad1']:.2f}"
        )
        disparite_ciz(eksen, fark, f"{ad} · MAE {olcum['mae']:.2f} px")

    figur.colorbar(harita, ax=[eksenler[0, 1], *eksenler[1]], label="Fark (piksel)", shrink=0.84)
    figur_kaydet(figur, args.cikti)
    np.savez_compressed(args.cikti.with_stem(f"{args.cikti.stem}_haritalar").with_suffix(".npz"),
                        bm=bm, sgbm=sgbm, gercek=gercek)


if __name__ == "__main__":
    main()
