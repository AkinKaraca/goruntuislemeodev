import cv2

from görev3 import mutlak_hata_toplami
from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    islem_modulu,
    renkli_goruntu_oku,
)


def yuvarla(deger):
    return (deger + (1 << 13)) >> 14


def rgb_ycrcb(goruntu, mod="cpu"):
    xp = islem_modulu(mod)
    rgb = xp.asarray(goruntu, dtype=xp.int32)
    kirmizi, yesil, mavi = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = yuvarla(4899 * kirmizi + 9617 * yesil + 1868 * mavi)
    cr = 128 + yuvarla(11682 * (kirmizi - y))
    cb = 128 + yuvarla(9241 * (mavi - y))
    ycrcb = xp.stack((y, cr, cb), axis=-1)
    return cpuya_al(xp.clip(ycrcb, 0, 255).astype(xp.uint8))


def ycrcb_rgb(goruntu, mod="cpu"):
    xp = islem_modulu(mod)
    ycrcb = xp.asarray(goruntu, dtype=xp.int32)
    y = ycrcb[..., 0]
    cr = ycrcb[..., 1] - 128
    cb = ycrcb[..., 2] - 128
    kirmizi = y + yuvarla(22987 * cr)
    yesil = y + yuvarla(-11698 * cr - 5636 * cb)
    mavi = y + yuvarla(29049 * cb)
    rgb = xp.stack((kirmizi, yesil, mavi), axis=-1)
    return cpuya_al(xp.clip(rgb, 0, 255).astype(xp.uint8))


def main():
    args = argumanlari_al("RGB ve YCrCb arasında iki yönlü renk uzayı dönüşümü", 4)
    rgb = renkli_goruntu_oku(args.gorsel)
    ycrcb_opencv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb_elle = rgb_ycrcb(rgb, args.mod)
    rgb_opencv = cv2.cvtColor(ycrcb_opencv, cv2.COLOR_YCrCb2RGB)
    rgb_elle = ycrcb_rgb(ycrcb_opencv, args.mod)

    ileri_hata = mutlak_hata_toplami(ycrcb_opencv, ycrcb_elle, args.mod)
    ters_hata = mutlak_hata_toplami(rgb_opencv, rgb_elle, args.mod)
    print(f"RGB → YCrCb mutlak fark toplamı {ileri_hata}")
    print(f"YCrCb → RGB mutlak fark toplamı {ters_hata}")
    goruntuleri_kaydet([
        ("Elle Y kanalı", ycrcb_elle[..., 0]),
        ("Elle Cr kanalı", ycrcb_elle[..., 1]),
        ("Elle Cb kanalı", ycrcb_elle[..., 2]),
        ("Orijinal RGB", rgb),
        ("OpenCV ters dönüşüm", rgb_opencv),
        ("Elle ters dönüşüm", rgb_elle),
    ], args.cikti, f"Mutlak hata toplamı   RGB → YCrCb {ileri_hata}   |   YCrCb → RGB {ters_hata}", 3)


if __name__ == "__main__":
    main()
