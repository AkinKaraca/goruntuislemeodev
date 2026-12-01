import cv2

from ortak import (
    argumanlari_al,
    cpuya_al,
    goruntuleri_kaydet,
    islem_modulu,
    renkli_goruntu_oku,
)


def gri_degerleri(goruntu, xp):
    rgb = xp.asarray(goruntu, dtype=xp.int32)
    kirmizi = rgb[..., 0]
    yesil = rgb[..., 1]
    mavi = rgb[..., 2]
    toplam = 9798 * kirmizi + 19235 * yesil + 3735 * mavi
    return ((toplam + (1 << 14)) >> 15).astype(xp.uint8)


def griye_cevir(goruntu, mod="cpu"):
    xp = islem_modulu(mod)
    return cpuya_al(gri_degerleri(goruntu, xp))


def mutlak_hata_toplami(birinci, ikinci, mod="cpu"):
    xp = islem_modulu(mod)
    fark = xp.asarray(birinci, dtype=xp.int16) - xp.asarray(ikinci, dtype=xp.int16)
    return int(xp.abs(fark).sum(dtype=xp.int64))


def main():
    args = argumanlari_al("OpenCV ve elle RGB gri ton dönüşümü", 3)
    rgb = renkli_goruntu_oku(args.gorsel)
    opencv_gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    elle_gri = griye_cevir(rgb, args.mod)
    hata = mutlak_hata_toplami(opencv_gri, elle_gri, args.mod)
    ozet = f"Mutlak piksel farkları toplamı {hata}"
    print(ozet)
    goruntuleri_kaydet([
        ("Orijinal RGB", rgb),
        ("OpenCV gri ton", opencv_gri),
        ("Elle gri ton", elle_gri),
    ], args.cikti, ozet)


if __name__ == "__main__":
    main()
