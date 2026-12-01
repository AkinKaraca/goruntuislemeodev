from struct import unpack_from

import cv2

from ortak import KLASOR, argumanlari_al, bgr_oku, ekranda_goster, goruntu_kaydet, goruntuleri_kaydet


def bmp_bilgileri(yol):
    with yol.open("rb") as dosya:
        baslik = dosya.read(54)
    if len(baslik) < 54 or baslik[:2] != b"BM":
        raise ValueError(f"Windows BMP başlığı okunamadı ({yol})")

    ofset = unpack_from("<I", baslik, 10)[0]
    dib, en, boy, _, bit, sikistirma = unpack_from("<IiiHHI", baslik, 14)
    if dib < 40 or en <= 0 or boy == 0 or sikistirma != 0:
        raise ValueError(f"Sıkıştırılmamış Windows BMP bekleniyor ({yol})")

    satir = (en * bit + 7) // 8
    hizali_satir = (satir + 3) // 4 * 4
    return {
        "en": en,
        "boy": abs(boy),
        "bit": bit,
        "baslik": 14 + dib,
        "palet_ve_ek": ofset - 14 - dib,
        "satir_dolgusu": hizali_satir - satir,
        "piksel_bayti": hizali_satir * abs(boy),
        "dosya_bayti": yol.stat().st_size,
    }


def boyut_satiri(ad, bilgi, kanal):
    return (
        f"{ad} | {bilgi['en']}×{bilgi['boy']} | {kanal} kanal | {bilgi['bit']} bit/piksel | "
        f"piksel verisi {bilgi['piksel_bayti']} bayt | dosya {bilgi['dosya_bayti']} bayt\n"
        f"Başlık {bilgi['baslik']} bayt | palet ve ek alan {bilgi['palet_ve_ek']} bayt | "
        f"satır başına dolgu {bilgi['satir_dolgusu']} bayt"
    )


def main():
    args = argumanlari_al("BMP dosya boyutunu kanal sayısına göre karşılaştır", 2, gorsel=True, goster=True)
    kaynak = args.gorsel if args.gorsel is not None else KLASOR / "ornekler" / "renkli_1000.bmp"
    renkli = bgr_oku(kaynak)
    kaynak_bilgisi = bmp_bilgileri(kaynak)
    if renkli.shape != (1000, 1000, 3) or kaynak_bilgisi["bit"] != 24:
        raise SystemExit("1000×1000 boyutunda 24 bit renkli bir BMP verin.")

    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    gri_yolu = args.cikti.with_name(f"{args.cikti.stem}_gri.bmp")
    goruntu_kaydet(gri, gri_yolu)
    gri_bilgisi = bmp_bilgileri(gri_yolu)
    yuzde = 100 * (1 - gri_bilgisi["dosya_bayti"] / kaynak_bilgisi["dosya_bayti"])
    rapor = "\n\n".join((
        boyut_satiri("Renkli BMP", kaynak_bilgisi, 3),
        boyut_satiri("Gri BMP", gri_bilgisi, 1),
        f"Aynı çözünürlükte gri BMP dosyası %{yuzde:.2f} daha küçük. "
        "8 bit BMP, gri düzeyler için renk paleti saklar.",
    ))
    args.cikti.with_name(f"{args.cikti.stem}_olcum.txt").write_text(rapor + "\n", encoding="utf-8")
    print(rapor)
    goruntuleri_kaydet([
        (f"Renkli · {kaynak_bilgisi['dosya_bayti']} bayt", renkli),
        (f"Gri · {gri_bilgisi['dosya_bayti']} bayt", gri),
    ], args.cikti, "1000×1000 piksel")
    if args.goster:
        ekranda_goster((("Renkli BMP", renkli), ("Gri BMP", gri)))


if __name__ == "__main__":
    main()
