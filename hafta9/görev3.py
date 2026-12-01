from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np

from ortak import argumanlari_al, bgr_oku, goruntu_kaydet, goruntuleri_kaydet


GENISLIK = 7680
YUKSEKLIK = 4320
TEKRAR = 7


def bmp_8k_olustur():
    goruntu = np.empty((YUKSEKLIK, GENISLIK, 3), dtype=np.uint8)
    serit = np.arange(GENISLIK, dtype=np.int16) // 60
    for i in range(18):
        boy = goruntu[i * 240:(i + 1) * 240]
        boy[:, :, 0] = 34 + serit
        boy[:, :, 1] = 35 + 11 * i
        boy[:, :, 2] = np.where((serit // 16 + i // 3) % 2 == 0, 228 - serit, 60 + serit)
    return goruntu


def ikiye_bol_ve_olc(goruntu):
    sonuc = np.empty_like(goruntu)
    iki = np.uint8(2)
    np.floor_divide(goruntu, iki, out=sonuc)
    sureler = []
    for _ in range(TEKRAR):
        baslangic = perf_counter_ns()
        np.floor_divide(goruntu, iki, out=sonuc)
        bitis = perf_counter_ns()
        sureler.append(bitis - baslangic)
    return sonuc, sureler


def main():
    args = argumanlari_al("8K BMP piksel bölme işlemini ölç", 3)
    klasor = args.cikti.with_name(f"{args.cikti.stem}_dosyalar")
    kaynak_yolu = klasor / "8k_orijinal.bmp"
    sonuc_yolu = klasor / "8k_ikiye_bolunmus.bmp"
    goruntu_kaydet(bmp_8k_olustur(), kaynak_yolu)
    kaynak = bgr_oku(kaynak_yolu)
    if kaynak.shape != (YUKSEKLIK, GENISLIK, 3):
        raise RuntimeError("8K BMP beklenen boyutta açılamadı.")

    sonuc, sureler = ikiye_bol_ve_olc(kaynak)
    goruntu_kaydet(sonuc, sonuc_yolu)
    ortanca = int(median(sureler))
    rapor = "\n".join((
        f"UHD 8K | {GENISLIK}×{YUKSEKLIK} | 3 kanal | {kaynak.size} kanal değeri",
        f"Orijinal dosya {kaynak_yolu.stat().st_size} bayt",
        f"İkiye bölünmüş dosya {sonuc_yolu.stat().st_size} bayt",
        "uint8 değerler tamsayıya doğru aşağı yuvarlanarak ikiye bölündü.",
        f"{TEKRAR} ölçüm (ns) " + ", ".join(map(str, sureler)),
        f"Ortanca {ortanca} ns ({ortanca / 1e6:.3f} ms)",
        "Ölçüm yalnız bölme işlemini kapsar. Dosya işlemleri, çıktı dizisi ayırma ve ilk ısınma çalıştırması ölçüm dışıdır.",
    ))
    (klasor / "sure_olcumu.txt").write_text(rapor + "\n", encoding="utf-8")
    print(rapor)
    goruntuleri_kaydet([
        ("8K orijinal", cv2.resize(kaynak, (640, 360), interpolation=cv2.INTER_AREA)),
        ("Kanal değerleri ÷ 2", cv2.resize(sonuc, (640, 360), interpolation=cv2.INTER_AREA)),
    ], args.cikti, f"7 ölçümün ortancası {ortanca / 1e6:.3f} ms")


if __name__ == "__main__":
    main()
