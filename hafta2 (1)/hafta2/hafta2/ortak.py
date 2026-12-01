import argparse
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter

import numpy as np
from matplotlib import get_data_path
from PIL import Image


TEKRAR_SAYISI = 9


def argumanlari_al(aciklama, sonuc_dosyasi):
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument("gorsel", nargs="?", type=Path, help="İşlenecek görselin yolu")
    varsayilan_cikti = Path(__file__).resolve().parent / "sonuclar" / sonuc_dosyasi
    parser.add_argument("--cikti", type=Path, default=varsayilan_cikti, help="Sonuç dosyasının yolu")
    return parser.parse_args()


def gri_goruntu_oku(gorsel):
    if gorsel is None:
        gorsel = Path(get_data_path()) / "sample_data" / "grace_hopper.jpg"
    with Image.open(gorsel) as resim:
        return np.array(resim.convert("L"), dtype=np.uint8)


def dorde_bol(goruntu):
    yukseklik, genislik = goruntu.shape
    if min(yukseklik, genislik) < 2:
        raise ValueError("Görüntüyü dörde bölmek için en ve boy en az 2 piksel olmalı.")

    orta_y = yukseklik // 2
    orta_x = genislik // 2
    return (
        goruntu[:orta_y, :orta_x],
        goruntu[:orta_y, orta_x:],
        goruntu[orta_y:, :orta_x],
        goruntu[orta_y:, orta_x:],
    )


def parcalari_isle(islem, girdiler, thread_sayisi):
    sonuclar = [None] * len(girdiler)
    hatalar = [None] * thread_sayisi

    def calistir(thread_no):
        try:
            for i in range(thread_no, len(girdiler), thread_sayisi):
                sonuclar[i] = islem(*girdiler[i])
        except Exception as hata:
            hatalar[thread_no] = hata

    threadler = [Thread(target=calistir, args=(i,)) for i in range(thread_sayisi)]
    for thread in threadler:
        thread.start()
    for thread in threadler:
        thread.join()

    for hata in hatalar:
        if hata is not None:
            raise hata
    return sonuclar


def sureleri_olc(islem, girdiler, tekrar=TEKRAR_SAYISI):
    sureler = {1: [], 4: []}
    sonuclar = {}
    for i in range(tekrar):
        sira = (1, 4) if i % 2 == 0 else (4, 1)
        for thread_sayisi in sira:
            baslangic = perf_counter()
            sonuc = islem(girdiler, thread_sayisi)
            sureler[thread_sayisi].append((perf_counter() - baslangic) * 1000)
            sonuclar[thread_sayisi] = sonuc

    if not np.array_equal(sonuclar[1], sonuclar[4]):
        raise RuntimeError("1 ve 4 thread farklı sonuç verdi.")
    return sonuclar[4], median(sureler[1]), median(sureler[4])


def sure_ozeti(ad, tek, dort):
    return "\n".join([
        ad,
        f"{TEKRAR_SAYISI} ölçümün medyanı",
        f"1 thread  {tek:.3f} ms",
        f"4 thread  {dort:.3f} ms",
        f"Süre farkı (4 − 1)  {dort - tek:+.3f} ms",
        "Ölçüme thread başlatma ve sonuçları birleştirme süreleri dahil.",
    ])


def goruntu_ciz(eksen, goruntu, baslik, en_buyuk=255):
    eksen.imshow(goruntu, cmap="gray", vmin=0, vmax=en_buyuk, interpolation="nearest")
    eksen.set_title(baslik)
    eksen.axis("off")


def sonucu_kaydet(sonuc, cikti):
    cikti.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(sonuc, str):
        cikti.write_text(sonuc.rstrip() + "\n", encoding="utf-8")
    else:
        sonuc.savefig(cikti, dpi=150)
    print(f"Sonuç dosyası: {cikti}")
