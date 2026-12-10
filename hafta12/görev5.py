import argparse
import json
from pathlib import Path

import cv2

from konveyor import Sayac, cevapla_karsilastir, kareleri_oku, parcayi_ara
from ortak import SONUCLAR, VERI, csv_yaz, json_yaz, oku


ESIKLER = tuple(i / 100 for i in range(50, 91))


def esikleri_dene(video, sablonlar):
    sayaclar = {ad: {esik: Sayac() for esik in ESIKLER} for ad in sablonlar}
    en_yuksek_skorlar = dict.fromkeys(sablonlar, -1.0)
    for i, kare, _ in kareleri_oku(video):
        for ad, sablon in sablonlar.items():
            bulgular, en_yuksek = parcayi_ara(kare, sablon, ESIKLER[0])
            en_yuksek_skorlar[ad] = max(en_yuksek, en_yuksek_skorlar[ad])
            for esik, sayac in sayaclar[ad].items():
                sayac.guncelle([bulgu for bulgu in bulgular if bulgu.skor >= esik], i)
    return sayaclar, en_yuksek_skorlar


def main():
    parser = argparse.ArgumentParser(description="Zor videoda eşikleri ve farklı sahneden alınan şablonu karşılaştırır.")
    parser.add_argument("--veri", type=Path, default=VERI)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    video = args.veri / "konveyor_zor.mp4"
    sablonlar = {ad: oku(args.veri / ad) for ad in ("sablon_konveyor.png", "sablon_parca.png")}
    sayaclar, tepe_skorlari = esikleri_dene(video, sablonlar)
    cevap = json.loads((args.veri / "konveyor_zor_dogru_cevap.json").read_text(encoding="utf-8-sig"))

    ayrintilar = {}
    satirlar = []
    for ad, esikler in sayaclar.items():
        ayrintilar[ad] = {"en_yuksek_skor": round(tepe_skorlari[ad], 6), "esikler": {}}
        for esik, sayac in esikler.items():
            olcum = cevapla_karsilastir(sayac.gecisler, cevap)
            ayrintilar[ad]["esikler"][f"{esik:.2f}"] = olcum
            sayim = olcum["sayim"]
            dogru = olcum["dogru_hedef"]
            satirlar.append((ad, f"{esik:.2f}", sayim, dogru, olcum["kacan_hedef"], olcum["yanlis_kare_pul"],
                             olcum["yanlis_somun"], olcum["eslesmeyen_sayim"]))
            print(f"{ad} | {esik:.2f} | sayım {sayim} | doğru hedef {dogru}/{olcum['beklenen_hedef']}")

    baslik = ("sablon", "esik", "sayim", "dogru_hedef", "kacan_hedef", "yanlis_kare_pul", "yanlis_somun",
              "eslesmeyen_sayim")
    csv_yaz(args.cikti / "gorev5_esik.csv", baslik, satirlar)
    json_yaz(args.cikti / "gorev5_esik.json", ayrintilar)


if __name__ == "__main__":
    main()
