import argparse
import json
from pathlib import Path

import cv2

from konveyor import cevapla_karsilastir, video_say
from ortak import SONUCLAR, VERI, json_yaz, oku


def main():
    parser = argparse.ArgumentParser(description="Konveyörde x=480 çizgisini geçen parçaları sayar.")
    parser.add_argument("--veri", type=Path, default=VERI)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR)
    parser.add_argument("--esik", type=float, default=0.80)
    args = parser.parse_args()
    if not 0 < args.esik <= 1:
        parser.error("--esik 0 ile 1 arasında olmalıdır ve 0 hariçtir.")

    cv2.setNumThreads(1)
    sablon = oku(args.veri / "sablon_konveyor.png")
    sonuclar = {}
    for ad in ("kolay", "zor"):
        video = f"konveyor_{ad}"
        cikti_adi = f"gorev4_{video}.mp4"
        gecisler, kare_sayisi = video_say(args.veri / f"{video}.mp4", sablon, args.esik, args.cikti / cikti_adi)
        cevap = json.loads((args.veri / f"{video}_dogru_cevap.json").read_text(encoding="utf-8-sig"))
        tablo = cevapla_karsilastir(gecisler, cevap)
        sonuclar[ad] = {"esik": args.esik, "islenen_kare": kare_sayisi, "cikti_video": cikti_adi, **tablo}
        print(f"{video} | sayım {tablo['sayim']} | doğru hedef {tablo['dogru_hedef']}/{tablo['beklenen_hedef']}")
    json_yaz(args.cikti / "gorev4_sayim.json", sonuclar)


if __name__ == "__main__":
    main()
