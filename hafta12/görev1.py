import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ortak import SONUCLAR, VERI, csv_yaz, json_yaz, oku


YONTEMLER = (
    ("TM_SQDIFF", cv2.TM_SQDIFF, True),
    ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED, True),
    ("TM_CCORR", cv2.TM_CCORR, False),
    ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED, False),
    ("TM_CCOEFF", cv2.TM_CCOEFF, False),
    ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED, False),
)


def cebe_gore_degerlendir(merkez, cepler):
    if not cepler:
        return None, None, None
    cep = min(cepler, key=lambda kayit: np.linalg.norm(np.subtract(merkez, kayit["merkez_xy"])))
    uzaklik = float(np.linalg.norm(np.subtract(merkez, cep["merkez_xy"])))
    dogru = uzaklik <= 12 and cep["durum"] == "dolu" and cep.get("aci_derece", 0) == 0
    return cep, uzaklik, dogru


def haritalari_ciz(yol, goruntu, sablon, haritalar, kayitlar):
    fig, eksen = plt.subplots(2, len(kayitlar), figsize=(19, 5.4), layout="constrained")
    rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
    h, w = sablon.shape
    for i, (harita, kayit) in enumerate(zip(haritalar, kayitlar)):
        x, y = kayit["sol_ust_xy"]
        ust, alt = eksen[:, i]
        renk = "#ef4444" if kayit["dogru"] is False else "#29e7a2"
        ust.imshow(harita, cmap="viridis_r" if kayit["optimum"] == "minimum" else "viridis")
        ust.scatter([x], [y], marker="+", s=114, linewidths=1.9, color="#fff4bd")
        ust.set_title(kayit["yontem"], fontsize=12)
        ust.set_xlabel(f"{kayit['optimum']} · {kayit['skor']:.6g}", fontsize=11)
        ust.set_xticks([])
        ust.set_yticks([])
        alt.imshow(rgb)
        alt.add_patch(Rectangle((x, y), w, h, linewidth=2.2, edgecolor=renk, facecolor="none"))
        alt.set_xticks([])
        alt.set_yticks([])
        durum = ""
        if kayit["dogru"] is not None:
            durum = " · Doğru" if kayit["dogru"] else " · Yanlış"
        alt.set_xlabel(f"Merkez {tuple(kayit['merkez_xy'])}{durum}", fontsize=11)
        for alan in (ust, alt):
            for kenar in alan.spines.values():
                kenar.set_visible(False)
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Altı OpenCV yöntemiyle fikstürde en iyi eşleşmeyi bulur.")
    parser.add_argument("--veri", type=Path, default=VERI)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR)
    args = parser.parse_args()

    sahne = oku(args.veri / "fikstur_A.png")
    renkli = oku(args.veri / "fikstur_A.png", renkli=True)
    sablon = oku(args.veri / "sablon_parca.png")
    h, w = sablon.shape
    etiket_yolu = args.veri / "fikstur_A_dogru_cevap.json"
    cepler = json.loads(etiket_yolu.read_text(encoding="utf-8-sig"))["cepler"] if etiket_yolu.is_file() else []

    haritalar, kayitlar = [], []
    for ad, yontem, minimum in YONTEMLER:
        harita = cv2.matchTemplate(sahne, sablon, yontem)
        en_az, en_cok, az_konum, cok_konum = cv2.minMaxLoc(harita)
        skor, (x, y) = (en_az, az_konum) if minimum else (en_cok, cok_konum)
        merkez = [x + w // 2, y + h // 2]
        cep, uzaklik, dogru = cebe_gore_degerlendir(merkez, cepler)
        haritalar.append(harita)
        kayitlar.append({
            "yontem": ad, "optimum": "minimum" if minimum else "maksimum", "skor": skor,
            "sol_ust_xy": [x, y], "merkez_xy": merkez, "cep": cep, "uzaklik_px": uzaklik,
            "dogru": dogru, "yama_ortalamasi": float(sahne[y:y+h, x:x+w].mean()),
        })
        print(f"{ad:18s} {skor: .8g} | merkez {tuple(merkez)} | {dogru}")

    haritalari_ciz(args.cikti / "görev1.png", renkli, sablon, haritalar, kayitlar)
    json_yaz(args.cikti / "görev1.json", {
        "harita_boyutu_yx": list(haritalar[0].shape),
        "sablon_ortalamasi": float(sablon.mean()),
        "sonuclar": kayitlar,
    })
    csv_yaz(args.cikti / "görev1.csv", ("yöntem", "optimum", "skor", "x", "y", "merkez x", "merkez y", "doğru"),
            ([k["yontem"], k["optimum"], k["skor"], *k["sol_ust_xy"], *k["merkez_xy"], k["dogru"]] for k in kayitlar))


if __name__ == "__main__":
    main()
