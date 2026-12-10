import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ortak import SONUCLAR, VERI, csv_yaz, json_yaz, kaydet, oku


ESIKLER = (0.60, 0.80)
DURUM_RENKLERI = {
    "dogru": (73, 199, 48),
    "bos": (120, 185, 245),
    "ters/egik": (232, 144, 50),
    "kusurlu": (53, 61, 239),
}
DURUM_YAZILARI = {"dogru": "DOGRU", "bos": "BOS", "ters/egik": "TERS/EGIK", "kusurlu": "KUSURLU"}


def standart_eslesmeler(harita, w, h, esik):
    komsu_tepe = cv2.dilate(harita, np.ones((3, 3), dtype=np.uint8))
    yler, xler = np.where((harita > esik) & (harita == komsu_tepe))
    kutular = [[int(x), int(y), w, h] for y, x in zip(yler, xler)]
    skorlar = harita[yler, xler].tolist()
    if not kutular:
        return []
    secilen = cv2.dnn.NMSBoxes(kutular, skorlar, esik, 0.30)
    return [(kutular[i], skorlar[i]) for i in np.asarray(secilen).reshape(-1)]


def fikstur_izgarasi():
    return {
        (satir, sutun): (100 + 110 * sutun, 100 + 110 * satir)
        for satir in range(4) for sutun in range(6)
    }


def ceplere_ata(eslesmeler, merkezler):
    atanan = {}
    disarida = []
    for (x, y, w, h), skor in eslesmeler:
        mx, my = x + w / 2, y + h / 2
        cep = min(merkezler, key=lambda p: (mx - merkezler[p][0]) ** 2 + (my - merkezler[p][1]) ** 2)
        cx, cy = merkezler[cep]
        if (mx - cx) ** 2 + (my - cy) ** 2 <= 16 ** 2:
            atanan[cep] = max(skor, atanan.get(cep, -1.0))
        else:
            disarida.append((x, y, w, h, skor))
    return atanan, disarida


def donuslu_sablonlar(sablon):
    h, w = sablon.shape
    for aci in range(-180, 180, 2):
        if aci == 0:
            yield aci, sablon
        else:
            donus = cv2.getRotationMatrix2D((w / 2, h / 2), aci, 1)
            yield aci, cv2.warpAffine(sablon, donus, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def delik_kontrasti(gri, x, y):
    bolge = gri[y - 34:y + 34, x - 34:x + 34]
    yy, xx = np.ogrid[-34:34, -34:34]
    r2 = xx ** 2 + yy ** 2
    merkez = float(bolge[r2 <= 6 ** 2].mean())
    govde = float(bolge[(r2 >= 12 ** 2) & (r2 <= 20 ** 2) & (yy >= 4)].mean())
    cerceve = float(bolge[(r2 >= 29 ** 2) & (r2 < 32 ** 2)].mean())
    return (govde - merkez) / max(1, govde - cerceve)


def cebi_incele(gri, harita, sablonlar, w, h, merkez, nms_skoru):
    x, y = merkez
    x0, y0 = x - w // 2, y - h // 2
    pay = 5
    bolge = gri[y0 - pay:y0 + h + pay, x0 - pay:x0 + w + pay]
    temel = float(harita[y0 - pay:y0 + pay + 1, x0 - pay:x0 + pay + 1].max())
    donus_skoru, aci = max(
        (cv2.minMaxLoc(cv2.matchTemplate(bolge, aday, cv2.TM_CCOEFF_NORMED))[1], derece)
        for derece, aday in sablonlar
    )
    kontrast = delik_kontrasti(gri, x, y)
    if nms_skoru is None and donus_skoru <= 0.60:
        durum = "bos"
    elif kontrast < 0.50:
        durum = "kusurlu"
    elif abs(aci) >= 5:
        durum = "ters/egik"
    else:
        durum = "dogru"
    return durum, temel, donus_skoru, aci, kontrast


def cevap_durumu(cevap):
    if cevap["durum"] != "dolu":
        return cevap["durum"]
    return "ters/egik" if cevap.get("aci_derece", 0) else "dogru"


def yaz(bolum, metin, konum, renk=(236, 236, 236), boyut=0.51):
    cv2.putText(bolum, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, boyut, renk, 1, cv2.LINE_AA)


def cep_gorseli(resim, satirlar, baslik):
    isaretli = cv2.copyMakeBorder(resim, 38, 12, 0, 0, cv2.BORDER_CONSTANT, value=(28, 29, 33))
    yaz(isaretli, baslik, (18, 25), boyut=0.70)
    for satir in satirlar:
        x, y = satir["merkez_xy"]
        y += 38
        durum = satir["tahmin"]
        etiket = DURUM_YAZILARI[durum]
        if durum == "ters/egik":
            etiket += f" {satir['tahmini_aci']:+d}d"
        renk = DURUM_RENKLERI[durum]
        cv2.rectangle(isaretli, (x - 35, y - 35), (x + 35, y + 35), renk, 2)
        boy, _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        sol = x - boy[0] // 2
        cv2.rectangle(isaretli, (sol - 3, y + 38), (sol + boy[0] + 3, y + 55), (28, 29, 33), -1)
        yaz(isaretli, etiket, (sol, y + 51), renk, 0.43)
    return isaretli


def esik_gorseli(resim, eslesmeler, esik):
    isaretli = cv2.copyMakeBorder(resim, 38, 12, 0, 0, cv2.BORDER_CONSTANT, value=(28, 29, 33))
    yaz(isaretli, f"Esik {esik:.2f} | NMS sonrasi {len(eslesmeler)} kutu", (18, 25), boyut=0.70)
    for (x, y, w, h), skor in eslesmeler:
        y += 38
        cv2.rectangle(isaretli, (x, y), (x + w - 1, y + h - 1), (69, 216, 225), 2)
        cv2.rectangle(isaretli, (x, y - 19), (x + 45, y), (28, 29, 33), -1)
        yaz(isaretli, f"{skor:.3f}", (x + 3, y - 5), (69, 216, 225), 0.43)
    return isaretli


def main():
    parser = argparse.ArgumentParser(description="Fikstür ceplerini şablon eşleştirmeyle denetler.")
    parser.add_argument("--veri", type=Path, default=VERI)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR)
    args = parser.parse_args()
    sablon = oku(args.veri / "sablon_parca.png")
    h, w = sablon.shape
    sablonlar = tuple(donuslu_sablonlar(sablon))
    merkezler = fikstur_izgarasi()
    ozet = {}
    csv_satirlari = []

    for harf in ("A", "B"):
        ad = f"fikstur_{harf}"
        gri = oku(args.veri / f"{ad}.png")
        resim = oku(args.veri / f"{ad}.png", renkli=True)
        harita = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
        eslesmeler = {esik: standart_eslesmeler(harita, w, h, esik) for esik in ESIKLER}
        atamalar = {esik: ceplere_ata(eslesmeler[esik], merkezler) for esik in ESIKLER}
        tahminler = {
            cep: cebi_incele(gri, harita, sablonlar, w, h, merkez, atamalar[0.60][0].get(cep))
            for cep, merkez in merkezler.items()
        }

        cevap = json.loads((args.veri / f"{ad}_dogru_cevap.json").read_text(encoding="utf-8-sig"))
        cevaplar = {(c["satir"], c["sutun"]): c for c in cevap["cepler"]}
        satirlar = []
        for cep, (durum, temel, donus_skoru, aci, kontrast) in tahminler.items():
            beklenen = cevap_durumu(cevaplar[cep])
            satir = {
                "satir": cep[0], "sutun": cep[1], "merkez_xy": merkezler[cep],
                "tahmin": durum, "beklenen": beklenen, "uyumlu": durum == beklenen,
                "standart_skor": round(temel, 6),
                "nms_060": cep in atamalar[0.60][0], "nms_080": cep in atamalar[0.80][0],
                "donuslu_skor": round(donus_skoru, 6),
                "tahmini_aci": None if durum == "bos" else aci,
                "beklenen_aci": cevaplar[cep].get("aci_derece"),
                "delik_kontrasti": round(kontrast, 6),
            }
            satirlar.append(satir)
            csv_satirlari.append((ad, *satir.values()))

        esik_ozeti = {}
        for esik in ESIKLER:
            cepler, disarida = atamalar[esik]
            yakalananlar = [cevap_durumu(cevaplar[cep]) for cep in cepler]
            eksik = [cep for cep in merkezler if cep not in cepler and cevaplar[cep]["durum"] != "bos"]
            esik_ozeti[f"{esik:.2f}"] = {
                "nms_kutu_sayisi": len(eslesmeler[esik]),
                "disarida_kutu_sayisi": len(disarida),
                "eslesen_cep_sayisi": len(cepler),
                "eslesen_durumlar": dict(Counter(yakalananlar)),
                "eslesmeyen_dolu_cepler": eksik,
            }

        dogru_sayisi = sum(satir["uyumlu"] for satir in satirlar)
        ozet[ad] = {
            "dogru_siniflanan": dogru_sayisi, "cep_sayisi": len(satirlar),
            "tahmin_dagilimi": dict(Counter(satir["tahmin"] for satir in satirlar)),
            "beklenen_dagilim": dict(Counter(satir["beklenen"] for satir in satirlar)),
            "cevapta_bildirilen_dogru_yonlu": cevap["dolu_dogru_yonlu"],
            "standart_sablon_esikleri": esik_ozeti, "cepler": satirlar,
        }
        kaydet(args.cikti / f"görev2_{harf}.png", cep_gorseli(resim, satirlar, f"Fikstur {harf} | Cep siniflari"))
        if harf == "B":
            yan_yana = cv2.hconcat([esik_gorseli(resim, eslesmeler[esik], esik) for esik in ESIKLER])
            kaydet(args.cikti / "görev2_B_esikler.png", yan_yana)
        print(f"{ad} | Sınıflandırma {dogru_sayisi}/{len(satirlar)} | {ozet[ad]['tahmin_dagilimi']}")
        for esik, sayilar in esik_ozeti.items():
            print(f"Eşik {esik} | {sayilar['nms_kutu_sayisi']} NMS kutusu | {sayilar['eslesen_durumlar']}")

    csv_yaz(args.cikti / "görev2_cepler.csv", ["fikstur", *satirlar[0].keys()], csv_satirlari)
    json_yaz(args.cikti / "görev2_ozet.json", ozet)


if __name__ == "__main__":
    main()
