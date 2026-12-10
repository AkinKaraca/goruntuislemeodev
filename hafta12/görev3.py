import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from ortak import SONUCLAR, VERI, csv_yaz, json_yaz, kaydet, oku


def eslestirme_girdileri(goruntu, sablon):
    goruntu = np.asarray(goruntu, dtype=np.float64)
    sablon = np.asarray(sablon, dtype=np.float64)
    if goruntu.ndim != 2 or sablon.ndim != 2 or not sablon.size:
        raise ValueError("Girdi ve şablon iki boyutlu ve dolu olmalıdır.")
    if any(a < b for a, b in zip(goruntu.shape, sablon.shape)):
        raise ValueError("Şablon görüntüden büyük olamaz.")
    return goruntu, sablon


def pencere_toplami(matris, sekil):
    h, w = sekil
    integral = np.pad(matris.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def capraz_toplam(goruntu, sablon):
    h, w = goruntu.shape
    sh, sw = sablon.shape
    img_fft = np.fft.rfft2(goruntu)
    sablon_fft = np.fft.rfft2(sablon, s=(h, w), axes=(0, 1))
    sonuc = np.fft.irfft2(img_fft * sablon_fft.conj(), s=(h, w), axes=(0, 1))
    return sonuc[: h - sh + 1, : w - sw + 1]


def my_ssd(goruntu, sablon):
    goruntu, sablon = eslestirme_girdileri(goruntu, sablon)
    pencere_kareleri = pencere_toplami(goruntu**2, sablon.shape)
    sablon_kareleri = np.sum(sablon**2)
    carpimlar = capraz_toplam(goruntu, sablon)
    return np.maximum(pencere_kareleri + sablon_kareleri - 2 * carpimlar, 0)


def my_ncc(goruntu, sablon):
    goruntu, sablon = eslestirme_girdileri(goruntu, sablon)
    sh, sw = sablon.shape
    if np.ptp(sablon) == 0:
        return np.ones((goruntu.shape[0] - sh + 1, goruntu.shape[1] - sw + 1))
    ortalamasiz_sablon = sablon - sablon.mean()
    sablon_enerjisi = np.sum(ortalamasiz_sablon**2)

    toplamlar = pencere_toplami(goruntu, sablon.shape)
    kareler = pencere_toplami(goruntu**2, sablon.shape)
    enerji = np.maximum(kareler - toplamlar**2 / sablon.size, 0)
    pay = capraz_toplam(goruntu, ortalamasiz_sablon)
    payda = np.sqrt(enerji * sablon_enerjisi)
    tolerans = 64 * np.finfo(np.float64).eps * kareler
    skor = np.divide(pay, payda, out=np.zeros_like(pay), where=enerji > tolerans)
    return skor.clip(-1, 1)


def karsilastir(goruntu, sablon, tur, tekrar):
    dusuk_iyi = tur == "SSD"
    kendi = my_ssd if dusuk_iyi else my_ncc
    cv_yontemi = cv2.TM_SQDIFF if dusuk_iyi else cv2.TM_CCOEFF_NORMED
    cv_islem = partial(cv2.matchTemplate, goruntu, sablon, cv_yontemi)
    kendi_islem = partial(kendi, goruntu, sablon)
    kendi_islem()
    cv_islem()

    sureler = {"numpy": [], "opencv": []}
    haritalar = {}
    islemler = [("numpy", kendi_islem), ("opencv", cv_islem)]
    for i in range(tekrar):
        for ad, islem in (islemler if i % 2 == 0 else islemler[::-1]):
            baslangic = perf_counter_ns()
            haritalar[ad] = islem()
            sureler[ad].append((perf_counter_ns() - baslangic) / 1_000_000)

    skor = haritalar["numpy"]
    referans = haritalar["opencv"]
    fark = np.abs(skor - referans)
    metrikler = {
        "yontem": tur,
        "harita_boyutu_hw": list(skor.shape),
        "mutlak_fark_ortalama": float(fark.mean()),
        "mutlak_fark_en_buyuk": float(fark.max()),
        "rmse": float(np.sqrt(np.mean(fark**2))),
        "numpy_medyan_ms": float(np.median(sureler["numpy"])),
        "opencv_medyan_ms": float(np.median(sureler["opencv"])),
        "numpy_en_iyi": en_iyi(skor, dusuk_iyi),
        "opencv_en_iyi": en_iyi(referans, dusuk_iyi),
    }
    return skor, metrikler


def en_iyi(harita, dusuk_iyi):
    indis = harita.argmin() if dusuk_iyi else harita.argmax()
    y, x = np.unravel_index(indis, harita.shape)
    return {"sol_ust_xy": [int(x), int(y)], "skor": float(harita[y, x])}


def cep_puanlari(goruntu, ssd, ncc, cevap, sekil):
    sh, sw = sekil
    sonuclar = []
    for cep in cevap["cepler"]:
        x, y = cep["merkez_xy"]
        x -= sw // 2
        y -= sh // 2
        x0, x1 = max(x - 8, 0), min(x + 9, ssd.shape[1])
        y0, y1 = max(y - 8, 0), min(y + 9, ssd.shape[0])
        ssd_skoru = float(ssd[y0:y1, x0:x1].min())
        ncc_skoru = float(ncc[y0:y1, x0:x1].max())
        parlaklik = float(goruntu[y:y + sh, x:x + sw].mean())
        aci = cep.get("aci_derece", 0)
        durum = "egik" if cep["durum"] == "dolu" and aci else cep["durum"]
        sonuclar.append({
            "satir": cep["satir"], "sutun": cep["sutun"], "durum": durum,
            "aci_derece": aci, "ortalama_parlaklik": parlaklik, "ssd": ssd_skoru, "ncc": ncc_skoru,
        })
    return sonuclar


def ilk_k_karsilastir(cepler):
    k = sum(cep["durum"] == "dolu" for cep in cepler)
    rapor = {"k": k}
    for yontem in ("ssd", "ncc"):
        sirali = sorted(cepler, key=lambda cep: cep[yontem], reverse=yontem == "ncc")
        rapor[yontem] = {
            "dogru": sum(cep["durum"] == "dolu" for cep in sirali[:k]),
            "yanlis_cepler_rc": [[cep["satir"], cep["sutun"]] for cep in sirali[:k] if cep["durum"] != "dolu"],
            "kacan_cepler_rc": [[cep["satir"], cep["sutun"]] for cep in sirali[k:] if cep["durum"] == "dolu"],
        }
    return rapor


def sutun_ortalamalari(cepler):
    duz_parcalar = [cep for cep in cepler if cep["durum"] == "dolu"]
    sonuclar = []
    for sutun in sorted({cep["sutun"] for cep in duz_parcalar}):
        grup = [cep for cep in duz_parcalar if cep["sutun"] == sutun]
        ortalamalar = {k: float(np.mean([cep[k] for cep in grup])) for k in ("ortalama_parlaklik", "ssd", "ncc")}
        sonuclar.append({"sutun": sutun, "adet": len(grup), **ortalamalar})
    return sonuclar


def panel(baslik, resim, bulgu):
    h, w = resim.shape[:2]
    pano = np.full((h + 70, w, 3), 247, dtype=np.uint8)
    pano[56:56 + h] = resim
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(pano, baslik, (12, 24), font, 0.63, (31, 42, 48), 1, cv2.LINE_AA)
    cv2.putText(pano, bulgu, (12, 46), font, 0.48, (75, 82, 85), 1, cv2.LINE_AA)
    return pano


def gorsellestir(goruntu, sekil, ssd, ncc, yol):
    sh, sw = sekil
    w = goruntu.shape[1]
    sutunlar = []
    for ad, harita, dusuk_iyi in (("my_ssd", ssd, True), ("my_ncc", ncc, False)):
        sonuc = en_iyi(harita, dusuk_iyi)
        x, y = sonuc["sol_ust_xy"]
        ust = goruntu.copy()
        cv2.rectangle(ust, (x, y), (x + sw - 1, y + sh - 1), (80, 245, 55), 2)
        tercih = -harita if dusuk_iyi else harita
        parlaklik = cv2.normalize(tercih, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        isi_haritasi = cv2.applyColorMap(parlaklik, cv2.COLORMAP_VIRIDIS)
        cv2.drawMarker(isi_haritasi, (x, y), (245, 250, 255), cv2.MARKER_CROSS, 19, 2)
        alt = np.full((isi_haritasi.shape[0], w, 3), 231, dtype=np.uint8)
        alt[:, : isi_haritasi.shape[1]] = isi_haritasi
        ozet = f"Sol ust ({x}, {y}) | Skor: {sonuc['skor']:.6g}"
        sutunlar.append(np.vstack((
            panel(f"Fikstur B | {ad} en iyi eslesme", ust, ozet),
            panel("Skor haritasi", alt, "Acik renk = daha iyi eslesme"),
        )))
    kaydet(yol, np.hstack(sutunlar))


def main():
    parser = argparse.ArgumentParser(description="NumPy ile SSD ve NCC hesaplar ve OpenCV ile karşılaştırır.")
    parser.add_argument("--veri", type=Path, default=VERI)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR)
    parser.add_argument("--tekrar", type=int, default=7)
    args = parser.parse_args()
    if args.tekrar < 1:
        parser.error("--tekrar en az 1 olmalıdır.")

    cv2.setNumThreads(1)
    sablon = oku(args.veri / "sablon_parca.png")
    olcumler = []
    goruntuler = {ad: oku(args.veri / f"{ad}.png") for ad in ("fikstur_A", "fikstur_B")}
    haritalar = {}
    for ad, goruntu in goruntuler.items():
        ssd, sonuc_ssd = karsilastir(goruntu, sablon, "SSD", args.tekrar)
        ncc, sonuc_ncc = karsilastir(goruntu, sablon, "NCC", args.tekrar)
        haritalar[ad] = ssd, ncc
        olcumler.extend([{"goruntu": ad, **sonuc_ssd}, {"goruntu": ad, **sonuc_ncc}])
    goruntu_b = goruntuler["fikstur_B"]
    ssd, ncc = haritalar["fikstur_B"]
    renkli_b = oku(args.veri / "fikstur_B.png", renkli=True)
    gorsellestir(renkli_b, sablon.shape, ssd, ncc, args.cikti / "görev3_haritalar.png")

    cevap = json.loads((args.veri / "fikstur_B_dogru_cevap.json").read_text(encoding="utf-8-sig"))
    cepler = cep_puanlari(goruntu_b, ssd, ncc, cevap, sablon.shape)
    baslik = ["satir", "sutun", "durum", "aci_derece", "ortalama_parlaklik", "ssd", "ncc"]
    csv_yaz(args.cikti / "görev3_B_cep_skorlari.csv", baslik, [[cep[k] for k in baslik] for cep in cepler])

    parlak = 1.1 * goruntu_b.astype(np.float64) + 25
    deney_ssd, deney_ncc = my_ssd(parlak, sablon), my_ncc(parlak, sablon)
    rapor = {
        "opencv_surumu": cv2.__version__, "numpy_surumu": np.__version__,
        "opencv_thread": cv2.getNumThreads(), "tekrar": args.tekrar, "olcumler": olcumler,
        "fikstur_B_cep_siralamasi": ilk_k_karsilastir(cepler),
        "fikstur_B_duz_parca_sutun_ortalamalari": sutun_ortalamalari(cepler),
        "fikstur_B_affin_isik_deneyi": {
            "donusum": "I' = 1.10*I + 25 (float64, kirpma yok)",
            "ssd_harita_ortalama_mutlak_degisim": float(np.abs(deney_ssd - ssd).mean()),
            "ncc_harita_en_buyuk_mutlak_degisim": float(np.abs(deney_ncc - ncc).max()),
            "ssd_donusumden_sonra_en_iyi": en_iyi(deney_ssd, True),
            "ncc_donusumden_sonra_en_iyi": en_iyi(deney_ncc, False),
        },
    }
    json_yaz(args.cikti / "görev3_olcumler.json", rapor)
    for satir in olcumler:
        print(f"{satir['goruntu']} {satir['yontem']} | MAE {satir['mutlak_fark_ortalama']:.6g} | "
              f"NumPy {satir['numpy_medyan_ms']:.2f} ms | OpenCV {satir['opencv_medyan_ms']:.2f} ms")
    print(rapor["fikstur_B_cep_siralamasi"])


if __name__ == "__main__":
    main()
