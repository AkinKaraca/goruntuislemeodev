from dataclasses import dataclass
from math import ceil
from os import name as isletim_sistemi
from pathlib import Path

import cv2
import numpy as np


CIZGI_X = 480
BANT_HIZI = 6.0
EN_UZUN_KAYIP = 8
TEPE_FILTRESI = np.ones((9, 9), dtype=np.uint8)


@dataclass(frozen=True)
class Bulgu:
    sol: int
    ust: int
    genislik: int
    yukseklik: int
    skor: float

    @property
    def x(self):
        return self.sol + self.genislik / 2

    @property
    def y(self):
        return self.ust + self.yukseklik / 2

    @property
    def kutu(self):
        return [self.sol, self.ust, self.genislik, self.yukseklik]


@dataclass
class Iz:
    kimlik: int
    ilk_x: float
    bulgu: Bulgu
    son_kare: int
    gozlem: int = 1
    gecis: dict | None = None
    sayildi: bool = False


class Sayac:
    def __init__(self, cizgi_x=CIZGI_X):
        self.cizgi_x = cizgi_x
        self.sonraki_kimlik = 1
        self.izler = []
        self.gecisler = []

    def guncelle(self, bulgular, kare):
        self.izler = [iz for iz in self.izler if kare - iz.son_kare <= EN_UZUN_KAYIP]
        adaylar = []
        for i, iz in enumerate(self.izler):
            ara = kare - iz.son_kare
            beklenen_x = iz.bulgu.x + BANT_HIZI * ara
            for j, bulgu in enumerate(bulgular):
                dx = abs(bulgu.x - beklenen_x)
                dy = abs(bulgu.y - iz.bulgu.y)
                if dx <= 12 + ara and dy <= 16:
                    adaylar.append((dx + dy, i, j))

        eslesen_izler = set()
        eslesen_bulgular = set()
        gorunen = []
        for _, i, j in sorted(adaylar):
            if i in eslesen_izler or j in eslesen_bulgular:
                continue
            iz, bulgu = self.izler[i], bulgular[j]
            self._izi_ilerlet(iz, bulgu, kare)
            eslesen_izler.add(i)
            eslesen_bulgular.add(j)
            gorunen.append(iz)

        for j, bulgu in enumerate(bulgular):
            if j in eslesen_bulgular:
                continue
            iz = Iz(self.sonraki_kimlik, bulgu.x, bulgu, kare)
            self.sonraki_kimlik += 1
            self.izler.append(iz)
            gorunen.append(iz)
        return gorunen

    def _izi_ilerlet(self, iz, bulgu, kare):
        onceki = iz.bulgu
        if iz.gecis is None and onceki.x < self.cizgi_x <= bulgu.x:
            oran = (self.cizgi_x - onceki.x) / (bulgu.x - onceki.x)
            gecis_kare = ceil(iz.son_kare + (kare - iz.son_kare) * oran)
            ortalama_y = onceki.y + (bulgu.y - onceki.y) * oran
            iz.gecis = {
                "iz": iz.kimlik,
                "kare": gecis_kare,
                "merkez_xy": [self.cizgi_x, round(ortalama_y, 2)],
                "skor": round(bulgu.skor, 6),
            }

        iz.bulgu = bulgu
        iz.son_kare = kare
        iz.gozlem += 1
        if iz.gecis and not iz.sayildi and iz.gozlem >= 3 and bulgu.x - iz.ilk_x >= 8:
            iz.sayildi = True
            self.gecisler.append(iz.gecis)


def parcayi_ara(kare, sablon, esik):
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    h, w = sablon.shape
    y0 = gri.shape[0] // 3
    y1 = gri.shape[0] - y0
    if h > y1 - y0 or w > gri.shape[1]:
        raise ValueError("Şablon, konveyör arama alanından daha büyük.")

    skorlar = cv2.matchTemplate(gri[y0:y1], sablon, cv2.TM_CCOEFF_NORMED)
    tepe = cv2.dilate(skorlar, TEPE_FILTRESI)
    yler, xler = np.nonzero((skorlar >= esik) & (skorlar == tepe))
    if not len(xler):
        return [], float(skorlar.max())

    kutular = [[int(x), int(y) + y0, w, h] for x, y in zip(xler, yler)]
    puanlar = [float(skorlar[y, x]) for x, y in zip(xler, yler)]
    indeksler = cv2.dnn.NMSBoxes(kutular, puanlar, max(0.0, esik - 1e-7), 0.3)
    bulunan = [Bulgu(*kutular[i], puanlar[i]) for i in np.asarray(indeksler).flatten()]
    return bulunan, float(skorlar.max())


def kareleri_oku(yol):
    video = cv2.VideoCapture(str(yol))
    if not video.isOpened():
        raise OSError(f"Video açılamadı: {yol}")
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError(f"Video kare hızı okunamadı: {yol}")
        i = 0
        while True:
            basarili, kare = video.read()
            if not basarili:
                break
            yield i, kare, fps
            i += 1
        if i == 0:
            raise ValueError(f"Video karesi okunamadı: {yol}")
    finally:
        video.release()


def goruntuye_ciz(kare, sayac, izler, esik):
    x = sayac.cizgi_x
    cv2.line(kare, (x, 0), (x, kare.shape[0] - 1), (45, 205, 255), 2, cv2.LINE_AA)
    cv2.rectangle(kare, (16, 14), (256, 87), (27, 27, 27), -1)
    cv2.putText(kare, f"Parca sayisi: {len(sayac.gecisler)}", (28, 47),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(kare, f"Esik {esik:.2f}   |   x = {x}", (29, 73),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 220), 1, cv2.LINE_AA)
    for iz in izler:
        bulgu = iz.bulgu
        sol, ust, w, h = bulgu.kutu
        renk = (95, 225, 110) if iz.sayildi else (255, 210, 65)
        cv2.rectangle(kare, (sol, ust), (sol + w - 1, ust + h - 1), renk, 2)
        cv2.circle(kare, (round(bulgu.x), round(bulgu.y)), 3, renk, -1, cv2.LINE_AA)
        cv2.putText(kare, f"#{iz.kimlik} {bulgu.skor:.2f}", (sol, ust - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, renk, 1, cv2.LINE_AA)


def video_yazici(yol, fps, boyut):
    if isletim_sistemi == "nt":
        yazici = cv2.VideoWriter(str(yol), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, boyut)
        if yazici.isOpened():
            return yazici
        yazici.release()

    yazici = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), fps, boyut)
    if not yazici.isOpened():
        yazici.release()
        raise OSError(f"Çıktı videosu açılamadı: {yol}")
    return yazici


def video_say(yol, sablon, esik, cikti):
    cikti = Path(cikti)
    cikti.parent.mkdir(parents=True, exist_ok=True)
    sayac = Sayac()
    yazici = None
    adet = 0
    try:
        for i, kare, fps in kareleri_oku(yol):
            if yazici is None:
                boyut = (kare.shape[1], kare.shape[0])
                if sayac.cizgi_x >= boyut[0]:
                    raise ValueError("Sayım çizgisi video karesinin dışında.")
                yazici = video_yazici(cikti, fps, boyut)
            bulgular, _ = parcayi_ara(kare, sablon, esik)
            izler = sayac.guncelle(bulgular, i)
            goruntuye_ciz(kare, sayac, izler, esik)
            yazici.write(kare)
            adet += 1
    finally:
        if yazici is not None:
            yazici.release()
    return sayac.gecisler, adet


def cevapla_karsilastir(gecisler, cevap, tolerans=6):
    gercekler = cevap["gecisler"]
    adaylar = []
    for i, tahmin in enumerate(gecisler):
        for j, gercek in enumerate(gercekler):
            fark = abs(tahmin["kare"] - gercek["kare"])
            if fark <= tolerans:
                adaylar.append((fark, i, j))

    eslesen = {}
    kullanilan = set()
    for _, i, j in sorted(adaylar):
        if i not in eslesen and j not in kullanilan:
            eslesen[i] = j
            kullanilan.add(j)

    tur_sayilari = {"hedef": 0, "square": 0, "hex": 0, "eslesmeyen": 0}
    ayrintilar = []
    for i, tahmin in enumerate(gecisler):
        gercek = gercekler[eslesen[i]] if i in eslesen else None
        tur = gercek["tur"] if gercek else "eslesmeyen"
        tur_sayilari[tur] += 1
        ayrintilar.append({**tahmin, "tur": tur, "cevap_kare": gercek["kare"] if gercek else None})

    kacan = [g["kare"] for j, g in enumerate(gercekler) if j not in kullanilan and g["tur"] == "hedef"]
    return {
        "sayim": len(gecisler),
        "beklenen_hedef": cevap["cizgiyi_gecen_hedef_parca"],
        "dogru_hedef": tur_sayilari["hedef"],
        "kacan_hedef": len(kacan),
        "yanlis_kare_pul": tur_sayilari["square"],
        "yanlis_somun": tur_sayilari["hex"],
        "eslesmeyen_sayim": tur_sayilari["eslesmeyen"],
        "kacan_hedef_kareleri": kacan,
        "eslestirme_toleransi_kare": tolerans,
        "gecisler": ayrintilar,
    }
