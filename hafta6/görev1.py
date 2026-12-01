import cv2
import numpy as np

from ortak import argumanlari_al, canny_kenari, goruntuleri_kaydet, renkli_goruntu_oku


def opencv_dogrulari_bul(kenar):
    kisa_kenar = min(kenar.shape)
    standart = cv2.HoughLines(kenar, 1, np.pi / 180, max(12, round(kisa_kenar * 0.27)))
    parcalar = cv2.HoughLinesP(
        kenar,
        1,
        np.pi / 180,
        threshold=max(8, round(kisa_kenar * 0.10)),
        minLineLength=max(8, round(kisa_kenar * 0.18)),
        maxLineGap=max(4, round(kisa_kenar * 0.035)),
    )
    if standart is None:
        standart = np.empty((0, 2), dtype=np.float32)
    if parcalar is None:
        parcalar = np.empty((0, 4), dtype=np.int32)
    return standart.reshape(-1, 2), parcalar.reshape(-1, 4)


def kutupsal_dogrulari_ciz(goruntu, dogrular, renk):
    sonuc = goruntu.copy()
    uzunluk = 2 * max(goruntu.shape[:2])
    for rho, theta in dogrular:
        kosinus = np.cos(theta)
        sinus = np.sin(theta)
        x, y = rho * kosinus, rho * sinus
        bas = (round(x - uzunluk * sinus), round(y + uzunluk * kosinus))
        son = (round(x + uzunluk * sinus), round(y - uzunluk * kosinus))
        cv2.line(sonuc, bas, son, renk, 2, cv2.LINE_AA)
    return sonuc


def dogru_parcalarini_ciz(goruntu, parcalar, renk):
    sonuc = goruntu.copy()
    for x1, y1, x2, y2 in parcalar:
        cv2.line(sonuc, (int(x1), int(y1)), (int(x2), int(y2)), renk, 2, cv2.LINE_AA)
    return sonuc


def main():
    args = argumanlari_al("OpenCV ile standart ve olasılıksal Hough doğru tespiti", 1)
    goruntu = renkli_goruntu_oku(args.gorsel, "cizgi")
    kenar = canny_kenari(goruntu)
    medyan = cv2.medianBlur(kenar, 3)
    dogrular, parcalar = opencv_dogrulari_bul(medyan)
    kirmizi, turkuaz = (234, 56, 71), (0, 211, 189)
    paneller = [
        ("Orijinal görüntü", goruntu),
        ("Canny kenarları", kenar),
        ("Canny → 3×3 medyan", medyan),
        (f"HoughLines ({len(dogrular)})\nDoğrudan medyan", kutupsal_dogrulari_ciz(goruntu, dogrular, kirmizi)),
        (f"HoughLinesP ({len(parcalar)})\nDoğrudan medyan", dogru_parcalarini_ciz(goruntu, parcalar, turkuaz)),
    ]
    print(f"Doğrudan medyan sonrası HoughLines {len(dogrular)}, HoughLinesP {len(parcalar)}")

    if min(len(dogrular), len(parcalar)) < 2:
        cekirdek = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        genisletilmis = cv2.dilate(kenar, cekirdek)
        destekli_medyan = cv2.medianBlur(genisletilmis, 3)
        dogrular, parcalar = opencv_dogrulari_bul(destekli_medyan)
        paneller.extend([
            ("Genişletme → 3×3 medyan", destekli_medyan),
            (f"HoughLines ({len(dogrular)})\nGenişletilmiş kenarlar", kutupsal_dogrulari_ciz(goruntu, dogrular, kirmizi)),
            (f"HoughLinesP ({len(parcalar)})\nGenişletilmiş kenarlar", dogru_parcalarini_ciz(goruntu, parcalar, turkuaz)),
        ])
        print(f"Genişletme ve medyan sonrası HoughLines {len(dogrular)}, HoughLinesP {len(parcalar)}")

    goruntuleri_kaydet(paneller, args.cikti, sutun_sayisi=3)


if __name__ == "__main__":
    main()
