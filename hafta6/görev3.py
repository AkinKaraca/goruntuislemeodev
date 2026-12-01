import cv2
import numpy as np

from görev4 import cemberleri_ciz
from ortak import argumanlari_al, canny_kenari, goruntuleri_kaydet, renkli_goruntu_oku


def opencv_cemberleri(kenar, min_yaricap, max_yaricap, esik):
    cemberler = cv2.HoughCircles(
        kenar, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(10, min_yaricap * 1.6),
        param1=100, param2=esik, minRadius=min_yaricap, maxRadius=max_yaricap,
    )
    if cemberler is None:
        return []
    return [(int(x), int(y), int(r), 0.0) for x, y, r in np.rint(cemberler[0])]


def main():
    args = argumanlari_al("Canny ve medyan sonrası OpenCV HoughCircles", 3, esik=17, yaricap=True)
    goruntu = renkli_goruntu_oku(args.gorsel, "cember")
    canny = canny_kenari(goruntu)
    medyan = cv2.medianBlur(canny, 3)
    cemberler = opencv_cemberleri(medyan, args.min_yaricap, args.max_yaricap, args.esik)
    renk = (255, 73, 118)

    print(f"Canny kenar pikselleri {np.count_nonzero(canny)}")
    print(f"Doğrudan medyandan sonra {np.count_nonzero(medyan)} piksel ve {len(cemberler)} çember")
    for x, y, yaricap, _ in cemberler:
        print(f"Merkez ({x}, {y}) | Yarıçap {yaricap}")

    paneller = [
        ("Orijinal RGB", goruntu),
        ("Canny kenarları", canny),
        ("Doğrudan 3×3 medyan", medyan),
        (f"Doğrudan HoughCircles · {len(cemberler)} çember", cemberleri_ciz(goruntu, cemberler, renk)),
    ]
    if not cemberler:
        cekirdek = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        kalin_medyan = cv2.medianBlur(cv2.dilate(canny, cekirdek), 3)
        kalin_cemberler = opencv_cemberleri(kalin_medyan, args.min_yaricap, args.max_yaricap, args.esik)
        print(f"Kalınlaştırma ve medyandan sonra {len(kalin_cemberler)} çember")
        for x, y, yaricap, _ in kalin_cemberler:
            print(f"Merkez ({x}, {y}) | Yarıçap {yaricap}")
        paneller.extend([
            ("Kenar kalınlaştırma ve medyan", kalin_medyan),
            (f"Kalınlaştırılmış girdi · {len(kalin_cemberler)} çember", cemberleri_ciz(goruntu, kalin_cemberler, renk)),
        ])

    goruntuleri_kaydet(paneller, args.cikti, sutun_sayisi=2 if cemberler else 3)


if __name__ == "__main__":
    main()
