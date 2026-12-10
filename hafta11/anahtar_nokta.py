import argparse
from pathlib import Path

import cv2
import numpy as np

from ortak import ORNEK, SONUCLAR, gri_oku, kaydet


def anahtar_noktalari_kaydet(gri, noktalar, tanimlayicilar, cikti, renk, boyut_carpani):
    isaretler = [
        cv2.KeyPoint(nokta.pt[0], nokta.pt[1], nokta.size * boyut_carpani, nokta.angle)
        for nokta in noktalar
    ]
    goruntu = cv2.drawKeypoints(
        gri, isaretler, None, color=renk, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    kaydet(cikti, goruntu)
    np.savez_compressed(
        cikti.with_suffix(".npz"),
        ozellikler=tanimlayicilar,
        konumlar=np.array([nokta.pt for nokta in noktalar], dtype=np.float32).reshape(-1, 2),
        boyutlar=np.array([nokta.size for nokta in noktalar], dtype=np.float32),
        acilar=np.array([nokta.angle for nokta in noktalar], dtype=np.float32),
        tepkiler=np.array([nokta.response for nokta in noktalar], dtype=np.float32),
    )


def gorevi_calistir(ad, dosya_adi, cikar, renk, boyut_carpani=1.0):
    parser = argparse.ArgumentParser(description=f"{ad} özniteliklerini çıkarır ve anahtar noktaları çizer.")
    parser.add_argument("gorsel", type=Path, nargs="?", default=ORNEK)
    parser.add_argument("--cikti", type=Path, default=SONUCLAR / dosya_adi)
    args = parser.parse_args()

    gri = gri_oku(args.gorsel)
    noktalar, tanimlayicilar = cikar(gri)
    anahtar_noktalari_kaydet(gri, noktalar, tanimlayicilar, args.cikti, renk, boyut_carpani)
    print(f"{ad} anahtar nokta sayısı {len(noktalar)}, tanımlayıcı biçimi {tanimlayicilar.shape}")
