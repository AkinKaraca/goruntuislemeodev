import cv2
import numpy as np

from anahtar_nokta import gorevi_calistir


def sift_cikart(gri):
    sift = cv2.SIFT_create(nfeatures=350)
    noktalar, tanimlayicilar = sift.detectAndCompute(gri, None)
    if tanimlayicilar is None:
        tanimlayicilar = np.empty((0, sift.descriptorSize()), dtype=np.float32)
    return noktalar, tanimlayicilar


if __name__ == "__main__":
    gorevi_calistir("SIFT", "görev4.png", sift_cikart, (50, 225, 255))
