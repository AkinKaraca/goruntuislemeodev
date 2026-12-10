import cv2
import numpy as np

from anahtar_nokta import gorevi_calistir


def orb_cikart(gri):
    orb = cv2.ORB_create(nfeatures=350)
    if min(gri.shape) <= 2 * orb.getEdgeThreshold():
        noktalar, tanimlayicilar = (), None
    else:
        noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)
    if tanimlayicilar is None:
        tanimlayicilar = np.empty((0, orb.descriptorSize()), dtype=np.uint8)
    return noktalar, tanimlayicilar


if __name__ == "__main__":
    gorevi_calistir("ORB", "görev5.png", orb_cikart, (85, 245, 90), boyut_carpani=0.3)
