import cv2
import numpy as np


class Detection:
    def __init__(self):
        self.kernel_close  = np.ones((7, 7),  np.uint8)
        # Dilatação pequena — apenas une fragmentos imediatamente adjacentes
        self.kernel_dilate = np.ones((9, 9),  np.uint8)

    def clean(self, mask):
        """
        Limpeza conservadora: fecha buracos internos e dilata levemente
        para unir apenas fragmentos muito próximos.
        """
        fechado  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)
        dilatado = cv2.dilate(fechado, self.kernel_dilate, iterations=1)
        return cv2.morphologyEx(dilatado, cv2.MORPH_CLOSE, self.kernel_close)

    def contours(self, mask):
        """
        Extrai apenas contornos raiz (externos) via hierarquia RETR_CCOMP.
        """
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is None or len(contours) == 0:
            return []

        externos = [
            cnt for i, cnt in enumerate(contours)
            if hierarchy[0][i][3] == -1
        ]

        return externos