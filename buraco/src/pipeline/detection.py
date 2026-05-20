import cv2
import numpy as np


class Detection:
    def __init__(self):
        # Kernel de fechamento -- conecta bordas proximas
        self.kernel_close  = np.ones((7, 7), np.uint8)
        # Kernel de dilatacao -- une fragmentos imediatamente adjacentes
        self.kernel_dilate = np.ones((9, 9), np.uint8)
        # Kernel de abertura -- remove ruido pontual
        self.kernel_open   = np.ones((3, 3), np.uint8)

    def edges(self, img):
        """
        Deteccao de bordas pelo algoritmo de Canny.
        Limiares 50/150 (razao 1:3).
        Entrada: imagem cinza suavizada (saida de Preprocessing.apply).
        """
        return cv2.Canny(img, 50, 150)

    def clean(self, mask):
        """
        Limpeza morfologica conservadora:
        1) Abertura: remove ruido pontual pequeno.
        2) Fechamento: conecta bordas fragmentadas.
        3) Dilatacao leve: une fragmentos adjacentes do mesmo buraco.
        4) Fechamento final: suaviza bordas apos dilatacao.
        """
        opened   = cv2.morphologyEx(mask,    cv2.MORPH_OPEN,  self.kernel_open)
        closed   = cv2.morphologyEx(opened,  cv2.MORPH_CLOSE, self.kernel_close)
        dilatado = cv2.dilate(closed, self.kernel_dilate, iterations=1)
        return cv2.morphologyEx(dilatado, cv2.MORPH_CLOSE, self.kernel_close)

    def contours(self, mask):
        """
        Extrai contornos externos e remove contornos aninhados.

        Processo:
        1) Extrai contornos com RETR_CCOMP para ter hierarquia.
        2) Filtra apenas contornos raiz (pai == -1), descartando filhos.
        3) Ordena do maior para o menor por area.
        4) Para cada contorno, verifica se o centroide esta dentro
           do bounding box de um contorno maior ja aceito.
           - Se estiver -> buraco dentro de buraco -> descarta.
           - Se nao estiver -> aceita.
        """
        raw_contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is None or len(raw_contours) == 0:
            return []

        # Filtra apenas contornos raiz (externos de verdade)
        externos = [
            cnt for i, cnt in enumerate(raw_contours)
            if hierarchy[0][i][3] == -1
        ]

        if not externos:
            return []

        # Ordena do maior para o menor por area
        externos = sorted(externos, key=cv2.contourArea, reverse=True)

        accepted       = []
        accepted_rects = []

        for cnt in externos:
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # Verifica se o centroide cai dentro de algum bbox ja aceito
            inside = any(
                rx <= cx <= rx2 and ry <= cy <= ry2
                for (rx, ry, rx2, ry2) in accepted_rects
            )

            if inside:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            accepted.append(cnt)
            accepted_rects.append((x, y, x + w, y + h))

        return accepted