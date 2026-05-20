import cv2
import numpy as np


class Heatmap:
    def __init__(self, shape):
        self.map = np.zeros((240, 320), dtype=np.float32)
        # Fator de decaimento por frame — 0.95 = memória de ~20 frames
        self.decay = 0.95
        # Peso de cada novo contorno adicionado
        self.increment = 40.0

    def update(self, contours):
        """
        Aplica decaimento exponencial antes de adicionar novos contornos.
        Isso evita acúmulo infinito e mantém o heatmap relevante ao momento atual.
        """
        # Decaimento — "esfria" regiões antigas
        self.map = (self.map * self.decay).astype(np.float32)

        for cnt in contours:
            scaled = cnt.copy().astype(np.float32)
            scaled[:, :, 0] = scaled[:, :, 0] * 320.0 / 640.0
            scaled[:, :, 1] = scaled[:, :, 1] * 240.0 / 480.0
            scaled = scaled.astype(np.int32)

            cv2.drawContours(
                self.map.astype(np.uint8),  # apenas para desenho
                [scaled], -1, self.increment, -1
            )

            # Desenha diretamente no float map para acumular corretamente
            mask_tmp = np.zeros((240, 320), dtype=np.uint8)
            cv2.drawContours(mask_tmp, [scaled], -1, 1, -1)
            self.map += mask_tmp.astype(np.float32) * self.increment

        # Clipa para evitar overflow
        np.clip(self.map, 0, 255, out=self.map)

    def get_colormap(self):
        """Normaliza e aplica colormap JET."""
        normalized = cv2.normalize(
            self.map, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)