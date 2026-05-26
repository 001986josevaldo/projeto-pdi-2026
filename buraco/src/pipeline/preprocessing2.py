import cv2
import numpy as np


class Preprocessing:

    def __init__(
        self,
        limiar_v=40,
        tamanho_kernel_v=4,
        limiar_s=40,
        tamanho_kernel_s=15,
        limiar_area_minima=500,
    ):
        self.limiar_v           = limiar_v
        self.limiar_s           = limiar_s
        self.limiar_area_minima = limiar_area_minima

        self.kernel_agrupar_v   = np.ones((tamanho_kernel_v, tamanho_kernel_v), np.uint8)
        self.kernel_agrupar_s   = np.ones((tamanho_kernel_s, tamanho_kernel_s), np.uint8)
        self.kernel_engrossar   = np.ones((3, 3), np.uint8)
        self.kernel_suave       = np.ones((3, 3), np.uint8)

    # ── Helpers ──────────────────────────────────────────────────

    def _canny_preenche(self, mask, destino_like):
        """Canny → dilata → encontra contornos → preenche por área mínima."""
        bordas      = cv2.Canny(mask, 50, 150)
        bordas_dil  = cv2.dilate(bordas, self.kernel_engrossar, iterations=1)
        contornos, _ = cv2.findContours(
            bordas_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        mascara_filtrada = np.zeros_like(destino_like)
        for cnt in contornos:
            if cv2.contourArea(cnt) > self.limiar_area_minima:
                cv2.drawContours(
                    mascara_filtrada, [cnt], -1, 255, thickness=cv2.FILLED
                )
        return mascara_filtrada

    # ── Interface pública ─────────────────────────────────────────

    def mask(self, img_bgr):
        """
        Retorna máscara binária combinando canal V (brilho) e canal S (saturação).

        Fluxo:
          BGR → HSV → separa H, S, V
          Canal V: threshold inverso → fechamento → Canny + preenchimento
          Canal S: threshold direto  → fechamento → Canny + preenchimento
          Resultado: AND(mascara_v, mascara_s) + dilatação suave
        """
        # 1. BGR → HSV
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(img_hsv)

        # ── Canal V ──────────────────────────────────────────────
        # Pixels com brilho ABAIXO do limiar → BRANCO (regiões escuras = buracos)
        _, mask_v = cv2.threshold(
            v, self.limiar_v, 255, cv2.THRESH_BINARY_INV
        )
        mask_v_agrupada   = cv2.morphologyEx(
            mask_v, cv2.MORPH_CLOSE, self.kernel_agrupar_v
        )
        mascara_filtrada_v = self._canny_preenche(mask_v_agrupada, v)

        # ── Canal S ──────────────────────────────────────────────
        # Pixels com saturação ACIMA do limiar → BRANCO
        _, mask_s = cv2.threshold(
            s, self.limiar_s, 255, cv2.THRESH_BINARY
        )
        mask_s_agrupada   = cv2.morphologyEx(
            mask_s, cv2.MORPH_CLOSE, self.kernel_agrupar_s
        )
        mascara_filtrada_s = self._canny_preenche(mask_s_agrupada, v)

        # ── Combinação AND ────────────────────────────────────────
        mascara_final = cv2.bitwise_and(mascara_filtrada_s, mascara_filtrada_v)

        # Dilatação suave final para fechar bordas
        mascara_final = cv2.dilate(
            mascara_final, self.kernel_suave, iterations=1
        )

        return mascara_final