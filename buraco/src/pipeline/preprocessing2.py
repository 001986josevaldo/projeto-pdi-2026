
import cv2
import numpy as np


class Preprocessing:

    def mask(self, img):
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1 — Otsu puro (sem pré-processamento) ──
        _, mask_otsu = cv2.threshold(
            img_gray, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # ============================================================
        #  2 - AGRUPAR REGIÕES BRANCAS
        # ============================================================

        # Kernel elíptico
        kernel_group = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (1, 1)
        )

        # ------------------------------------------------------------
        # FECHAMENTO MORFOLÓGICO
        # Junta regiões próximas
        # ------------------------------------------------------------
        mask_grouped = cv2.morphologyEx(
            mask_otsu,
            cv2.MORPH_CLOSE,
            kernel_group,
            iterations=1
        )

        # ------------------------------------------------------------
        # DILATAÇÃO
        # Expande regiões brancas
        # ------------------------------------------------------------
        mask_grouped = cv2.dilate(
            mask_grouped,
            kernel_group,
            iterations=1
        )

        # ------------------------------------------------------------
        # REMOÇÃO DE PEQUENOS COMPONENTES
        # ------------------------------------------------------------
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_grouped,
            connectivity=8
        )

        clean = np.zeros_like(mask_grouped)

        min_area = 1000

        for i in range(1, num_labels):

            area = stats[i, cv2.CC_STAT_AREA]

            if area > min_area:

                clean[labels == i] = 255
    
        # ──  3 — Contorno + preenchimento sólido branco ──

        # 1) Encontra contornos externos da máscara limpa
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 2) Preenche cada contorno com branco sólido
        mask_filled = np.zeros_like(clean)

        cv2.drawContours(mask_filled, contours, -1, 255, thickness=cv2.FILLED)  # ← linha faltando
        
        return mask_filled
      
