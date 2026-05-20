import cv2
import numpy as np


class Preprocessing:
    def __init__(self, blur_kernel=(5, 5)):
        self.blur_kernel = blur_kernel

        # CLAHE com clipLimit conservador para não superamplificar ruído
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Kernel para black-hat — captura cavidades menores que este tamanho
        self.kernel_blackhat = np.ones((21, 21), np.uint8)

        # Kernels de limpeza
        self.kernel_open  = np.ones((5, 5), np.uint8)
        self.kernel_close = np.ones((9, 9), np.uint8)

    def apply(self, img):
        """
        Pré-processamento: cinza → CLAHE → blur.
        """
        gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe_img = self.clahe.apply(gray)
        blur      = cv2.GaussianBlur(clahe_img, self.blur_kernel, 0)
        return blur

    def to_hsv_mask(self, img):
        """
        Máscara gerada em duas etapas:

        A) Threshold de Otsu sobre a imagem CLAHE+blur.
           Detecta regiões globalmente escuras (buracos profundos).

        B) Black-Hat morfológico — detecta regiões escuras RELATIVAS
           à vizinhança local. Robusto a variações de iluminação.

        As duas máscaras são combinadas por AND (interseção):
        só aceita regiões que sejam escuras de forma absoluta E relativa.
        Isso elimina falsos positivos de sombras e bordas de pista.
        """

        # ── A) Threshold Otsu ────────────────────────────────────────
        _, mask_otsu = cv2.threshold(
            img, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # ── B) Black-Hat ─────────────────────────────────────────────
        black_hat = cv2.morphologyEx(
            img, cv2.MORPH_BLACKHAT, self.kernel_blackhat
        )
        # Threshold fixo calibrado para asfalto (30–50 é conservador)
        _, mask_bh = cv2.threshold(black_hat, 30, 255, cv2.THRESH_BINARY)

        # ── Interseção AND (mais restritivo que OR) ───────────────────
        mask = cv2.bitwise_and(mask_otsu, mask_bh)

        # ── Limpeza morfológica ───────────────────────────────────────
        # Remove ruído pontual pequeno
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self.kernel_open)
        # Fecha contornos fragmentados
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)

        return mask