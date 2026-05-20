import cv2
import numpy as np


class Preprocessing:
    def __init__(self, blur_kernel=(5, 5)):
        self.blur_kernel = blur_kernel

        # CLAHE conservador para nao superamplificar ruido
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Kernel black-hat -- captura cavidades menores que 21x21 px
        self.kernel_blackhat = np.ones((21, 21), np.uint8)

        # Kernels de limpeza morfologica
        self.kernel_open  = np.ones((5, 5), np.uint8)
        self.kernel_close = np.ones((9, 9), np.uint8)

    def apply(self, img):
        """
        Pre-processamento: BGR -> cinza -> CLAHE -> blur gaussiano.
        """
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        clahe_img = self.clahe.apply(gray)
        blur      = cv2.GaussianBlur(clahe_img, self.blur_kernel, 0)
        return blur

    def to_hsv_mask(self, img):
        """
        Mascara binaria combinando Otsu + Black-Hat por AND (intersecao).

        A) Threshold Otsu (global) -- detecta regioes absolutamente escuras.
        B) Black-Hat morfologico com threshold dinamico (media + 1.5*std)
           -- detecta regioes escuras relativas a vizinhanca local.

        AND garante que so regioes validadas pelos dois criterios sao aceitas,
        eliminando sombras e variacoes de textura do asfalto.
        Aplica MORPH_CLOSE para fechar furos internos e evitar
        contornos filhos dentro de buracos maiores.
        """

        # -- A) Threshold Otsu ----------------------------------------
        _, mask_otsu = cv2.threshold(
            img, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # -- B) Black-Hat com threshold dinamico ----------------------
        black_hat = cv2.morphologyEx(
            img, cv2.MORPH_BLACKHAT, self.kernel_blackhat
        )
        thresh_bh = float(black_hat.mean()) + 1.5 * float(black_hat.std())
        thresh_bh = max(thresh_bh, 15.0)
        thresh_bh = min(thresh_bh, 80.0)
        _, mask_bh = cv2.threshold(
            black_hat, thresh_bh, 255, cv2.THRESH_BINARY
        )

        # -- Intersecao AND -------------------------------------------
        mask = cv2.bitwise_and(mask_otsu, mask_bh)

        # -- Limpeza morfologica --------------------------------------
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self.kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)

        return mask