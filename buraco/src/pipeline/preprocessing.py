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
    def apply(self, img):
        """
        Pré-processamento para Canny:
        - Converte para escala de cinza
        - Blur gaussiano para reduzir ruído de alta frequência
        """
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        blur = cv2.GaussianBlur(gray, self.blur_kernel, 0)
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
        Gera máscara binária de regiões escuras (asfalto degradado/buracos).

        Usa limiar de Otsu com teto máximo (110) para não confundir sombras
        com buracos reais.

        IMPORTANTE — prevenção de buracos dentro de buracos:
        Aplica MORPH_CLOSE com kernel grande (11x11) para fechar os furos
        internos da máscara ANTES de chegar na detecção de contornos.
        Sem isso, regiões claras dentro de um buraco geram contornos
        "filhos" que parecem buracos menores separados.
        """
        if len(img.shape) == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Limiar automático por Otsu, com teto máximo para regiões escuras
        otsu_thresh, _ = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        thr = min(otsu_thresh, 110)

        # Máscara binária invertida: escuro (buraco) → branco (255)
        _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)

        # Fecha furos internos da máscara com kernel grande
        # Sem isso, texturas claras dentro do buraco criam sub-contornos
        kernel_fill = np.ones((11, 11), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_fill)

        return mask