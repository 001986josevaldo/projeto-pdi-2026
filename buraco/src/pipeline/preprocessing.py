import cv2
import numpy as np


class Preprocessing:

    def __init__(self):

        # -------------------------------------------------
        # CLAHE
        # -------------------------------------------------
        self.clahe = cv2.createCLAHE(
            clipLimit=1.5,
            tileGridSize=(8, 8)
        )

        # -------------------------------------------------
        # KERNEL BLACKHAT
        # -------------------------------------------------
        self.kernel_blackhat = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (25, 25)
        )

        # -------------------------------------------------
        # KERNELS MORFOLOGICOS
        # -------------------------------------------------
        self.kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

        self.kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (7, 7)
        )

    def apply(self, img):

        # -------------------------------------------------
        # BGR -> GRAY
        # -------------------------------------------------
        if len(img.shape) == 3:
            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )
        else:
            gray = img.copy()

        # -------------------------------------------------
        # REDUCAO DE RUIDO
        # -------------------------------------------------
        denoise = cv2.fastNlMeansDenoising(
            gray,
            None,
            10,
            7,
            21
        )

        # -------------------------------------------------
        # CLAHE
        # -------------------------------------------------
        clahe = self.clahe.apply(denoise)

        # -------------------------------------------------
        # BILATERAL
        # PRESERVA BORDAS
        # -------------------------------------------------
        bilateral = cv2.bilateralFilter(
            clahe,
            9,
            75,
            75
        )

        return bilateral

    def to_hsv_mask(self, img):

        # -------------------------------------------------
        # BLACKHAT
        # DESTACA CAVIDADES ESCURAS
        # -------------------------------------------------
        black_hat = cv2.morphologyEx(
            img,
            cv2.MORPH_BLACKHAT,
            self.kernel_blackhat
        )

        # -------------------------------------------------
        # OTSU
        # -------------------------------------------------
        _, otsu = cv2.threshold(
            img,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # -------------------------------------------------
        # THRESHOLD BLACKHAT
        # -------------------------------------------------
        _, bh_mask = cv2.threshold(
            black_hat,
            20,
            255,
            cv2.THRESH_BINARY
        )

        # -------------------------------------------------
        # INTERSECAO
        # -------------------------------------------------
        mask = cv2.bitwise_and(
            otsu,
            bh_mask
        )

        # -------------------------------------------------
        # MORPH OPEN
        # REMOVE RUIDO
        # -------------------------------------------------
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel_open
        )

        # -------------------------------------------------
        # MORPH CLOSE
        # FECHA BURACOS INTERNOS
        # -------------------------------------------------
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel_close
        )

        # -------------------------------------------------
        # CANNY
        # MELHORA BORDAS
        # -------------------------------------------------
        edges = cv2.Canny(
            img,
            60,
            180
        )

        # -------------------------------------------------
        # DILATA BORDAS
        # -------------------------------------------------
        edges = cv2.dilate(
            edges,
            np.ones((3, 3), np.uint8),
            iterations=1
        )

        # -------------------------------------------------
        # COMBINA BORDAS
        # -------------------------------------------------
        mask = cv2.bitwise_or(
            mask,
            edges
        )

        # -------------------------------------------------
        # FECHAMENTO FINAL
        # -------------------------------------------------
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), np.uint8)
        )

        return mask


    #mask = cv2.bitwise_not(mask)