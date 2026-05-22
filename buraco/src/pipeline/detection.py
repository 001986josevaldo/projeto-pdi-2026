import cv2
import numpy as np

class Detection:
    def __init__(self):
        self.kernel_close = np.ones((7, 7), np.uint8)
        self.kernel_dilate = np.ones((7, 7), np.uint8)
        self.kernel_open = np.ones((3, 3), np.uint8)

    def edges(self, img):
        return cv2.Canny(img, 50, 150)

    def clean(self, mask):
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel_close)
        dilatado = cv2.dilate(closed, self.kernel_dilate, iterations=1)
        return cv2.morphologyEx(dilatado, cv2.MORPH_CLOSE, self.kernel_close)

    def contours(self, mask):
        raw_contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(raw_contours) == 0:
            return []

        externos = [cnt for i, cnt in enumerate(raw_contours) if hierarchy[0][i][3] == -1]
        if not externos:
            return []

        externos = sorted(externos, key=cv2.contourArea, reverse=True)
        accepted = []
        accepted_rects = []

        for cnt in externos:
            area = cv2.contourArea(cnt)
            if area <= 0:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            inside = any(rx <= cx <= rx2 and ry <= cy <= ry2 for (rx, ry, rx2, ry2) in accepted_rects)
            if inside:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            accepted.append(cnt)
            accepted_rects.append((x, y, x + w, y + h))

        return accepted