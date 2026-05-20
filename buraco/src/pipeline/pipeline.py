import cv2
from .preprocessing import Preprocessing
from .detection import Detection
from .classification import Classification
from .heatmap import Heatmap


class PotholePipeline:
    def __init__(self, img_shape):
        self.pre = Preprocessing()
        self.det = Detection()
        self.cls = Classification(img_shape)
        self.heatmap = Heatmap(img_shape)
        self.heatmap_counter = 0
        self.img_shape = img_shape

    def _suprimir_contidos(self, results):
        if not results:
            return results
        results_sorted = sorted(results, key=lambda r: r[2] * r[3], reverse=True)
        mantidos = []
        for (x1, y1, w1, h1, sev1) in results_sorted:
            suprimido = False
            cx1 = x1 + w1 // 2
            cy1 = y1 + h1 // 2
            for (x2, y2, w2, h2, sev2) in mantidos:
                ix1 = max(x1, x2); iy1 = max(y1, y2)
                ix2 = min(x1+w1, x2+w2); iy2 = min(y1+h1, y2+h2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                area_intersec = (ix2-ix1)*(iy2-iy1)
                area_menor    = w1*h1
                if area_menor > 0 and (area_intersec/area_menor) > 0.75 \
                   and x2 <= cx1 <= x2+w2 and y2 <= cy1 <= y2+h2:
                    suprimido = True
                    break
            if not suprimido:
                mantidos.append((x1, y1, w1, h1, sev1))
        return mantidos

    def _merge_boxes_proximas(self, results, limiar_iou=0.15):
        if not results:
            return results

        def iou(a, b):
            ax1,ay1,aw,ah,_ = a; bx1,by1,bw,bh,_ = b
            ix1=max(ax1,bx1); iy1=max(ay1,by1)
            ix2=min(ax1+aw,bx1+bw); iy2=min(ay1+ah,by1+bh)
            if ix2<=ix1 or iy2<=iy1: return 0.0
            inter=(ix2-ix1)*(iy2-iy1)
            union=aw*ah+bw*bh-inter
            return inter/union if union>0 else 0.0

        def fundir(a, b):
            ax1,ay1,aw,ah,sa = a; bx1,by1,bw,bh,sb = b
            nx1=min(ax1,bx1); ny1=min(ay1,by1)
            nx2=max(ax1+aw,bx1+bw); ny2=max(ay1+ah,by1+bh)
            return (nx1,ny1,nx2-nx1,ny2-ny1, sa if aw*ah>=bw*bh else sb)

        boxes = list(results)
        houve = True
        while houve:
            houve = False
            novos = []; usado = [False]*len(boxes)
            for i in range(len(boxes)):
                if usado[i]: continue
                atual = boxes[i]
                for j in range(i+1, len(boxes)):
                    if usado[j]: continue
                    if iou(atual, boxes[j]) > limiar_iou:
                        atual = fundir(atual, boxes[j])
                        usado[j] = True; houve = True
                novos.append(atual); usado[i] = True
            boxes = novos
        return boxes

    def process(self, img):
        processed = self.pre.apply(img)
        mask      = self.pre.to_hsv_mask(processed)
        clean     = self.det.clean(mask)
        contours  = self.det.contours(clean)

        # Dimensões originais — usadas para classificar área relativa
        orig_h, orig_w = img.shape[:2]
        area_frame = orig_h * orig_w

        results  = []
        min_area = self.cls.img_area * 0.001

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if (w * h) / area_frame > 0.60:
                continue
            severity = self.cls.classify(area)
            results.append((x, y, w, h, severity))

        results = self._merge_boxes_proximas(results, limiar_iou=0.15)
        results = self._suprimir_contidos(results)

        # ✅ Normaliza as coordenadas para o espaço de exibição (0.0–1.0)
        # Assim a UI pode escalar para qualquer resolução de forma consistente
        results_norm = []
        for (x, y, w, h, sev) in results:
            results_norm.append((
                x / orig_w,
                y / orig_h,
                w / orig_w,
                h / orig_h,
                sev
            ))

        heatmap_img = None
        self.heatmap_counter += 1
        if self.heatmap_counter >= 10:
            self.heatmap.update(contours)
            heatmap_img = self.heatmap.get_colormap()
            self.heatmap_counter = 0

        # Retorna coordenadas normalizadas (sem escala — UI cuida disso)
        return results_norm, heatmap_img
        heatmap_img = None
        
        self.heatmap.update(contours)
        heatmap_img = self.heatmap.get_colormap()
        
        return results, heatmap_img
