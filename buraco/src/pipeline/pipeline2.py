import cv2
import numpy as np
from ultralytics import YOLO

# Os submódulos Preprocessing e Detection não são mais necessários!
from .classification import Classification
from .heatmap import Heatmap

class PotholePipeline:
    """
    Classe principal que orquestra o pipeline de detecção de buracos na pista.
    Agora atualizada para utilizar o modelo YOLOv8 para detecção robusta.
    """
    def __init__(self, img_shape, model_path="/home/josevaldo/Documentos/projeto-integrador/buracos/runs/detect/train3/weights/best.pt"):
        # 1. Inicializa o modelo YOLOv8 carregando os melhores pesos do treino
        print(f"🔄 Carregando modelo YOLOv8 a partir de: {model_path}")
        self.model = YOLO(model_path)
        
        # 2. Mantém os módulos de classificação e heatmap originais
        self.cls = Classification(img_shape)
        self.heatmap = Heatmap(img_shape)
        
        self.heatmap_counter = 0
        self.img_shape = img_shape

    def _suprimir_contidos(self, results):
        """Remove caixas delimitadoras menores contidas dentro de caixas maiores."""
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
                ix2 = min(x1 + w1, x2 + w2); iy2 = min(y1 + h1, y2 + h2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                area_intersec = (ix2 - ix1) * (iy2 - iy1)
                area_menor = w1 * h1
                if area_menor > 0 and (area_intersec / area_menor) > 0.75 \
                and x2 <= cx1 <= x2 + w2 and y2 <= cy1 <= y2 + h2:
                    suprimido = True
                    break
            if not suprimido:
                mantidos.append((x1, y1, w1, h1, sev1))
        return mantidos

    def _merge_boxes_proximas(self, results, limiar_iou=0.15):
        """Agrupa e funde caixas que possuem sobreposição significativa (IoU)."""
        if not results:
            return results

        def iou(a, b):
            ax1, ay1, aw, ah, _ = a
            bx1, by1, bw, bh, _ = b
            ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
            ix2 = min(ax1 + aw, bx1 + bw); iy2 = min(ay1 + ah, by1 + bh)
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = aw * ah + bw * bh - inter
            return inter / union if union > 0 else 0.0

        def fundir(a, b):
            ax1, ay1, aw, ah, sa = a
            bx1, by1, bw, bh, sb = b
            nx1 = min(ax1, bx1); ny1 = min(ay1, by1)
            nx2 = max(ax1 + aw, bx1 + bw); ny2 = max(ay1 + ah, by1 + bh)
            area_a = aw * ah; area_b = bw * bh
            score = sa if area_a >= area_b else sb
            return (nx1, ny1, nx2 - nx1, ny2 - ny1, score)

        boxes = list(results)
        changed = True
        while changed:
            changed = False
            new_boxes = []
            used = [False] * len(boxes)
            for i in range(len(boxes)):
                if used[i]:
                    continue
                a = boxes[i]
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                    b = boxes[j]
                    if iou(a, b) > limiar_iou:
                        a = fundir(a, b)
                        used[j] = True
                        changed = True
                used[i] = True
                new_boxes.append(a)
            boxes = new_boxes
        return boxes

    def process(self, img):
        """
        Método principal adaptado: Recebe o frame, roda a inferência do YOLOv8
        e repassa os dados adaptados para os componentes remanescentes (Classificação e Heatmap).
        """
        orig_h, orig_w = img.shape[:2]
        area_frame = orig_h * orig_w

        # 1. Executa a predição do YOLOv8 no frame atual (verbose=False evita poluir o terminal)
        yolo_results = self.model(img, verbose=False)[0]

        results = []
        pseudo_contornos = []

        # 2. Varre as caixas detectadas pelo YOLO
        for box in yolo_results.boxes:
            # Extrai coordenadas absolutas de pixel (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            w = x2 - x1
            h = y2 - y1
            x, y = x1, y1

            # Mantém seu filtro de segurança original contra anomalias gigantes
            if (w * h) / area_frame > 0.35:
                continue

            # 3. Classificação: Como não temos mais a área do contorno exato, calculamos 
            # a área da Bounding Box (w * h) e passamos para o seu classificador de severidade.
            area_box = w * h
            severity = self.cls.classify(area_box)
            results.append((x, y, w, h, severity))

            # 💡 TRUQUE DO HEATMAP: O seu Heatmap original espera uma lista de CONTORNOS do OpenCV.
            # Para não quebrar o Heatmap, nós criamos um "pseudo-contorno" retangular 
            # usando os 4 cantos da Bounding Box do YOLO. O Heatmap aceita perfeitamente!
            cnt = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]], dtype=np.int32)
            pseudo_contornos.append(cnt)

        # 4. Pós-processamento Geométrico (Opcional, mas mantido para respeitar suas regras de negócio)
        # Nota: O YOLO já possui NMS interno, mas o seu merge ajuda a agrupar caixas muito coladas.
        results = self._merge_boxes_proximas(results, limiar_iou=0.15)
        results = self._suprimir_contidos(results)

        # 5. Normalização: Converte as coordenadas de Pixels para valores Relativos (0.0 a 1.0)
        results_normalized = [
            (x / orig_w, y / orig_h, w / orig_w, h / orig_h, sev)
            for (x, y, w, h, sev) in results
        ]

        # 6. Atualização do Mapa de Calor usando os pseudo-contornos gerados
        heatmap_img = None
        self.heatmap_counter += 1
        if self.heatmap_counter >= 1:
            self.heatmap.update(pseudo_contornos)
            heatmap_img = self.heatmap.get_colormap()
            self.heatmap_counter = 0 

        return results_normalized, heatmap_img 