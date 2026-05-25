import cv2

# Importação dos submódulos locais do projeto
# from .preprocessing import Preprocessing
from .preprocessing2 import Preprocessing
from .detection import Detection
from .classification import Classification
from .heatmap import Heatmap

class PotholePipeline:
    """
    Classe principal que orquestra o pipeline de detecção de buracos na pista.
    Coordena o pré-processamento, detecção, filtragem, classificação e geração de heatmap.
    """
    def __init__(self, img_shape):
        # Inicializa os módulos componentes do pipeline
        self.pre = Preprocessing()
        self.det = Detection()
        self.cls = Classification(img_shape)
        self.heatmap = Heatmap(img_shape)
        
        # Contador para controlar a frequência de atualização do heatmap (atualmente roda a cada frame)
        self.heatmap_counter = 0
        self.img_shape = img_shape

    def _suprimir_contidos(self, results):
        """
        Remove caixas delimitadoras (bounding boxes) menores que estão "presas" 
        ou contidas dentro de caixas maiores, eliminando redundâncias.
        """
        if not results:
            return results
            
        # Ordena os resultados pela área da caixa (Largura * Altura) de forma decrescente (maiores primeiro)
        results_sorted = sorted(results, key=lambda r: r[2] * r[3], reverse=True)
        mantidos = []
        
        for (x1, y1, w1, h1, sev1) in results_sorted:
            suprimido = False
            # Calcula o centro da caixa atual (potencialmente menor)
            cx1 = x1 + w1 // 2
            cy1 = y1 + h1 // 2
            
            # Compara com as caixas maiores que já decidimos manter
            for (x2, y2, w2, h2, sev2) in mantidos:
                # Calcula as coordenadas do retângulo de interseção entre as duas caixas
                ix1 = max(x1, x2); iy1 = max(y1, y2)
                ix2 = min(x1 + w1, x2 + w2); iy2 = min(y1 + h1, y2 + h2)
                
                # Se não houver interseção real, pula para a próxima
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                    
                # Calcula a área da interseção e a área da caixa atual (menor)
                area_intersec = (ix2 - ix1) * (iy2 - iy1)
                area_menor = w1 * h1
                
                # Critério de Supressão: Se mais de 75% da caixa menor estiver sobreposta à maior
                # E o centro da caixa menor estiver dentro dos limites da maior, ela é suprimida.
                if area_menor > 0 and (area_intersec / area_menor) > 0.75 \
                   and x2 <= cx1 <= x2 + w2 and y2 <= cy1 <= y2 + h2:
                    suprimido = True
                    break
            
            # Se a caixa não foi engolida por nenhuma maior, ela é mantida
            if not suprimido:
                mantidos.append((x1, y1, w1, h1, sev1))
                
        return mantidos

    def _merge_boxes_proximas(self, results, limiar_iou=0.15):
        """
        Agrupa e funde caixas que possuem sobreposição significativa (IoU),
        unificando detecções fragmentadas do mesmo buraco.
        """
        if not results:
            return results

        def iou(a, b):
            """Calcula a Interseção sobre União (IoU) entre duas caixas."""
            ax1, ay1, aw, ah, _ = a
            bx1, by1, bw, bh, _ = b
            
            # Coordenadas do retângulo de interseção
            ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
            ix2 = min(ax1 + aw, bx1 + bw); iy2 = min(ay1 + ah, by1 + bh)
            
            if ix2 <= ix1 or iy2 <= iy1:
                return 0.0
                
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = aw * ah + bw * bh - inter # Área A + Área B - Interseção
            return inter / union if union > 0 else 0.0

        def fundir(a, b):
            """Funde duas caixas em um único retângulo que engloba ambas."""
            ax1, ay1, aw, ah, sa = a
            bx1, by1, bw, bh, sb = b
            
            # Encontra as extremidades máximas e mínimas para a nova caixa expandida
            nx1 = min(ax1, bx1); ny1 = min(ay1, by1)
            nx2 = max(ax1 + aw, bx1 + bw); ny2 = max(ay1 + ah, by1 + bh)
            
            # Mantém o score/severidade da maior caixa entre as duas
            area_a = aw * ah; area_b = bw * bh
            score = sa if area_a >= area_b else sb
            
            return (nx1, ny1, nx2 - nx1, ny2 - ny1, score)

        boxes = list(results)
        changed = True
        
        # Loop roda iterativamente até que nenhuma caixa precise mais ser fundida
        while changed:
            changed = False
            new_boxes = []
            used = [False] * len(boxes) # Rastreia quais caixas já foram combinadas nesta rodada
            
            for i in range(len(boxes)):
                if used[i]:
                    continue
                a = boxes[i]
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                    b = boxes[j]
                    
                    # Se o IoU ultrapassar o limiar (ex: 15% de sobreposição), funde as caixas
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
        Método principal: Recebe um frame da imagem, roda o pipeline e retorna
        as detecções finais e o mapa de calor atualizado.
        """
        # 1. Pré-processamento: Transforma a imagem original em uma máscara binária
        mask     = self.pre.mask(img)
        
        # 2. Detecção: Encontra os contornos candidatos a buracos na máscara limpa
        contours = self.det.contours(mask)

        orig_h, orig_w = img.shape[:2]
        area_frame     = orig_h * orig_w 

        results = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Filtro de Segurança: Se o retângulo ocupar mais de 35% do frame todo,
            # provavelmente é uma falha de iluminação, sombra ou teto do carro (Falso Positivo).
            if (w * h) / area_frame > 0.35:  
                continue
                
            # 3. Classificação: Define o tamanho/severidade com base na área do contorno
            severity = self.cls.classify(area)
            results.append((x, y, w, h, severity))

        # 4. Pós-processamento Geométrico: Ajusta caixas muito próximas ou sobrepostas
        results = self._merge_boxes_proximas(results, limiar_iou=0.15)
        results = self._suprimir_contidos(results)

        # 5. Normalização: Converte as coordenadas de Pixels para valores Relativos (0.0 a 1.0).
        # Isso facilita o uso das predições em outras resoluções ou exibições de vídeo.
        results = [
            (x / orig_w, y / orig_h, w / orig_w, h / orig_h, sev)
            for (x, y, w, h, sev) in results
        ]

        # 6. Atualização do Mapa de Calor (Heatmap)
        heatmap_img = None
        self.heatmap_counter += 1
        if self.heatmap_counter >= 1:
            self.heatmap.update(contours)
            heatmap_img = self.heatmap.get_colormap()
            self.heatmap_counter = 0 # Reseta o contador (útil se decidir pular frames no futuro)

        return results, heatmap_img