import cv2
import numpy as np

class Detection:
    """
    Classe para processamento de imagens e detecção de objetos utilizando OpenCV.
    Realiza detecção de bordas, limpeza morfológica e filtragem inteligente de contornos.
    """
    def __init__(self):
        # Define os "kernels" (matrizes estruturantes) para as operações morfológicas.
        # Matrizes maiores (7x7) agrupam/fecham blocos maiores; menores (3x3) filtram ruídos finos.
        self.kernel_close = np.ones((7, 7), np.uint8)
        self.kernel_dilate = np.ones((7, 7), np.uint8)
        self.kernel_open = np.ones((3, 3), np.uint8)

    def edges(self, img):
        """
        Aplica o algoritmo de Canny para detectar bordas na imagem.
        Thresholds: 50 (mínimo) e 150 (máximo).
        """
        return cv2.Canny(img, 50, 150)

    def clean(self, mask):
        """
        Realiza uma faxina na máscara binária para remover ruídos e consolidar as formas.
        """
        # 1. Abertura (Opening): Remove pequenos pontos brancos isolados (ruído de fundo)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
        
        # 2. Fechamento (Closing): Fecha pequenos buracos pretos dentro dos objetos brancos
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel_close)
        
        # 3. Dilatação (Dilate): Expande as bordas dos objetos para conectar partes levemente separadas
        dilatado = cv2.dilate(closed, self.kernel_dilate, iterations=1)
        
        # 4. Segundo Fechamento: Garante a solidez final do objeto após a expansão
        return cv2.morphologyEx(dilatado, cv2.MORPH_CLOSE, self.kernel_close)

    def contours(self, mask):
        """
        Encontra, filtra e organiza os contornos da imagem de forma hierárquica,
        evitando duplicidades e contornos redundantes (um dentro do outro).
        """
        # Encontra os contornos e a árvore de hierarquia (RETR_CCOMP agrupa em 2 níveis: externo e buracos)
        raw_contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        # Se nenhum contorno ou hierarquia for encontrado, retorna uma lista vazia
        if hierarchy is None or len(raw_contours) == 0:
            return []

        # Filtra para obter APENAS os contornos externos (aqueles que não têm pai: hierarchy[0][i][3] == -1)
        externos = [cnt for i, cnt in enumerate(raw_contours) if hierarchy[0][i][3] == -1]
        if not externos:
            return []

        # Ordena os contornos externos do maior para o menor com base na área
        externos = sorted(externos, key=cv2.contourArea, reverse=True)
        
        accepted = []       # Armazenará os contornos finais validados
        accepted_rects = [] # Armazenará as caixas delimitadoras (bounding boxes) dos validados

        for cnt in externos:
            area = cv2.contourArea(cnt)
            if area <= 0: # Ignora contornos sem área (linhas ou pontos isolados)
                continue
                
            # Calcula os momentos da imagem para extrair o centro de massa (centroide) do contorno
            M = cv2.moments(cnt)
            if M["m00"] == 0: # Evita divisão por zero
                continue
            cx = int(M["m10"] / M["m00"]) # Coordenada X do centro
            cy = int(M["m01"] / M["m00"]) # Coordenada Y do centro

            # Verificação de redundância: se o centro deste contorno já estiver DENTRO de uma 
            # caixa delimitadora de um contorno maior já aceito, ele é ignorado.
            inside = any(rx <= cx <= rx2 and ry <= cy <= ry2 for (rx, ry, rx2, ry2) in accepted_rects)
            if inside:
                continue

            # Se passou nos testes, calcula a caixa delimitadora (x, y, largura, altura)
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Adiciona o contorno e sua respectiva caixa às listas de aprovados
            accepted.append(cnt)
            accepted_rects.append((x, y, x + w, y + h))

        return accepted