class Classification:
    """
    Classe responsável por classificar objetos em categorias de tamanho
    (pequeno, médio ou grande) com base na proporção que ocupam na imagem.
    """
    def __init__(self, img_shape):
        # Calcula a área total da imagem em pixels multiplicando a Altura pela Largura
        # img_shape geralmente é uma tupla/lista como (altura, largura) ou (H, W, C)
        self.img_area = img_shape[0] * img_shape[1]

    def classify(self, area):
        """
        Classifica o objeto com base na sua área absoluta (em pixels).
        """
        # Calcula a área relativa do objeto (proporção em relação ao total da imagem)
        area_rel = area / self.img_area
        
        # Se ocupar menos de 0.5% da imagem, é considerado pequeno
        if area_rel < 0.005:
            return "pequeno"
            
        # Se ocupar entre 0.5% e menos de 3% da imagem, é considerado médio
        elif area_rel < 0.03:
            return "medio"
            
        # Se ocupar 3% ou mais da imagem, é considerado grande
        else:
            return "grande"