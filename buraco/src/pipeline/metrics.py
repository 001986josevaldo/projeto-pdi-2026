# Importa as funções de métricas de classificação da biblioteca scikit-learn
from sklearn.metrics import precision_score, recall_score, f1_score

class Metrics:
    """
    Classe responsável por acumular os resultados de um modelo de classificação
    e calcular as métricas de desempenho no final.
    """
    def __init__(self):
        # Inicializa listas vazias para armazenar os valores reais (true) e as predições (pred)
        self.y_true = []
        self.y_pred = []

    def add(self, true, pred):
        """
        Adiciona novos registros (um valor real e sua respectiva previsão) às listas.
        Ideal para ser usado dentro de loops de validação ou teste.
        """
        self.y_true.append(true)
        self.y_pred.append(pred)

    def report(self):
        """
        Calcula e retorna um dicionário com as principais métricas de classificação.
        """
        return {
            # Precisão: Dos classificados como positivos, quantos eram realmente positivos?
            "precision": precision_score(self.y_true, self.y_pred),
            
            # Recall (Sensibilidade): De todos os positivos reais, quantos o modelo conseguiu encontrar?
            "recall": recall_score(self.y_true, self.y_pred),
            
            # F1-Score: Média harmônica entre precisão e recall (útil para dados desbalanceados)
            "f1": f1_score(self.y_true, self.y_pred)
        }