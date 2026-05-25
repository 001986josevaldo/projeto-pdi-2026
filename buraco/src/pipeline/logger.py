import csv
from datetime import datetime

class Logger:
    """
    Classe responsável por registrar eventos (logs) diretamente em um arquivo CSV.
    """
    def __init__(self, file="log.csv"):
        # Define o nome do arquivo onde os logs serão salvos (por padrão, "log.csv")
        self.file = file

    def log(self, tipo, severidade, coord):
        """
        Grava uma nova linha de log no arquivo CSV com o carimbo de data/hora atual.
        """
        # Abre o arquivo no modo 'a' (append) para adicionar novas linhas no final do arquivo sem apagar o que já existe.
        # 'newline=""' é essencial para evitar linhas em branco extras entre os registros (especialmente no Windows).
        with open(self.file, 'a', newline='') as f:
            # Cria o objeto escritor do CSV
            writer = csv.writer(f)
            
            # Grava uma linha contendo: Data/Hora atual, Tipo do evento, Severidade e as Coordenadas
            writer.writerow([datetime.now(), tipo, severidade, coord])