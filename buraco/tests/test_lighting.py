import cv2
import os
import sys
import csv

   # Caminho correto baseado na localização do arquivo de teste
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.abspath(os.path.join(PROJECT_ROOT, '..')))

from buraco.src.pipeline.pipeline import PotholePipeline

def garantir_results():
    """Garante que o diretório results existe e retorna o caminho do CSV."""
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "lighting_evaluation.csv")
    return csv_path

def salvar_csv(csv_path, linhas):
    """Salva os dados de detecção no CSV."""
    escrever_header = not os.path.exists(csv_path)

    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        if escrever_header:
            writer.writerow([
                "imagem",
                "total_buracos",
                "pequenos",
                "medios",
                "grandes",
                "severidade",   # ← por detecção
                "x_norm",       # ← 0.2311...
                "y_norm",       # ← 0.2566...
                "w_norm",       # ← 0.7111...
                "h_norm"        # ← 0.15
            ])

        writer.writerows(linhas)

    print(f"\n💾 Dados salvos em: {csv_path}")



def executar_teste_luz():

    pasta = os.path.join(PROJECT_ROOT, "assets", "images")  # ← corrigido

    imagens = [

        "00_claro.jpg",
        "00_normal.jpg",
        "00_escuro.jpg"
    ]
    csv_path = garantir_results()
    linhas   = []
    
    for nome in imagens:

        caminho = os.path.join(pasta, nome)
        print(f"[DEBUG] Tentando abrir: {caminho}")

        img = cv2.imread(caminho)
        if img is None:
            print(f"Erro ao carregar {nome}")
            # Registra a falha no CSV também
            linhas.append([nome, "ERRO", "-", "-", "-", "Imagem não encontrada"])
            continue

        pipeline = PotholePipeline(img.shape)
        results, heatmap = pipeline.process(img)

        print (f"[DEBUG] Resultados para  {results}")
        
        # Contagem por severidade
        counts = {"pequeno": 0, "medio": 0, "grande": 0}
        for (_, _, _, _, sev) in results:
            if sev in counts:
                counts[sev] += 1

        print(f"\nImagem         : {nome}")
        print(f"Buracos totais : {len(results)}")
        print(f"  Pequenos     : {counts['pequeno']}")
        print(f"  Médios       : {counts['medio']}")
        print(f"  Grandes      : {counts['grande']}")
        for r in results:
            print(f"  {r}")
        
        
        # Monta linha para o CSV
        # Uma linha por detecção
        for (x, y, w, h, sev) in results:
            linhas.append([
                nome,
                len(results),
                counts["pequeno"],
                counts["medio"],
                counts["grande"],
                sev,
                round(x, 4),
                round(y, 4),
                round(w, 4),
                round(h, 4)
            ])

        if heatmap is not None:
            cv2.imshow(nome, heatmap)

    # Salva tudo de uma vez
    salvar_csv(csv_path, linhas)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    executar_teste_luz()