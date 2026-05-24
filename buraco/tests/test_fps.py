import cv2
import time
import os
import sys
import csv
import statistics



   # Caminho correto baseado na localização do arquivo de teste
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.abspath(os.path.join(PROJECT_ROOT, '..')))

# ── Garante diretório results ────────────────────────────────────
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

from buraco.src.devices.webcam_config import WebcamConfigurator

CSV_PATH    = os.path.join(RESULTS_DIR, "fps_log.csv")
DURACAO_SEG = 60
CAM_INDEX   = 2 

def salvar_csv(fps_list):
    media    = round(statistics.mean(fps_list), 2)
    desvio   = round(statistics.stdev(fps_list) if len(fps_list) > 1 else 0.0, 2)
    minimo   = round(min(fps_list), 2)
    maximo   = round(max(fps_list), 2)
    aprovado = "APROVADO" if media >= 20 else "REPROVADO"

    with open(CSV_PATH, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Metrica",        "Valor (FPS)"])
        writer.writerow(["Media",           media])
        writer.writerow(["Desvio-Padrao",   desvio])
        writer.writerow(["Minimo",          minimo])
        writer.writerow(["Maximo",          maximo])
        writer.writerow(["Resultado",       aprovado])

    print(f"\n{'='*40}")
    print(f"  Média       : {media} FPS")
    print(f"  Desvio-Pad. : {desvio} FPS")
    print(f"  Mínimo      : {minimo} FPS")
    print(f"  Máximo      : {maximo} FPS")
    print(f"  Resultado   : {aprovado}")
    print(f"{'='*40}")
    print(f"💾 CSV salvo em: {CSV_PATH}")


def teste_camera_pura():
    print(f"Iniciando Teste da Câmera ({DURACAO_SEG} segundos)...")

    webcam_config = WebcamConfigurator(device_index=CAM_INDEX)
    webcam_config.apply_v4l2_settings()           

    cap = cv2.VideoCapture(CAM_INDEX)
    webcam_config.setup_camera_properties(cap)  

    fps_list   = []          # FPS por segundo
    frames     = 0
    last_time  = time.perf_counter()
    start_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frames += 1
        current_time = time.perf_counter()

        # A cada 1 segundo registra o FPS
        if current_time - last_time >= 1.0:
            fps_atual = frames
            fps_list.append(fps_atual)
            elapsed = int(current_time - start_time)
            #print(f"[{elapsed:02d}s] FPS: {fps_atual}")
            frames    = 0
            last_time = current_time

        # Exibe tempo restante na janela
        restante = max(0, DURACAO_SEG - int(current_time - start_time))
        cv2.putText(frame, f"FPS: {fps_list[-1] if fps_list else 0}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(frame, f"Tempo restante: {restante}s",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("Teste de Camera", frame)

        # Encerra após 60 segundos ou tecla 'q'
        if current_time - start_time >= DURACAO_SEG:
            print("\nTeste concluído!")
            break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nTeste interrompido pelo usuário.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if fps_list:
        salvar_csv(fps_list)
    else:
        print("[ERRO] Nenhum FPS registrado.")


if __name__ == "__main__":
    teste_camera_pura()