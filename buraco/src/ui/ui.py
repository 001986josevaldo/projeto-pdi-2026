# buraco/src/ui/ui.py
import sys
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import cv2
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import time
import datetime
import numpy as np
import csv
import statistics
from src.devices.camera_manager import CameraManager
from src.devices.webcam_config import WebcamConfigurator
#from src.pipeline.pipeline import PotholePipeline
 
from buraco.src.pipeline.pipeline2 import PotholePipeline

from buraco.src.utils.data_logger import DataLogger
from src.pipeline.geoloc import *
from src.ui.batch_processor import BatchProcessorWindow  # ← NOVO


# ── Resolução fixa de exibição ──────────────────────────────────
DISPLAY_W, DISPLAY_H = 640, 480

# ── Valores de anotação FIXOS — independem da resolução original ─
THICKNESS    = 2
FONT_SCALE   = 0.55
FONT_THICK   = 1
LABEL_OFFSET = 8

# ── Câmera fixa ─────────────────────────────────────────────────
FIXED_CAM_INDEX = 2

# ── Pipeline skip por tipo de fonte ─────────────────────────────
SKIP_WEBCAM = 1   # webcam: processa 1 a cada 2 frames
SKIP_VIDEO  = 4   # arquivo de vídeo: processa 1 a cada 4 frames (mais pesado)


def redimensionar_proporcional(frame_rgb, disp_w=DISPLAY_W, disp_h=DISPLAY_H):
    """Redimensiona mantendo proporção e centraliza em fundo preto."""
    h_orig, w_orig = frame_rgb.shape[:2]
    scale  = min(disp_w / w_orig, disp_h / h_orig)
    new_w  = int(w_orig * scale)
    new_h  = int(h_orig * scale)
    frame_resized = cv2.resize(frame_rgb, (new_w, new_h))
    canvas = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    y_off  = (disp_h - new_h) // 2
    x_off  = (disp_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = frame_resized
    return canvas, x_off, y_off, new_w, new_h


def desenhar_anotacoes(display_frame, results, x_off, y_off, new_w, new_h):
    cores  = {
        "grande":  (0,   0,   255),
        "medio":   (0,   215, 255),
        "pequeno": (0,   255, 0),
    }
    counts = {"pequeno": 0, "medio": 0, "grande": 0}

    for (xn, yn, wn, hn, sev) in results:
        if sev in counts:
            counts[sev] += 1
        color = cores.get(sev, (255, 255, 255))
        x = int(xn * new_w) + x_off
        y = int(yn * new_h) + y_off
        w = int(wn * new_w)
        h = int(hn * new_h)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, THICKNESS)
        label_y = max(y - LABEL_OFFSET, LABEL_OFFSET + 10)
        cv2.putText(
            display_frame, sev.upper(), (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, FONT_THICK, cv2.LINE_AA
        )
    return counts


class SmartCityUI:
    def __init__(self, root):
        self.fps_list    = []
        self.fps_buffer  = []
        #os.makedirs('results', exist_ok=True)

        self.root = root
        self.root.title("Smart City: Monitoramento de Vias (Cenário A - Buracos)")
        self.root.geometry("1200x700")
        self.root.configure(bg="#2c3e50")

        self.cap                = None
        self.video_writer       = None  # 🎥
        self.static_image       = None
        self.is_video           = True
        self.pipeline           = None
        self.current_cam_source = None
        self.camera_name        = tk.StringVar(value=f"Webcam {FIXED_CAM_INDEX}")

        self.prev_frame_time = None
        self.calibration_mode = False
        self.last_heatmap_tk = None
        self.frame_counter = 0
        self.last_results = []
        self.last_heatmap_img = None
        self.PIPELINE_SKIP = 2

        # ── Instancia a classe de configuração externa ──
        self.current_device_index = FIXED_CAM_INDEX
        self.webcam_config = WebcamConfigurator(device_index=self.current_device_index)
        self.webcam_config.apply_v4l2_settings()

        self.setup_ui()

        self.data_logger    = DataLogger()
        self.camera_manager = CameraManager()
        self._open_fixed_camera()

        self.update_frame()

    # ── Câmera ───────────────────────────────────────────────────
    def _open_fixed_camera(self):
        """Abre exclusivamente a webcam de índice FIXED_CAM_INDEX."""
        self.camera_manager.release()

        # configuração para diferenciar linux ou windows
        backend = cv2.CAP_V4L2 if sys.platform == "linux" else cv2.CAP_ANY

        cap = cv2.VideoCapture(FIXED_CAM_INDEX, backend)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir a câmera {FIXED_CAM_INDEX}.")
            self.camera_name.set("Nenhuma")
            return
        
        # Injeta o VideoCapture diretamente no CameraManager
        self.camera_manager.cap = cap
        self.camera_manager.current_source = {
            'index': FIXED_CAM_INDEX,
            'name':  f'Webcam {FIXED_CAM_INDEX}'
        }
        # Usa a classe externa para aplicar as propriedades do OpenCV
        self.webcam_config.setup_camera_properties(cap)

        self.current_cam_source   = self.camera_manager.current_source
        self.current_device_index = FIXED_CAM_INDEX
        self.camera_name.set(f'Webcam {FIXED_CAM_INDEX}')
        self.PIPELINE_SKIP = SKIP_WEBCAM
        print(f"[CAM] Webcam {FIXED_CAM_INDEX} aberta com sucesso.")


    # ── Interface ────────────────────────────────────────────────
    def setup_ui(self):
        self.left_panel = tk.Frame(self.root, bg="#34495e", width=640, height=480)
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.video_label = tk.Label(self.left_panel, bg="#000000",
                                    width=DISPLAY_W, height=DISPLAY_H)
        self.video_label.pack_propagate(False)
        self.video_label.pack(pady=10)

        self.control_frame = tk.Frame(self.left_panel, bg="#34495e")
        self.control_frame.pack(fill=tk.X, pady=10)

        self.btn_webcam = tk.Button(
            self.control_frame, text="📷 Webcam",
            command=self.start_webcam, bg="#16a085", fg="white"
        )
        self.btn_webcam.pack(side=tk.LEFT, padx=5)

        self.btn_file = tk.Button(
            self.control_frame, text="📁 Carregar Foto/Vídeo",
            command=self.load_file, bg="#2980b9", fg="white"
        )
        self.btn_file.pack(side=tk.LEFT, padx=5)

        # ── NOVO: Botão de processamento em lote ─────────────────
        self.btn_lote = tk.Button(
            self.control_frame, text="📦 Lote de Imagens/Vídeo",
            command=self.abrir_processamento_lote,
            bg="#8e44ad", fg="white"
        )
        self.btn_lote.pack(side=tk.LEFT, padx=5)  # ← NOVO

        self.btn_salvar = tk.Button(
            self.control_frame, text="Salvar",
            command=self.salvar_dados, bg="#3498db", fg="white"
        )
        self.btn_salvar.pack(side=tk.RIGHT, padx=5)

        self.right_panel = tk.Frame(self.root, bg="#2c3e50", width=350)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        self.lbl_fps = tk.Label(
            self.right_panel, text="FPS: --",
            font=("Arial", 16, "bold"), fg="#2ecc71", bg="#2c3e50"
        )
        self.lbl_fps.pack(pady=10)

        tk.Label(self.right_panel, text="Monitoramento de Severidade",
                 font=("Arial", 14), fg="white", bg="#2c3e50").pack(pady=5)

        self.lbl_pequeno = tk.Label(self.right_panel, text="Pequenos: 0",
                                    font=("Arial", 12), fg="#2ecc71", bg="#2c3e50")
        self.lbl_pequeno.pack()
        self.lbl_medio = tk.Label(self.right_panel, text="Médios: 0",
                                  font=("Arial", 12), fg="#f1c40f", bg="#2c3e50")
        self.lbl_medio.pack()
        self.lbl_grande = tk.Label(self.right_panel, text="Grandes: 0",
                                   font=("Arial", 12), fg="#e74c3c", bg="#2c3e50")
        self.lbl_grande.pack()

        tk.Label(self.right_panel, text="Mapa de Incidência (Heatmap)",
                 font=("Arial", 14), fg="white", bg="#2c3e50").pack(pady=20)

        self.placeholder_img = ImageTk.PhotoImage(
            Image.new("RGB", (320, 240), "#000000")
        )
        self.heatmap_label = tk.Label(
            self.right_panel, bg="#000000", image=self.placeholder_img
        )
        self.heatmap_label.pack()

        # ---------------- Localização ----------------
        tk.Label(self.right_panel, text="Localização da Mídia",
                 font=("Arial", 12), fg="white", bg="#2c3e50").pack(pady=(15, 2))
        self.lbl_coordenadas = tk.Label(
            self.right_panel, text="📍 Coordenadas: --",
            font=("Arial", 10), fg="#3498db", bg="#2c3e50",
            wraplength=300, justify="center"
        )
        self.lbl_coordenadas.pack(pady=2)

        self.mapa_label = tk.Label(
            self.right_panel, bg="#1a252f",
            text="Mapa indisponível", fg="#7f8c8d",
            font=("Arial", 9), width=300, height=200
        )
        self.mapa_label.pack(pady=(5, 10))

    # ──            colocar no arquivo geoloc.py Mapa ─────────────────────────────────────────────────────
    
    def atualizar_mapa(self, lat, lon):
        if lat is None or lon is None:
            self.mapa_label.config(image='', text="Mapa indisponível", fg="#7f8c8d")
            self.mapa_label.imgtk = None
            return
        self.mapa_label.config(text="Carregando mapa...", fg="#f1c40f", image='')
        self.root.update_idletasks()
        img = gerar_mapa_imagem(lat, lon, zoom=15, largura=300, altura=200)
        if img is not None:
            imgtk = ImageTk.PhotoImage(img)
            self.mapa_label.imgtk = imgtk
            self.mapa_label.config(image=imgtk, text='')
        else:
            self.mapa_label.config(image='', text="Sem conexão com o mapa", fg="#e74c3c")

    # ── Webcam ───────────────────────────────────────────────────
    def start_webcam(self):
        """Reabre a webcam fixa."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

            # 🎥 ← ESTE BLOCO PARA FECHAR O GRAVADOR SE ESTIVER ATIVO
            if hasattr(self, 'video_writer') and self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None

        self._open_fixed_camera()

        if self.camera_manager.is_opened():
            self.webcam_config.apply_v4l2_settings()
            self.is_video      = True
            self.static_image  = None
            self.prev_frame_time = None
            self.fps_buffer    = []
            self.fps_list      = []
            self.last_results  = []
            self.PIPELINE_SKIP = SKIP_WEBCAM
            self.lbl_fps.config(text="FPS: --", fg="#2ecc71")
            self.lbl_coordenadas.config(text="📍 Coordenadas: --", fg="#7f8c8d")
            self.atualizar_mapa(None, None)
        else:
            self.camera_name.set("Nenhuma")
            self.lbl_fps.config(text="FPS: N/A", fg="#e74c3c")

    # ── Carregar arquivo ─────────────────────────────────────────
    def load_file(self):
        filepath = filedialog.askopenfilename(
            title="Selecione uma Foto ou Vídeo do Dataset",
            filetypes=[
                ("Imagens e Vídeos", "*.png *.jpg *.jpeg *.mp4 *.avi *.mov *.MOV"),
                ("Todos os arquivos", "*.*")
            ]
        )
        if not filepath:
            return

        self.last_heatmap_img = None
        self.last_heatmap_tk  = None

        if filepath.lower().endswith(('.png', '.jpg', '.jpeg')):
            self.camera_manager.release()
            self.current_cam_source = None
            self.is_video     = False
            self.cap          = None
            self.camera_name.set("Foto carregada")
            self.lbl_fps.config(text="FPS: N/A", fg="#7f8c8d")

            # PIL suporta caminhos com acentos no Windows
            try:
                pil_img = Image.open(filepath).convert("RGB")
                raw_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            except Exception as e:
                self.lbl_coordenadas.config(
                    text=f"❌ Erro ao carregar imagem: {e}", fg="#e74c3c"
                )
                return

            self.static_image  = raw_img
            self.static_image = cv2.resize(raw_img, (640, 480))
            self.pipeline      = PotholePipeline(self.static_image.shape)

            # Extração de GPS para fotos
            lat, lon = extrair_gps_exif(filepath)
            self.lbl_coordenadas.config(
                text=formatar_coordenadas(lat, lon),
                fg="#3498db" if lat is not None else "#7f8c8d"
            )
            self.atualizar_mapa(lat, lon)

        else:
            # ── Vídeo (.mp4, .avi, .mov, etc.) ──────────────────
            if self.cap:
                self.cap.release()
                
            # 🎥 ← Fecha gravador anterior se houver
            if hasattr(self, 'video_writer') and self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None

            self.camera_manager.release()
            self.current_cam_source = None
            self.cap           = cv2.VideoCapture(filepath)
            self.is_video      = True
            self.static_image  = None
            self.prev_frame_time = None
            self.lbl_fps.config(text="FPS: --", fg="#2ecc71")

            # 🎥 ── CONFIGURAÇÃO DO DIRETÓRIO E GRAVAÇÃO ──
            output_dir = os.path.join('buraco','results', 'videos_processados')
            os.makedirs(output_dir, exist_ok=True) # Cria se não existir dentro de 'results'
            
            nome_original = os.path.basename(filepath)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(output_dir, f"proc_{timestamp}_{nome_original}")
            
            # Pega o FPS original do arquivo para manter a velocidade certa na gravação
            video_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if video_fps <= 0 or np.isnan(video_fps):
                video_fps = 30.0 # fallback caso falhe a leitura
                
            # Define o codec de salvamento (MP4 clássico)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            # Resolução (640, 480) porque é o tamanho fixado no seu redimensionamento abaixo
            self.video_writer = cv2.VideoWriter(out_path, fourcc, video_fps, (640, 480))
            print(f"[INFO] Salvando vídeo processado em: {out_path}")
            # ──────────────────────────────────────────────

            lat, lon = extrair_gps_video(filepath)
            self.lbl_coordenadas.config(
                text=formatar_coordenadas(lat, lon),
                fg="#3498db" if lat is not None else "#7f8c8d"
            )
            self.atualizar_mapa(lat, lon)

            ret, frame = self.cap.read()
            if ret:
                self.pipeline = PotholePipeline(frame.shape)

    def salvar_dados(self):
        self.data_logger.salvar_dados(self.last_results)

    # ── NOVO: Abre janela de processamento em lote ───────────────
    def abrir_processamento_lote(self):
        """Abre a janela de processamento em lote (imagens ou vídeo)."""
        BatchProcessorWindow(self.root)  # ← NOVO

    # ── Anonimização LGPD ────────────────────────────────────────
    def apply_anonymization(self, frame):
        h, w = frame.shape[:2]
        roi  = frame[0:int(h * 0.3), 0:w]
        frame[0:int(h * 0.3), 0:w] = cv2.GaussianBlur(roi, (51, 51), 0)
        cv2.putText(frame, "LGPD: Anonimizacao Ativa", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame

    # ── Loop principal ───────────────────────────────────────────
    # ── Loop principal corrigido para sincronia de 30 FPS ────────
    def update_frame(self):
        # 🕒 CAPTURA O TEMPO INICIAL DO FRAME (Para controle de 30 FPS)
        tempo_inicio_frame = time.perf_counter()

        current_time = time.perf_counter()

        # Calcula FPS para exibição na tela
        if self.is_video and self.prev_frame_time is not None:
            elapsed = current_time - self.prev_frame_time
            if elapsed > 0:
                fps = 1.0 / elapsed
                self.fps_buffer.append(fps)
                if len(self.fps_buffer) > 30:
                    self.fps_buffer.pop(0)
                avg_fps = sum(self.fps_buffer) / len(self.fps_buffer)
                cor = "#2ecc71" if avg_fps >= 20 else "#e74c3c"
                self.lbl_fps.config(text=f"FPS: {int(avg_fps)}", fg=cor)
                self.fps_list.append(avg_fps)
                if len(self.fps_list) > 600:
                    self.fps_list.pop(0)
        self.prev_frame_time = current_time

        # Captura frame
        if self.is_video:
            if self.cap is not None:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    frame = cv2.resize(frame, (640, 480))
                    if self.pipeline is None:
                        self.pipeline = PotholePipeline(frame.shape)

                if not ret or frame is None:
                    print("[INFO] Vídeo finalizado. Voltando para webcam...")
                    self.cap.release()
                    self.cap = None

                    # 🎥 ← Finaliza a gravação salvando o arquivo final
                    if hasattr(self, 'video_writer') and self.video_writer is not None:
                        self.video_writer.release()
                        self.video_writer = None
                        print("[INFO] Vídeo gravado com sucesso!")

                    self.start_webcam()
                    self.root.after(500, self.update_frame)
                    return
            else:
                if not self.camera_manager.is_opened():
                    ret, frame = False, None
                else:
                    ret, frame = self.camera_manager.read()
                    if ret and frame is not None and self.pipeline is None:
                        self.pipeline = PotholePipeline(frame.shape)
            
            # mensagem de Camera desconectada
            if not ret or frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Camera Desconectada!", (50, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv2.putText(frame, "Tentando reconectar...", (50, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                self.webcam_config.apply_v4l2_settings()
                if self.current_cam_source:
                    self._open_fixed_camera()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                canvas = cv2.resize(frame_rgb, (640, 480))
                img_tk = ImageTk.PhotoImage(image=Image.fromarray(canvas))
                self.video_label.imgtk = img_tk
                self.video_label.configure(image=img_tk)
                self.root.after(500, self.update_frame)
                return
        else:
            if self.static_image is None:
                self.root.after(200, self.update_frame)
                return
            frame = self.static_image.copy()
            if self.pipeline is None:
                self.pipeline = PotholePipeline(frame.shape)

        if self.pipeline is None:
            self.root.after(15, self.update_frame)
            return

        # Pipeline com frame skip
        self.frame_counter += 1
        run_pipeline = (self.frame_counter % self.PIPELINE_SKIP == 0)

        heatmap_img = None
        if run_pipeline:
            try:
                results, heatmap_img = self.pipeline.process(frame)
                self.last_results = results
            except Exception:
                import traceback
                traceback.print_exc()
                results = self.last_results
        else:
            results = self.last_results

        counts = {"pequeno": 0, "medio": 0, "grande": 0}
        h_frame, w_frame = frame.shape[:2]

        for (x, y, w, h, severity) in results:
            x1 = int(x * w_frame)
            y1 = int(y * h_frame)
            x2 = int((x + w) * w_frame)
            y2 = int((y + h) * h_frame)

            if severity in counts:
                counts[severity] += 1
            color = (0, 0, 255) if severity == "grande" else \
                    (0, 255, 255) if severity == "medio" else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, severity.upper(), (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 🎥 ← Grava o frame modificado (em BGR) antes de converter para RGB
        if self.is_video and self.cap is not None and hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.write(frame)
        
        # Redimensiona para exibição
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        canvas = cv2.resize(frame_rgb, (640, 480))

        img_tk = ImageTk.PhotoImage(image=Image.fromarray(canvas))
        self.video_label.imgtk = img_tk
        self.video_label.configure(image=img_tk)

        if run_pipeline:
            self.lbl_pequeno.config(text=f"Pequenos: {counts['pequeno']}")
            self.lbl_medio.config(  text=f"Médios: {counts['medio']}")
            self.lbl_grande.config( text=f"Grandes: {counts['grande']}")

        # Heatmap
        if heatmap_img is not None:
            self.last_heatmap_img = heatmap_img
            heatmap_rgb = cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(heatmap_rgb)
            pil_img = pil_img.resize((320, 240), Image.Resampling.LANCZOS)
            hm_tk = ImageTk.PhotoImage(pil_img)
            self.last_heatmap_tk = hm_tk
            self.heatmap_label.imgtk = hm_tk
            self.heatmap_label.configure(image=hm_tk)
        elif self.last_heatmap_img is None:
            placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
            self.last_heatmap_img = placeholder
            hm_tk = ImageTk.PhotoImage(image=Image.fromarray(placeholder))
            self.heatmap_label.imgtk = hm_tk
            self.heatmap_label.configure(image=hm_tk)

        # 🕒 CÁLCULO DO DELAY DINÂMICO PARA ASSEGURAR OS 30 FPS
        if self.is_video:
            # Descobre quantos milissegundos o script levou rodando este frame
            tempo_gasto_ms = (time.perf_counter() - tempo_inicio_frame) * 1000
            
            # Alvo para 30 FPS é 33.3ms. O delay será a diferença do que sobrou.
            # Se o processamento estourar 33.3ms, o delay cai para 1ms mínimo (sem travar a UI)
            proximo_delay = max(1, int(33.3 - tempo_gasto_ms))
            
            self.root.after(proximo_delay, self.update_frame)
        else:
            self.root.after(200, self.update_frame)

    # ── Fechamento ───────────────────────────────────────────────
    def on_closing(self):
        if len(self.fps_list) > 0:
            '''
            ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f'results/fps_log_{ts}.csv'
            try:
                with open(fname, 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['Metrica', 'Valor (FPS)'])
                    media = round(statistics.mean(self.fps_list), 2)
                    w.writerow(['Media', media])
                    w.writerow(['Resultado',
                                'APROVADO' if media >= 20 else 'REPROVADO'])
                    w.writerow(['Desvio-Padrao',
                                round(statistics.stdev(self.fps_list)
                                      if len(self.fps_list) > 1 else 0, 2)])
                    w.writerow(['Minimo', round(min(self.fps_list), 2)])
                    w.writerow(['Maximo', round(max(self.fps_list), 2)])
                print(f"Log de FPS salvo em: {fname}")
            except Exception as e:
                print(f"Erro ao salvar log: {e}")
'''
        self.camera_manager.release()

        # 🎥 ← Garante o fechamento do arquivo ao fechar o app
        if hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    root = tk.Tk()
    app  = SmartCityUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()