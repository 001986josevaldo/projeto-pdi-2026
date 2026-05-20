# ui.py
import sys
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import cv2
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import time
import datetime
import numpy as np
import csv
import statistics
from src.devices.camera_manager import CameraManager
from src.devices.webcam_config import WebcamConfigurator
from src.pipeline.pipeline import PotholePipeline
from src.utils.data_logger import DataLogger
from src.pipeline.geoloc import (
    extrair_gps_exif,
    extrair_gps_video,
    formatar_coordenadas,
    gerar_mapa_imagem
)

# ── Resolução fixa de exibição ──────────────────────────────────
DISPLAY_W, DISPLAY_H = 640, 480

# ── Valores de anotação FIXOS — independem da resolução original ─
THICKNESS   = 2       # espessura do retângulo (px na imagem de exibição)
FONT_SCALE  = 0.55    # tamanho da fonte
FONT_THICK  = 1       # espessura da fonte
LABEL_OFFSET = 8      # distância do label acima do retângulo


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
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = frame_resized
    return canvas, x_off, y_off, new_w, new_h


def desenhar_anotacoes(display_frame, results_norm, x_off, y_off, new_w, new_h):
    """
    Desenha retângulos e labels sobre a imagem JÁ redimensionada para exibição.
    Converte coordenadas normalizadas (0–1) para pixels da área visível.
    Garante tamanho visual constante em qualquer resolução original.
    """
    cores = {
        "grande":  (0,   0,   255),
        "medio":   (0,   215, 255),
        "pequeno": (0,   255, 0),
    }

    counts = {"pequeno": 0, "medio": 0, "grande": 0}

    for (xn, yn, wn, hn, sev) in results_norm:
        if sev in counts:
            counts[sev] += 1

        color = cores.get(sev, (255, 255, 255))

        # Desnormaliza para o espaço da área visível dentro do canvas
        x = int(xn * new_w) + x_off
        y = int(yn * new_h) + y_off
        w = int(wn * new_w)
        h = int(hn * new_h)

        # Retângulo com espessura fixa
        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, THICKNESS)

        # Label com tamanho de fonte fixo
        label_y = max(y - LABEL_OFFSET, LABEL_OFFSET + 10)
        cv2.putText(
            display_frame,
            sev.upper(),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            color,
            FONT_THICK,
            cv2.LINE_AA
        )

    return counts



# ─────────────────────────────────────────────
# CONFIGURAÇÃO GLOBAL: apenas a Webcam 
FIXED_CAM_INDEX = 2
# ─────────────────────────────────────────────

class SmartCityUI:
    def __init__(self, root):
        self.fps_list   = []
        self.fps_buffer = []
        os.makedirs('results', exist_ok=True)

        self.root = root
        self.root.title("Smart City: Monitoramento de Vias (Cenário A - Buracos)")
        self.root.geometry("1200x700")
        self.root.configure(bg="#2c3e50")

        self.cap               = None
        self.static_image      = None
        self.is_video          = True
        self.pipeline          = None
        self.current_cam_source = None
        self.camera_name       = tk.StringVar(value="Nenhuma")

        self.prev_frame_time   = None
        self.last_heatmap_tk   = None
        self.frame_counter     = 0
        self.last_results      = []
        self.last_heatmap_img  = None
        self.PIPELINE_SKIP     = 2

        self.setup_ui()

        self.data_logger = DataLogger()
        self.apply_v4l2_settings(2)

        self.camera_manager = CameraManager()
        self.camera_manager.open_default_camera()

        if self.camera_manager.is_opened():
            cap = self.camera_manager.cap
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FPS,        30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        self.update_frame()

    # ── V4L2 ────────────────────────────────────────────────────
    def apply_v4l2_settings(self, device_index=2):
        device_path = f"/dev/video{device_index}"
        try:
            if device_index == 2:
                os.system(f"v4l2-ctl -d {device_path} -v width=640,height=480,pixelformat=MJPG")
                os.system(f"v4l2-ctl -d {device_path} -p 30")
                os.system(f"v4l2-ctl -d {device_path} -c exposure_dynamic_framerate=0")
                os.system(f"v4l2-ctl -d {device_path} -c auto_exposure=1")
                os.system(f"v4l2-ctl -d {device_path} -c exposure_time_absolute=312")
            elif device_index == 0:
                os.system(f"v4l2-ctl -d {device_path} -v width=640,height=480")
                os.system(f"v4l2-ctl -d {device_path} -p 30")
                os.system(f"v4l2-ctl -d {device_path} -c exposure_dynamic_framerate=0")
                os.system(f"v4l2-ctl -d {device_path} -c auto_exposure=3")
        except Exception as e:
            print(f"Aviso V4L2: {e}")

    # ── Interface ────────────────────────────────────────────────
    def setup_ui(self):
        self.left_panel = tk.Frame(self.root, bg="#34495e")
        self.cap = None
        self.static_image = None
        self.is_video = True
        self.pipeline = None
        self.cam_sources = []
        self.current_cam_source = None
        self.camera_name = tk.StringVar(value="Webcam 2")

        self.prev_frame_time = None
        self.calibration_mode = False
        self.last_heatmap_tk = None
        self.frame_counter = 0
        self.last_results = []
        self.last_heatmap_img = None
        self.PIPELINE_SKIP = 2

        self.setup_ui()

        self.data_logger = DataLogger()

        # ── Instancia a classe de configuração externa ──
        self.current_device_index = FIXED_CAM_INDEX
        self.webcam_config = WebcamConfigurator(device_index=self.current_device_index)
        self.webcam_config.apply_v4l2_settings()

        self.camera_manager = CameraManager()
        self._open_fixed_camera()   # ← abre diretamente a câmera 2

        self.update_frame()

    def _open_fixed_camera(self):
        """Abre exclusivamente a webcam de índice FIXED_CAM_INDEX."""
        self.camera_manager.release()  # garante que não há câmera aberta

        cap = cv2.VideoCapture(FIXED_CAM_INDEX, cv2.CAP_V4L2)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir a câmera no índice {FIXED_CAM_INDEX}.")
            self.camera_name.set("Nenhuma")
            return

        # Injeta o VideoCapture diretamente no CameraManager
        self.camera_manager.cap = cap
        self.camera_manager.current_source = {
            'index': FIXED_CAM_INDEX,
            'name': f'Webcam {FIXED_CAM_INDEX}'
        }

        # Usa a classe externa para aplicar as propriedades do OpenCV
        self.webcam_config.setup_camera_properties(cap)

        self.current_cam_source = self.camera_manager.current_source
        self.current_device_index = FIXED_CAM_INDEX
        self.camera_name.set(f'Webcam {FIXED_CAM_INDEX}')
        print(f"[CAM] Webcam {FIXED_CAM_INDEX} aberta com sucesso.")

    def setup_ui(self):
        self.left_panel = tk.Frame(self.root, bg="#34495e", width=640, height=480)
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.video_label = tk.Label(self.left_panel, bg="#000000",
                                    width=DISPLAY_W, height=DISPLAY_H)
        self.video_label.pack_propagate(False)
        self.video_label.pack(pady=10)

        self.control_frame = tk.Frame(self.left_panel, bg="#34495e")
        self.control_frame.pack(fill=tk.X, pady=10)

        tk.Button(self.control_frame, text="📷 Alternar Webcam",
                  command=self.start_webcam,
                  bg="#16a085", fg="white").pack(side=tk.LEFT, padx=5)

        tk.Button(self.control_frame, text="📁 Carregar Foto/Vídeo",
                  command=self.load_file,
                  bg="#2980b9", fg="white").pack(side=tk.LEFT, padx=5)

        tk.Button(self.control_frame, text="Salvar",
                  command=self.salvar_dados,
                  bg="#3498db", fg="white").pack(side=tk.RIGHT, padx=5)
        self.btn_webcam = tk.Button(
            self.control_frame, text="📷 Webcam ",
            command=self.start_webcam, bg="#16a085", fg="white"
        )
        self.btn_webcam.pack(side=tk.LEFT, padx=5)

        self.btn_file = tk.Button(
            self.control_frame, text="📁 Carregar Foto/Vídeo",
            command=self.load_file, bg="#2980b9", fg="white"
        )
        self.btn_file.pack(side=tk.LEFT, padx=5)

        self.btn_salvar = tk.Button(
            self.control_frame, text="Salvar",
            command=self.salvar_dados, bg="#3498db", fg="white"
        )
        self.btn_salvar.pack(side=tk.RIGHT, padx=5)

        self.right_panel = tk.Frame(self.root, bg="#2c3e50", width=350)
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)

        self.lbl_fps = tk.Label(self.right_panel, text="FPS: --",
                                font=("Arial", 16, "bold"),
                                fg="#2ecc71", bg="#2c3e50")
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
        self.heatmap_label = tk.Label(self.right_panel, bg="#000000")
        
        self.placeholder_img = ImageTk.PhotoImage(Image.new("RGB", (320, 240), "#000000"))
        
        self.heatmap_label = tk.Label(
            self.right_panel,
            bg="#000000",
            image=self.placeholder_img
        )
        self.heatmap_label.pack()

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

    # ── Mapa ─────────────────────────────────────────────────────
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
        """Reabre a webcam 2 (sem alternância entre câmeras)."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.apply_v4l2_settings()
        success = self.camera_manager.open_default_camera()
        if success:
            self.is_video = True
            self.static_image = None
            cap = self.camera_manager.cap
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FPS,        30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
            self.prev_frame_time = None
            self.fps_buffer = []; self.fps_list = []
            self.last_results = []
            self.lbl_fps.config(text="FPS: --", fg="#2ecc71")
            self.lbl_coordenadas.config(text="📍 Coordenadas: --", fg="#7f8c8d")
            self.atualizar_mapa(None, None)

        self._open_fixed_camera()

        if self.camera_manager.is_opened():
            # Substituído pela chamada do gerenciador externo
            self.webcam_config.apply_v4l2_settings()
            self.is_video = True
            self.static_image = None
            self.prev_frame_time = None
            self.fps_buffer = []
            self.fps_list = []
            self.lbl_fps.config(text="FPS: --", fg="#2ecc71")
        else:
            self.camera_name.set("Nenhuma")
            self.lbl_fps.config(text="FPS: N/A", fg="#e74c3c")

    # ── Carregar arquivo ─────────────────────────────────────────
    def load_file(self):
        filepath = filedialog.askopenfilename(
            title="Selecione uma Foto ou Vídeo",
            filetypes=[("Imagens e Vídeos",
                        "*.png *.jpg *.jpeg *.mp4 *.avi"),
            title="Selecione uma Foto ou Vídeo do Dataset",
            filetypes=[("Imagens e Vídeos", "*.png *.jpg *.jpeg *.mp4 *.avi"),
                       ("Todos os arquivos", "*.*")]
        )
        if not filepath:
            return

        self.last_heatmap_img = None
        self.last_heatmap_tk = None

        if filepath.lower().endswith(('.png', '.jpg', '.jpeg')):
            self.lbl_fps.config(text="FPS: N/A", fg="#7f8c8d")
            self.camera_manager.release()
            self.is_video   = False
            self.cap        = None
            self.static_image = cv2.imdecode(
                np.frombuffer(open(filepath, 'rb').read(), np.uint8),
                cv2.IMREAD_COLOR
            )
            if self.static_image is None:
                self.lbl_coordenadas.config(
                    text="❌ Erro ao carregar imagem", fg="#e74c3c")
                return
            self.pipeline = PotholePipeline(self.static_image.shape)
            lat, lon = extrair_gps_exif(filepath)
            self.lbl_coordenadas.config(
                text=formatar_coordenadas(lat, lon),
                fg="#3498db" if lat is not None else "#7f8c8d"
            )
            self.atualizar_mapa(lat, lon)

            self.current_cam_source = None
            self.is_video = False
            self.cap = None
            
            raw_img = cv2.imread(filepath)
            self.camera_name.set("Foto carregada")
            
            if raw_img is not None:
                self.static_image = cv2.resize(raw_img, (640, 480))
                self.pipeline = PotholePipeline(self.static_image.shape)
        else:
            if self.cap:
                self.cap.release()
            self.camera_manager.release()
            self.cap = cv2.VideoCapture(filepath)
            self.is_video = True
            self.static_image = None
            self.prev_frame_time = None
            self.lbl_fps.config(text="FPS: --", fg="#2ecc71")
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

    # ── Loop principal ───────────────────────────────────────────
    def update_frame(self):
        # FPS
    def apply_anonymization(self, frame):
        h, w = frame.shape[:2]
        roi_top = frame[0:int(h * 0.3), 0:w]
        blurred_top = cv2.GaussianBlur(roi_top, (51, 51), 0)
        frame[0:int(h * 0.3), 0:w] = blurred_top
        cv2.putText(frame, "LGPD: Anonimizacao Ativa", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return frame

    def update_frame(self):
        current_time = time.perf_counter()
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
                if ret and frame is not None and self.pipeline is None:
                    self.pipeline = PotholePipeline(frame.shape)
            else:
                if not self.camera_manager.is_opened():
                    ret, frame = False, None
                else:
                    ret, frame = self.camera_manager.read()
                    if ret and frame is not None and self.pipeline is None:
                        self.pipeline = PotholePipeline(frame.shape)

            if not ret or frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Camera Desconectada!", (50, 220),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                cv2.putText(frame, "Tentando reconectar...", (50, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                cv2.putText(frame, "Tentando reconectar...", (50, 270),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Substituído pelo gerenciador externo no fluxo de reconexão
                self.webcam_config.apply_v4l2_settings()
                if self.current_cam_source:
                    self._open_fixed_camera()
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                canvas, *_ = redimensionar_proporcional(frame_rgb)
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

        # Pipeline com SKIP
        self.frame_counter += 1
        run_pipeline = (self.frame_counter % self.PIPELINE_SKIP == 0)

        heatmap_img = None
        if run_pipeline:
            try:
                results_norm, heatmap_img = self.pipeline.process(frame)
                self.last_results = results_norm
            except Exception:
                import traceback
                traceback.print_exc()
                results_norm = self.last_results
        else:
            results_norm = self.last_results

        # ✅ Redimensiona PRIMEIRO para exibição
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        canvas, x_off, y_off, new_w, new_h = redimensionar_proporcional(frame_rgb)

        # ✅ Desenha anotações com valores FIXOS sobre a imagem de exibição
        counts = desenhar_anotacoes(canvas, results_norm,
                                    x_off, y_off, new_w, new_h)

        # Atualiza contadores
                results = self.last_results
        else:
            results = self.last_results

        counts = {"pequeno": 0, "medio": 0, "grande": 0}
        for (x, y, w, h, severity) in results:
            if severity in counts:
                counts[severity] += 1
            color = (0, 0, 255) if severity == "grande" else \
                    (0, 255, 255) if severity == "medio" else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, severity.upper(), (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if run_pipeline:
            self.lbl_pequeno.config(text=f"Pequenos: {counts['pequeno']}")
            self.lbl_medio.config(  text=f"Médios: {counts['medio']}")
            self.lbl_grande.config( text=f"Grandes: {counts['grande']}")

        # Exibe
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(canvas))
        self.video_label.imgtk = img_tk
        self.video_label.configure(image=img_tk)

        # Heatmap
        if heatmap_img is not None:
            self.last_heatmap_img = heatmap_img
            hm_tk = ImageTk.PhotoImage(
                image=Image.fromarray(
                    cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB)))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(frame_rgb))
        self.video_label.imgtk = img_tk
        self.video_label.configure(image=img_tk)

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
            ph = np.zeros((240, 320, 3), dtype=np.uint8)
            hm_tk = ImageTk.PhotoImage(image=Image.fromarray(ph))
            self.heatmap_label.imgtk = hm_tk
            self.heatmap_label.configure(image=hm_tk)

        self.root.after(1 if self.is_video else 200, self.update_frame)

    # ── Fechamento ───────────────────────────────────────────────
        if self.is_video:
            self.root.after(1, self.update_frame)
        else:
            self.root.after(200, self.update_frame)

    def on_closing(self):
        if len(self.fps_list) > 0:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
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
                with open(filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['Metrica', 'Valor (FPS)'])
                    media_fps = round(statistics.mean(self.fps_list), 2)
                    writer.writerow(['Media', media_fps])
                    writer.writerow(['Resultado', 'APROVADO' if media_fps >= 20 else 'REPROVADO'])
                    writer.writerow(['Desvio-Padrao', round(
                        statistics.stdev(self.fps_list) if len(self.fps_list) > 1 else 0, 2)])
                    writer.writerow(['Minimo', round(min(self.fps_list), 2)])
                    writer.writerow(['Maximo', round(max(self.fps_list), 2)])
                print(f"Log de FPS salvo em: {filename}")
            except Exception as e:
                print(f"Erro ao salvar log: {e}")

        self.camera_manager.release()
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