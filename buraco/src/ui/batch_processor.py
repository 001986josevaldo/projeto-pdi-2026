# buraco/src/ui/batch_processor.py
import os
import sys
import datetime

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np

from src.pipeline.pipeline import PotholePipeline

DISPLAY_W, DISPLAY_H = 640, 480
BATCH_SIZE = 4


def garantir_pasta_saida():
    """
    Cria a pasta 'resultados_processados' no diretório de trabalho atual.
    Não apaga arquivos existentes.
    """
    output_dir = os.path.join(os.getcwd(), 'resultados_processados')
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Pasta de resultados: {output_dir}")
    return output_dir


def gerar_nome_unico(pasta, nome_base, extensao):
    """
    Gera nome de arquivo único: adiciona sufixo _001, _002…
    caso já exista um arquivo com o mesmo nome.
    """
    candidato = os.path.join(pasta, f"{nome_base}{extensao}")
    contador = 1
    while os.path.exists(candidato):
        candidato = os.path.join(pasta, f"{nome_base}_{contador:03d}{extensao}")
        contador += 1
    return candidato


def salvar_imagem_seguro(caminho_destino, frame_bgr):
    """
    Salva imagem BGR usando PIL para evitar falhas com caminhos
    contendo caracteres especiais/acentos no Windows.
    """
    try:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img   = Image.fromarray(frame_rgb)
        pil_img.save(caminho_destino)
        print(f"[SALVO] {caminho_destino}")
        return True
    except Exception as e:
        print(f"[ERRO] Falha ao salvar {caminho_destino}: {e}")
        return False


def salvar_video_seguro(caminho_destino, frames_bgr, fps):
    """
    Salva vídeo frame a frame. Usa cv2.VideoWriter com caminho
    codificado para evitar problemas com acentos no Windows.
    Como VideoWriter também pode falhar com acentos, salva os frames
    como imagens JPEG e ao final monta o vídeo em um caminho temporário
    sem acentos, depois move para o destino final.
    """
    import tempfile
    import shutil

    # Salva em caminho temporário garantidamente sem acentos
    tmp_dir  = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, "output_temp.mp4")

    try:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_path, fourcc, fps, (640, 480))
        for frame in frames_bgr:
            writer.write(frame)
        writer.release()
        shutil.move(tmp_path, caminho_destino)
        print(f"[SALVO] {caminho_destino}")
        return True
    except Exception as e:
        print(f"[ERRO] Falha ao salvar vídeo {caminho_destino}: {e}")
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def processar_frame_com_anotacoes(frame, pipeline):
    """
    Roda o pipeline em um frame e desenha os bounding boxes.
    Retorna o frame anotado (BGR) e os resultados.
    """
    results, _ = pipeline.process(frame)
    h_frame, w_frame = frame.shape[:2]
    anotado = frame.copy()

    for (x, y, w, h, severity) in results:
        x1 = int(x * w_frame)
        y1 = int(y * h_frame)
        x2 = int((x + w) * w_frame)
        y2 = int((y + h) * h_frame)
        color = (0, 0, 255) if severity == "grande" else \
                (0, 255, 255) if severity == "medio" else (0, 255, 0)
        cv2.rectangle(anotado, (x1, y1), (x2, y2), color, 2)
        cv2.putText(anotado, severity.upper(), (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return anotado, results


class BatchProcessorWindow:
    """
    Janela independente de processamento em lotes.
    Permite selecionar N imagens ou 1 vídeo, processa de 4 em 4,
    exibe pré-visualização com navegação (botões e teclas ← →) e
    salva resultados em disco na pasta 'resultados_processados'.
    """

    def __init__(self, parent):
        self.parent = parent
        self.window = tk.Toplevel(parent)
        self.window.title("Processamento em Lote")
        self.window.geometry("900x620")
        self.window.configure(bg="#2c3e50")
        self.window.grab_set()

        self.processed_frames = []
        self.current_index    = 0

        self._build_ui()
        self._bind_keys()

    # ── Construção da UI ─────────────────────────────────────────
    def _build_ui(self):
        top = tk.Frame(self.window, bg="#2c3e50")
        top.pack(fill=tk.X, padx=10, pady=8)

        tk.Button(
            top, text="📂 Selecionar Imagens (Lote)",
            command=self._selecionar_imagens,
            bg="#2980b9", fg="white", font=("Arial", 10, "bold"), padx=8
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            top, text="🎬 Selecionar Vídeo",
            command=self._selecionar_video,
            bg="#8e44ad", fg="white", font=("Arial", 10, "bold"), padx=8
        ).pack(side=tk.LEFT, padx=5)

        self.lbl_status = tk.Label(
            top, text="Nenhum arquivo selecionado.",
            bg="#2c3e50", fg="#bdc3c7", font=("Arial", 9)
        )
        self.lbl_status.pack(side=tk.LEFT, padx=15)

        # ── Área de pré-visualização ──────────────────────────────
        preview_frame = tk.Frame(self.window, bg="#1a252f", bd=2, relief=tk.SUNKEN)
        preview_frame.pack(padx=10, pady=5)

        self.preview_label = tk.Label(
            preview_frame, bg="#000000",
            width=DISPLAY_W, height=DISPLAY_H
        )
        self.preview_label.pack()

        # ── Barra de navegação ────────────────────────────────────
        nav_frame = tk.Frame(self.window, bg="#2c3e50")
        nav_frame.pack(pady=8)

        self.btn_anterior = tk.Button(
            nav_frame, text="◀ Anterior  [←]",
            command=self._navegar_anterior,
            bg="#7f8c8d", fg="white", font=("Arial", 10), width=14,
            state=tk.DISABLED
        )
        self.btn_anterior.pack(side=tk.LEFT, padx=10)

        self.lbl_nav = tk.Label(
            nav_frame, text="0 / 0",
            bg="#2c3e50", fg="white", font=("Arial", 11, "bold"), width=10
        )
        self.lbl_nav.pack(side=tk.LEFT, padx=5)

        self.btn_proximo = tk.Button(
            nav_frame, text="[→]  Próximo ▶",
            command=self._navegar_proximo,
            bg="#7f8c8d", fg="white", font=("Arial", 10), width=14,
            state=tk.DISABLED
        )
        self.btn_proximo.pack(side=tk.LEFT, padx=10)

        self._exibir_placeholder()

    # ── Atalhos de teclado ────────────────────────────────────────
    def _bind_keys(self):
        self.window.bind("<Left>",  lambda e: self._navegar_anterior())
        self.window.bind("<Right>", lambda e: self._navegar_proximo())
        self.window.focus_set()

    # ── Seleção de imagens ────────────────────────────────────────
    def _selecionar_imagens(self):
        caminhos = filedialog.askopenfilenames(
            title="Selecione as imagens",
            filetypes=[
                ("Imagens", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("Todos os arquivos", "*.*")
            ],
            parent=self.window
        )
        if not caminhos:
            return

        self.lbl_status.config(
            text=f"{len(caminhos)} imagem(ns) selecionada(s). Processando...",
            fg="#f39c12"
        )
        self.window.update_idletasks()
        self._processar_imagens_em_lotes(list(caminhos))

    # ── Seleção de vídeo ──────────────────────────────────────────
    def _selecionar_video(self):
        caminho = filedialog.askopenfilename(
            title="Selecione o vídeo",
            filetypes=[
                ("Vídeos", "*.mp4 *.avi *.mov *.MOV *.mkv"),
                ("Todos os arquivos", "*.*")
            ],
            parent=self.window
        )
        if not caminho:
            return

        self.lbl_status.config(
            text="Vídeo selecionado. Processando...", fg="#f39c12"
        )
        self.window.update_idletasks()
        self._processar_video(caminho)

    # ── Processamento — Imagens ───────────────────────────────────
    def _processar_imagens_em_lotes(self, caminhos):
        self.processed_frames = []
        self.current_index    = 0
        pasta_saida  = garantir_pasta_saida()
        total        = len(caminhos)
        total_lotes  = (total + BATCH_SIZE - 1) // BATCH_SIZE

        for lote_idx, inicio in enumerate(range(0, total, BATCH_SIZE)):
            lote = caminhos[inicio: inicio + BATCH_SIZE]
            self.lbl_status.config(
                text=f"Processando lote {lote_idx + 1} / {total_lotes}…",
                fg="#f39c12"
            )
            self.window.update_idletasks()

            for caminho in lote:
                try:
                    pil_img = Image.open(caminho).convert("RGB")
                    frame   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    frame   = cv2.resize(frame, (640, 480))
                except Exception as e:
                    print(f"[ERRO] Não foi possível abrir {caminho}: {e}")
                    continue

                pipeline   = PotholePipeline(frame.shape)
                anotado, _ = processar_frame_com_anotacoes(frame, pipeline)
                self.processed_frames.append(anotado)

                # ── Salva com PIL (suporta caminhos com acentos) ──
                nome_base  = os.path.splitext(os.path.basename(caminho))[0]
                ts         = datetime.datetime.now().strftime("%Y%m%d_%H%M%S%f")
                nome_saida = gerar_nome_unico(
                    pasta_saida, f"{nome_base}_proc_{ts}", ".jpg"
                )
                salvar_imagem_seguro(nome_saida, anotado)

        total_proc = len(self.processed_frames)
        if total_proc == 0:
            self.lbl_status.config(
                text="Nenhuma imagem pôde ser processada.", fg="#e74c3c"
            )
            return

        self.lbl_status.config(
            text=f"✅ {total_proc} imagem(ns) processada(s). Salvas em: {pasta_saida}",
            fg="#2ecc71"
        )
        self.window.focus_set()
        self._atualizar_visualizacao()

    # ── Processamento — Vídeo ─────────────────────────────────────
    def _processar_video(self, caminho):
        self.processed_frames = []
        self.current_index    = 0
        pasta_saida = garantir_pasta_saida()

        cap = cv2.VideoCapture(caminho)
        if not cap.isOpened():
            # Tenta abrir via PIL/imageio se cv2 falhar com caminho acentuado
            messagebox.showerror(
                "Erro", "Não foi possível abrir o vídeo.", parent=self.window
            )
            return

        ret, primeiro_frame = cap.read()
        if not ret:
            messagebox.showerror(
                "Erro", "O vídeo não possui frames legíveis.", parent=self.window
            )
            cap.release()
            return

        primeiro_frame = cv2.resize(primeiro_frame, (640, 480))
        pipeline       = PotholePipeline(primeiro_frame.shape)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fps_original = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        nome_base        = os.path.splitext(os.path.basename(caminho))[0]
        ts               = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_video_saida = gerar_nome_unico(
            pasta_saida, f"{nome_base}_proc_{ts}", ".mp4"
        )

        frame_idx      = 0
        skip           = 4
        ultimo_anotado = None
        frames_para_salvar = []   # acumula para salvar via caminho temporário

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame      = cv2.resize(frame, (640, 480))
            frame_idx += 1

            if frame_idx % skip == 0:
                anotado, _     = processar_frame_com_anotacoes(frame, pipeline)
                ultimo_anotado = anotado
            else:
                anotado = ultimo_anotado if ultimo_anotado is not None else frame

            frames_para_salvar.append(anotado)

            # 1 frame por segundo para pré-visualização
            if frame_idx % max(1, int(fps_original)) == 0:
                self.processed_frames.append(anotado.copy())

            if frame_idx % 30 == 0:
                pct = int(frame_idx / max(total_frames, 1) * 100)
                self.lbl_status.config(
                    text=f"Processando vídeo… {pct}%", fg="#f39c12"
                )
                self.window.update_idletasks()

        cap.release()

        # Salva vídeo via caminho temporário (sem acentos) → move para destino
        self.lbl_status.config(text="Salvando vídeo…", fg="#f39c12")
        self.window.update_idletasks()
        salvar_video_seguro(nome_video_saida, frames_para_salvar, fps_original)

        if not self.processed_frames and ultimo_anotado is not None:
            self.processed_frames.append(ultimo_anotado)

        total_prev = len(self.processed_frames)
        if total_prev == 0:
            self.lbl_status.config(
                text="Nenhum frame pôde ser processado.", fg="#e74c3c"
            )
            return

        self.lbl_status.config(
            text=f"✅ Vídeo processado. {total_prev} frames de pré-view. Salvo em: {pasta_saida}",
            fg="#2ecc71"
        )
        self.window.focus_set()
        self._atualizar_visualizacao()

    # ── Navegação ─────────────────────────────────────────────────
    def _navegar_anterior(self):
        if self.current_index > 0:
            self.current_index -= 1
            self._atualizar_visualizacao()

    def _navegar_proximo(self):
        if self.current_index < len(self.processed_frames) - 1:
            self.current_index += 1
            self._atualizar_visualizacao()

    # ── Exibição ──────────────────────────────────────────────────
    def _atualizar_visualizacao(self):
        total = len(self.processed_frames)
        if total == 0:
            self._exibir_placeholder()
            return

        frame_bgr = self.processed_frames[self.current_index]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        canvas    = cv2.resize(frame_rgb, (DISPLAY_W, DISPLAY_H))
        img_tk    = ImageTk.PhotoImage(image=Image.fromarray(canvas))
        self.preview_label.imgtk = img_tk
        self.preview_label.configure(image=img_tk)

        self.lbl_nav.config(text=f"{self.current_index + 1} / {total}")
        self._atualizar_botoes_nav()

    def _atualizar_botoes_nav(self):
        total = len(self.processed_frames)

        if total == 0 or self.current_index == 0:
            self.btn_anterior.config(state=tk.DISABLED, bg="#7f8c8d")
        else:
            self.btn_anterior.config(state=tk.NORMAL, bg="#2980b9")

        if total == 0 or self.current_index == total - 1:
            self.btn_proximo.config(state=tk.DISABLED, bg="#7f8c8d")
        else:
            self.btn_proximo.config(state=tk.NORMAL, bg="#2980b9")

    def _exibir_placeholder(self):
        placeholder = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
        cv2.putText(
            placeholder, "Nenhuma imagem processada",
            (60, DISPLAY_H // 2), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (100, 100, 100), 2
        )
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(placeholder))
        self.preview_label.imgtk = img_tk
        self.preview_label.configure(image=img_tk)
        self.lbl_nav.config(text="0 / 0")
        self.btn_anterior.config(state=tk.DISABLED, bg="#7f8c8d")
        self.btn_proximo.config(state=tk.DISABLED, bg="#7f8c8d")