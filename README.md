
# Smart City — Detecção Automática de Defeitos em Pavimento

*Trilha 2 — Cenário A: Detecção de Buracos*

| Campo             | Informação                                      |
| ----------------- | ------------------------------------------------- |
| *Disciplina*    | Processamento Digital de Imagens (2026/1)         |
| *Instituição* | UNEMAT — Núcleo Universitário de Rondonópolis |
| *Docente*       | Prof. Dr. Carlos Alex Sander J. Gulo              |
| *Grupo 2*       | Josevaldo e Pedro Henrique                        |

## 1. Descrição do Projeto

Este produto de software realiza o *sensoriamento visual contínuo de vias urbanas* para a detecção automática de buracos no asfalto. O sistema segmenta os defeitos detectados, classifica-os por severidade (*Pequeno, **Médio* ou *Grande*) com base na área relativa ao quadro e gera logs georreferenciados para auxiliar na gestão pública municipal.

A interface gráfica (Tkinter) suporta três modos de entrada:

- *Webcam ao vivo* (índice fixo, padrão: /dev/video2)
- *Vídeo de arquivo* (.mp4, .avi, .mov)
- *Imagem estática* (.jpg, .png)

Quando a mídia carregada contém metadados de geolocalização, as coordenadas são exibidas e um mapa OpenStreetMap é renderizado diretamente na UI.

## 2. Pipeline de PDI

O núcleo de processamento utiliza *algoritmos clássicos de PDI* a jusante da captura, conforme exigido pela trilha:

| Etapa               | Técnica                                                                  |
| ------------------- | ------------------------------------------------------------------------- |
| Pré-processamento  | Conversão para tons de cinza + Filtro Gaussiano (redução de ruído)    |
| Realce de contraste | CLAHE — equalização adaptativa por histograma                          |
| Filtragem de bordas | Filtro Bilateral (preserva bordas) + Canny (limiares 25–80)              |
| Perspectiva         | warpPerspective — visão bird's-eye view para precisão de área         |
| Morfologia          | MORPH_CLOSE + Dilatação — fecha contornos e une regiões descontínuas |
| Segmentação       | Extração de contornos (findContours) com seleção por ROI central      |
| Classificação     | Área relativa: > 8% = Grande · 2–8% = Médio · < 2% = Pequeno         |
| Heatmap             | Acumulação de detecções por posição para mapa de incidência        |
| Resultados          | Marcação visual, contadores na UI, log em CSV e coordenadas GPS         |

## 3. Estrutura do Repositório

projeto-pdi-2026/
└── buraco/
    ├── src/
    │   ├── ui/
    │   │   └── ui.py              # Interface gráfica principal
    │   ├── pipeline/
    │   │   ├── pipeline.py        # Orquestra o pipeline de PDI
    │   │   └── geoloc.py          # Extração de GPS (EXIF + ISO 6709)
    │   ├── devices/
    │   │   ├── camera_manager.py  # Gerenciamento de câmera
    │   │   └── webcam_config.py   # Configurações V4L2 (Linux)
    │   └── utils/
    │       └── data_logger.py     # Log de resultados em CSV
    ├── assets/
    │   └── samples/               # Imagens e vídeos de teste
    ├── results/                   # CSVs gerados (FPS e detecções)
    └── requirements.txt


## 4. Instruções de Instalação e Execução

# 1. Clone o repositório

git clone `<url-do-repositorio>`
cd projeto-pdi-2026

# 2. Crie e ative o ambiente virtual

python -m venv venv

# Windows

venv/Scripts/activate

# Linux / Mac

source venv/bin/activate

# 3. Instale as dependências

pip install -r requirements.txt

# 4. Execute o sistema

python main.py

> *Nota Windows:* execute via terminal nativo (cmd ou PowerShell), não via Git Bash, para evitar problemas com caminhos de arquivo.

## 5. Requisitos de Hardware e Software

*Hardware:*

- Câmera fixa (webcam USB ou câmera IP) com resolução mínima de *720p*
- Iluminação adequada do pavimento (o sistema opera em diferentes níveis de luz, mas exige visibilidade da superfície)

*Software:*

- Python 3.10+
- OpenCV, Pillow, NumPy, Requests, pymediainfo (ver requirements.txt)

## 6. Resultados dos Protocolos de Teste

Resumo da validação realizada conforme os protocolos obrigatórios:

| # | Protocolo               | Procedimento                                  | Resultado Esperado                         |
| - | ----------------------- | --------------------------------------------- | ------------------------------------------ |
| 1 | *Iluminação*        | Variação em 3 níveis (baixa, média, alta) | Degradação máxima de 30% no F1-score    |
| 2 | *Oclusão*            | Bloqueio do buraco por 3 segundos             | Retomada da detecção em até 2 segundos  |
| 3 | *FPS*                 | Medição da taxa de quadros por 60 s         | Média estável ≥ 20 FPS                  |
| 4 | *Matriz de Confusão* | Avaliação em 50 amostras rotuladas          | Acurácia mínima de 70%                   |
| 5 | *Falha de Câmera*    | Desconexão física do dispositivo            | Recuperação automática após reconexão |

Os resultados de FPS são salvos automaticamente em results/fps_log_`<timestamp>`.csv ao fechar a aplicação.

## 7. Uso de IA Generativa

Em conformidade com o §7 das diretrizes do projeto:

- *Ferramentas utilizadas:* ChatGPT (Perplexity), GitHub Copilot
- *Aplicações:* Auxílio na estruturação da interface gráfica (Tkinter), depuração de erros de sintaxe no pipeline de morfologia, implementação do módulo de extração de GPS para arquivos .mov (formato ISO 6709 da Apple) e refinamento do sistema de tiles OSM para geração do mapa
- *Declaração:* A equipe declara estar apta a explicar e modificar todos os trechos de código gerados por IA durante a sabatina técnica

## 8. Considerações Éticas (LGPD)

O sistema implementa *anonimização por padrão*. Conforme o §6 do documento, qualquer captura incidental de placas de veículos ou rostos de pedestres em via pública é borrada em tempo real via GaussianBlur aplicado nos 30% superiores do quadro. Não há persistência de dados pessoais sensíveis; apenas o log de eventos (tipo de defeito, severidade e coordenadas) é armazenado localmente.

## 9. Referências

- BRADSKI, G.; KAEHLER, A. *Learning OpenCV: Computer Vision with the OpenCV Library*. O'Reilly Media, 2008.
- CANNY, J. F. A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, v. 8, n. 6, p. 679–698, 1986. DOI: 10.1109/TPAMI.1986.4767851.
- DOUGHERTY, E. R.; LOTUFO, R. A. *Hands-on Morphological Image Processing*. SPIE Press, 2003.
- GONZALEZ, R. C.; WOODS, R. E. *Digital Image Processing*. 4. ed. Pearson, 2018.
- SERRA, J. *Image Analysis and Mathematical Morphology*. Academic Press, 1982.
- SUZUKI, S.; ABE, K. Topological Structural Analysis of Digitized Binary Images by Border Following. *Computer Vision, Graphics, and Image Processing*, v. 30, p. 32–46, 1985.
- *Documentação OpenCV:* https://docs.opencv.org
- *Dataset:* Pothole Image Dataset — Kaggle
