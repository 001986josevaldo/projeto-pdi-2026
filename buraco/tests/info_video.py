
#exibir_metadados_completos("C:\Users\pedro\OneDrive - Universidade do Estado de Mato Grosso - UNEMAT\Faculdade\Unemat\8º Semestre\PDI - Processamento de Imagem\Projeto Smart City\Código\projeto-pdi-2026\buraco\assets\samples\images\IMG_7822.MOV")

from pymediainfo import MediaInfo
import re
import sys

def extrair_gps_video(caminho_video):
    try:
        # Força o terminal a aceitar caracteres UTF-8 (evita erros de acentuação/símbolos)
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')

        media_info = MediaInfo.parse(caminho_video)
        geolocalizacao_encontrada = False

        print(f"Analisando: {caminho_video}")
        print("=" * 50)

        for track in media_info.tracks:
            if track.track_type == "General":
                dados = track.to_data()
                
                # 1. Procura pela tag padrão 'xyz' (comum em iPhones)
                if 'xyz' in dados and dados['xyz']:
                    coordenadas = dados['xyz']
                    print(f"[GPS] Coordenadas encontradas (Tag XYZ): {coordenadas}")
                    geolocalizacao_encontrada = True
                    _formatar_link_maps(coordenadas)
                coordenadas=[]
                # 2. Busca preventiva por qualquer campo que mencione GPS ou localização
                for chave, valor in dados.items():
                    if any(termo in chave.lower() for termo in ['gps', 'location', 'latitude', 'longitude']):
                        if chave != 'xyz': 
                            print(f"[INFO] Tag suspeita encontrada -> {chave}: {valor}")
                            geolocalizacao_encontrada = True
                            coordenadas.append(valor)
            
        #print("coordenadas: ", (coordenadas))


        # 1. Isolando a precisão (Índice 0 da lista)
        precisao = float(coordenadas[0])

        # 2. Isolando a string bruta do GPS (Índice 1 da lista)
        string_bruta_gps = coordenadas[1]

        # 3. Fatiando a string do GPS com Regex
        padrao = r'([+-]\d+\.\d+)([+-]\d+\.\d+)([+-]\d+\.\d+)/'
        match = re.match(padrao, string_bruta_gps)

        if match:
            # Convertendo cada pedaço para float
            latitude = float(match.group(1))
            longitude = float(match.group(2))
            altitude = float(match.group(3))
            
            # Prontinho! Variáveis separadas e prontas para o seu projeto de PDI
            print("=== LOCALIZAÇÃO ===")
            print(f"Latitude:  {latitude}")
            print(f"Longitude: {longitude}")
            print(f"Altitude:  {altitude} metros")
            print(f"Precisã:  {precisao} metros")
            
            # Exemplo de uso: Link para o Google Maps
            print(f"\nLink: https://www.google.com/maps/search/?api=1&query={latitude},{longitude}")
        else:
            print("Não foi possível fatiar a string do GPS.")



        if not geolocalizacao_encontrada:
            print("[AVISO] Nenhum dado de geolocalização foi encontrado neste vídeo.")
            print("[DICA] Se o vídeo foi baixado de nuvem ou rede social, os metadados foram limpos.")

    except Exception as e:
        print(f"Erro ao processar o arquivo: {e}")

def _formatar_link_maps(coordenadas_xyz):
    # Ajusta o formato padrão do iPhone (+23.5505-46.6333/) para latitude e longitude separadas
    match = re.match(r'([+-]\d+\.\d+)([+-]\d+\.\d+)', coordenadas_xyz)
    if match:
        lat, lon = match.groups()
        # Gera o link correto de busca do Google Maps
        print(f"[LINK] Google Maps: https://www.google.com/maps?q={lat},{lon}")

# Executa o script apontando para o seu arquivo
caminho_do_video = r"C:\Users\pedro\OneDrive - Universidade do Estado de Mato Grosso - UNEMAT\Faculdade\Unemat\8º Semestre\PDI - Processamento de Imagem\Projeto Smart City\Código\projeto-pdi-2026\buraco\assets\samples\images\IMG_7822.MOV"
extrair_gps_video(caminho_do_video)
