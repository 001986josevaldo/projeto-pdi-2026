from PIL import Image, ImageDraw
from PIL.ExifTags import TAGS, GPSTAGS
import re
import io
import os
import math
import requests


def extrair_gps_exif(caminho_imagem):
    try:
        imagem = Image.open(caminho_imagem)
        exif_data = imagem._getexif()
        if not exif_data:
            return None, None
        gps_info = {}
        for tag_id, valor in exif_data.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag == "GPSInfo":
                for gps_tag_id, gps_valor in valor.items():
                    gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                    gps_info[gps_tag] = gps_valor
        return converter_coordenadas(gps_info)
    except Exception as e:
        print(f"Erro ao ler metadados EXIF: {e}")
        return None, None


def _parse_iso6709(texto):
    """
    Interpreta strings no formato ISO 6709.
    Ex: -16.4600-054.6136+224.266/
    """
    padrao = r'^([+-]\d{1,3}\.\d+)([+-]\d{1,3}\.\d+)'
    match = re.match(padrao, texto.strip())
    if match:
        return round(float(match.group(1)), 6), round(float(match.group(2)), 6)
    return None, None


def _parse_xyz(texto):
    padrao = r'([+-]?\d{1,3}\.\d+)([+-]\d{1,3}\.\d+)'
    match = re.search(padrao, texto)
    if match:
        return round(float(match.group(1)), 6), round(float(match.group(2)), 6)
    return None, None


def extrair_gps_video(caminho_video):
    """
    Extrai GPS de vídeos .MOV/.MP4.
    Prioriza o campo ISO 6709 da Apple (iPhone) via pymediainfo,
    com fallback para busca binária das tags padrão.
    """
    # ── Tentativa 1: pymediainfo (iPhone / Apple QuickTime) ──────
    try:
        from pymediainfo import MediaInfo
        info = MediaInfo.parse(caminho_video)
        for track in info.tracks:
            data = track.to_data()
            for key, val in data.items():
                if val and isinstance(val, str) and re.match(r'[+-]\d{1,3}\.\d+[+-]\d{1,3}\.\d+', val):
                    lat, lon = _parse_iso6709(val)
                    if lat is not None:
                        #print(f"[GPS] Encontrado via pymediainfo ({key}): {lat}, {lon}")
                        return lat, lon
    except Exception as e:
        print(f"[GPS] pymediainfo falhou: {e}")

    # ── Tentativa 2: busca binária nas tags padrão ───────────────
    try:
        tamanho = os.path.getsize(caminho_video)
        chunk   = 2 * 1024 * 1024
        with open(caminho_video, 'rb') as f:
            inicio = f.read(min(chunk, tamanho))
            if tamanho > chunk:
                f.seek(-chunk, 2)
                fim = f.read()
            else:
                fim = b''
        dados = inicio + fim

        for tag in [b'\xa9xyz', b'\xc2\xa9xyz']:
            idx = dados.find(tag)
            if idx != -1:
                trecho_bytes = dados[idx + 4:idx + 60]
                for enc in ('utf-8', 'latin-1'):
                    try:
                        trecho = trecho_bytes.decode(enc, errors='ignore')
                        lat, lon = _parse_xyz(trecho)
                        if lat is not None:
                            return lat, lon
                    except Exception:
                        continue

        idx = dados.find(b'loci')
        if idx != -1:
            trecho = dados[idx + 12:idx + 80].decode('latin-1', errors='ignore')
            lat, lon = _parse_xyz(trecho)
            if lat is not None:
                return lat, lon

    except Exception as e:
        print(f"Erro ao ler metadados do vídeo: {e}")

    return None, None


def converter_coordenadas(gps_info):
    if not gps_info:
        return None, None

    def to_decimal(valores, referencia):
        graus, minutos, segundos = valores
        decimal = float(graus) + float(minutos) / 60 + float(segundos) / 3600
        if referencia in ["S", "W"]:
            decimal *= -1
        return round(decimal, 6)

    try:
        lat = to_decimal(gps_info["GPSLatitude"],  gps_info["GPSLatitudeRef"])
        lon = to_decimal(gps_info["GPSLongitude"], gps_info["GPSLongitudeRef"])
        return lat, lon
    except KeyError:
        return None, None


def formatar_coordenadas(lat, lon):
    if lat is None or lon is None:
        return "📍 Coordenadas não disponíveis"
    return f"📍 Lat: {lat}°  |  Lon: {lon}°"


def _desenhar_pin(draw, cx, cy, cor_pin=(220, 50, 50), cor_borda=(255, 255, 255)):
    r       = 12
    ponta_y = cy
    topo_cy = cy - r * 2 - 4

    shadow_offset = 2
    draw.ellipse(
        [cx - r + shadow_offset, topo_cy - r + shadow_offset,
         cx + r + shadow_offset, topo_cy + r + shadow_offset],
        fill=(0, 0, 0, 80)
    )
    draw.polygon(
        [(cx - r, topo_cy), (cx + r, topo_cy), (cx, ponta_y)],
        fill=cor_pin
    )
    draw.line(
        [(cx - r, topo_cy), (cx, ponta_y), (cx + r, topo_cy)],
        fill=cor_borda, width=2
    )
    draw.ellipse(
        [cx - r, topo_cy - r, cx + r, topo_cy + r],
        fill=cor_pin, outline=cor_borda, width=2
    )
    ri = 5
    draw.ellipse(
        [cx - ri, topo_cy - ri, cx + ri, topo_cy + ri],
        fill=(255, 255, 255)
    )


def gerar_mapa_imagem(lat, lon, zoom=15, largura=300, altura=200):
    try:
        TILE_SIZE = 256

        def deg2tile_float(lat_deg, lon_deg, z):
            lat_r = math.radians(lat_deg)
            n = 2 ** z
            x = (lon_deg + 180.0) / 360.0 * n
            y = (1.0 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2.0 * n
            return x, y

        tx_f, ty_f = deg2tile_float(lat, lon, zoom)
        tile_x     = int(tx_f)
        tile_y     = int(ty_f)
        offset_px  = int((tx_f - tile_x) * TILE_SIZE)
        offset_py  = int((ty_f - tile_y) * TILE_SIZE)

        canvas_size = TILE_SIZE * 3
        canvas      = Image.new("RGBA", (canvas_size, canvas_size))
        headers     = {"User-Agent": "SmartCityUI/1.0"}

        for dy in range(-1, 2):
            for dx in range(-1, 2):
                tx  = tile_x + dx
                ty  = tile_y + dy
                url = f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png"
                try:
                    resp = requests.get(url, headers=headers, timeout=5)
                    if resp.status_code == 200:
                        tile_img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
                        canvas.paste(tile_img, ((dx + 1) * TILE_SIZE, (dy + 1) * TILE_SIZE))
                except Exception:
                    pass

        center_x = TILE_SIZE + offset_px
        center_y = TILE_SIZE + offset_py

        draw = ImageDraw.Draw(canvas, "RGBA")
        _desenhar_pin(draw, cx=center_x, cy=center_y)

        half_w = largura // 2
        half_h = altura  // 2
        left   = max(0, min(center_x - half_w, canvas_size - largura))
        top    = max(0, min(center_y - half_h, canvas_size - altura))

        mapa = canvas.crop((left, top, left + largura, top + altura)).convert("RGB")
        return mapa

    except Exception as e:
        print(f"Erro ao gerar mapa: {e}")
        return None