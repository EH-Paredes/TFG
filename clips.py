import gc
import sys
import os
import subprocess
import json
import re
from collections import Counter
import pandas as pd
import yt_dlp
import torch
import datetime 
from faster_whisper import WhisperModel

# =========================
# CONFIGURACIÓN
# =========================
MODEL = "mistral:7b"
BLOCK_SIZE = 300        # 5 min
SUBWINDOW = 60          # 1 min
STEP = 30               # solape
MAX_CLIPS = 6
MAX_DUR = 90


# =========================
# 1. DESCARGAR VÍDEO
# =========================

def descargar_video(url, carpeta_vod, vod_id):
    ruta_video = os.path.join(carpeta_vod, f"{vod_id}.mp4")
    
    if os.path.exists(ruta_video):
        print(f"Vídeo ya existe: {ruta_video}, saltando descarga.")
        return ruta_video

    ydl_opts = {
        "format": "best[height<=720]",
        "outtmpl": ruta_video,
        "noplaylist": True,
        "merge_output_format": "mp4",
        "retries": 10,
        "fragment_retries": 10,
        "socket_timeout": 30,
        "continuedl": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        print(f"Descargando vídeo: {url}")
        ydl.download([url])
        
    return ruta_video


# =========================
# 2. DESCARGAR Y FORMATEAR CHAT
# =========================

def descargar_chat(url, carpeta_vod, vod_id):
    csv_path = os.path.join(carpeta_vod, "dataset_chat_windows.csv")
    json_path = os.path.join(carpeta_vod, "chat_raw.json")
    
    if os.path.exists(csv_path):
        print(f"El chat ya existe en {csv_path}, saltando descarga.")
        return csv_path

    print(f"Descargando chat...")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cli_path = os.path.join(base_dir, "TwitchDownloaderCLI.exe")
    
    if not os.path.exists(cli_path):
        print("ERROR: No se encuentra TwitchDownloaderCLI.exe")
        return None
        
    comando = [
        cli_path,
        "chatdownload",
        "--id", vod_id,
        "--output", json_path
    ]
    
    try:
        subprocess.run(comando, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        
        with open(json_path, "r", encoding="utf-8") as f:
            chat_data = json.load(f)
            
        mensajes_brutos = []
        for c in chat_data.get("comments", []):
            mensajes_brutos.append({
                "time": c.get("content_offset_seconds", 0),
                "user": c.get("commenter", {}).get("display_name", "Unknown"),
                "text": c.get("message", {}).get("body", "")
            })
        
        if not mensajes_brutos:
            print("El JSON del chat está vacío.")
            return None

        print(f"¡Descarga terminada! Total: {len(mensajes_brutos)} mensajes. Procesando analíticas...")

        df = pd.DataFrame(mensajes_brutos)
        window_size = 10
        max_time = int(df['time'].max()) + window_size
        bins = range(0, max_time + window_size, window_size)
        
        df['window'] = pd.cut(df['time'], bins=bins, right=False)
        stop_words = {"el", "la", "los", "las", "un", "una", "y", "o", "pero", "si", "no", "a", "de", "en", "por", "para", "con", "que", "es", "del", "lo", "se", "me", "te", "su", "al", "q", "the", "is", "of", "and", "in", "to", "it"}
        
        resultados = []
        
        for intervalo, grupo in df.groupby('window', observed=False):
            start = float(intervalo.left)
            end = float(intervalo.right)
            msg_count = len(grupo)
            
            if msg_count == 0:
                resultados.append({
                    "window_start": start, "window_end": end, "msg_count": 0,
                    "msg_per_sec": 0.0, "unique_users": 0, "top_words": ""
                })
                continue
                
            msg_per_sec = msg_count / window_size
            unique_users = grupo['user'].nunique()
            
            texto_unido = " ".join(grupo['text'].astype(str).tolist()).lower()
            palabras = re.findall(r'\b[a-z0-9áéíóúüñ]+\b', texto_unido)
            palabras_limpias = [p for p in palabras if p not in stop_words and len(p) > 2]
            
            top_3 = [word for word, count in Counter(palabras_limpias).most_common(3)]
            
            resultados.append({
                "window_start": start, "window_end": end, "msg_count": msg_count,
                "msg_per_sec": round(msg_per_sec, 2), "unique_users": unique_users,
                "top_words": ", ".join(top_3)
            })
            
        df_final = pd.DataFrame(resultados)

        # 1. Calculamos la Media Móvil Simple (SMA) con ventana de 5 (50 segundos)
        ventana_sma = 30
        df_final['SMA'] = df_final['msg_count'].rolling(window=ventana_sma, min_periods=1).mean()
        
        # 2. Calculamos la desviación típica móvil
        df_final['std_movil'] = df_final['msg_count'].rolling(window=ventana_sma, min_periods=1).std()
        df_final['std_movil'] = df_final['std_movil'].fillna(0) # Evitar NaNs
        
        # 3. Calculamos el Z-score asegurando que no dividimos por cero
        df_final['z_score'] = df_final.apply(
            lambda x: (x['msg_count'] - x['SMA']) / x['std_movil'] if x['std_movil'] > 0 else 0, axis=1
        )
        
        # Redondear para limpiar el CSV
        df_final['SMA'] = df_final['SMA'].round(2)
        df_final['z_score'] = df_final['z_score'].round(2)
        # ------------------------------------------------------



        df_final.to_csv(csv_path, index=False)
        print(f"Archivo CSV guardado correctamente.")
        
        ## os.remove(json_path)
        return csv_path

    except Exception as e:
        print(f"Error crítico en Python al procesar el chat: {e}")
        return None


# =========================
# 3. EXTRAER AUDIO
# =========================

def extraer_audio(ruta_video):
    ruta_audio = os.path.splitext(ruta_video)[0] + ".wav"

    if os.path.exists(ruta_audio):
        print(f"Audio ya existe: {ruta_audio}, saltando extracción.")
        return ruta_audio

    print(f"Extrayendo audio de: {ruta_video}")
    comando = [
        "ffmpeg", "-i", ruta_video, "-ar", "48000", "-ac", "1", ruta_audio
    ]

    try:
        subprocess.run(comando, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print("Audio extraído correctamente.")
        return ruta_audio
    except subprocess.CalledProcessError:
        print("Error al extraer el audio usando FFmpeg.")
        return None


# =========================
# 4. TRANSCRIBIR AUDIO
# =========================

def transcribir_audio(ruta_audio, modelo):
    salida_txt = os.path.splitext(ruta_audio)[0] + ".txt"

    if os.path.exists(salida_txt):
        print(f"Transcripción ya existe: {salida_txt}, saltando.")
        return salida_txt

    print(f"Transcribiendo audio: {ruta_audio}")
    segments, info = modelo.transcribe(
        ruta_audio,
        task="transcribe",
        vad_filter=True
    )
    
    print(f"Idioma detectado: {info.language} (Precisión: {info.language_probability:.2f})")
    
    with open(salida_txt, "w", encoding="utf-8") as f:
        for segment in segments:
            inicio = round(segment.start, 2)
            fin = round(segment.end, 2)
            texto = segment.text.strip()
            f.write(f"[{inicio} --> {fin}] {texto}\n")
            
    print("Transcripción completada.")
    return salida_txt


# =========================
# 5. DETECCIÓN DE CLIPS (OLLAMA)
# =========================

def cargar_transcripcion(ruta_txt):
    segmentos = []
    if not os.path.exists(ruta_txt):
        return segmentos

    with open(ruta_txt, encoding="utf-8") as f:
        for linea in f:
            m = re.match(r"\[(\d+\.\d+) --> (\d+\.\d+)\] (.+)", linea.strip())
            if m:
                segmentos.append({
                    "start": float(m.group(1)),
                    "end": float(m.group(2)),
                    "text": m.group(3)
                })
    return segmentos

def cargar_chat_df(ruta_csv):
    if not os.path.exists(ruta_csv):
        return None
    return pd.read_csv(ruta_csv)

def dividir_bloques(duracion):
    bloques = []
    start = 0
    while start < duracion:
        end = start + BLOCK_SIZE
        bloques.append((start, end))
        start = end
    return bloques

def subventanas(start, end):
    ventanas = []
    s = start
    while s < end:
        ventanas.append((s, s + SUBWINDOW))
        s += STEP
    return ventanas

def texto_bloque(transcripcion, start, end):
    segmentos = [
        f"[{s['start']:.2f} --> {s['end']:.2f}] {s['text']}"
        for s in transcripcion
        if not (s["end"] < start or s["start"] > end)
    ]
    return "\n".join(segmentos)[:4000]

def chat_bloque(df, start, end):
    if df is None:
        return ""
    bloque = df[(df["window_start"] >= start) & (df["window_end"] <= end)]
    if bloque.empty:
        return ""
    
    lineas = []
    for _, fila in bloque.iterrows():
        lineas.append(
            f"[{fila['window_start']:.0f}s-{fila['window_end']:.0f}s] "
            f"Msgs: {fila.get('msg_count', 0)} | "
            f"Users: {fila.get('unique_users', 0)} | "
            f"Top Words: {fila.get('top_words', '')}"
        )
    return "\n".join(lineas)[:2000]

def anclar_a_whisper(start_llm, end_llm, transcripcion):
    if not transcripcion:
        return start_llm, end_llm
    segmento_inicio = min(transcripcion, key=lambda x: abs(x["start"] - start_llm))
    segmento_fin = min(transcripcion, key=lambda x: abs(x["end"] - end_llm))
    return segmento_inicio["start"], segmento_fin["end"]

def llamar_ollama(audio, chat):
    prompt = f"""
You are an expert highlight detector.

Transcript:
{audio}

Chat:
{chat}

Each transcript line has format:
[start --> end] text

STRICT RULES:
- You MUST use ONLY timestamps from the transcript
- DO NOT invent timestamps
- Start must match a segment start
- End must match a segment end

CLIP RULES:
- Duration: 20–60 seconds preferred
- Maximum: 90 seconds
- Avoid always using maximum duration
- Clips MUST NOT cut sentences
- Clips MUST start and end naturally

SELECTION RULES:
Select ONLY if:
- Exciting moment
- Funny moment
- Important moment
- High chat activity supports it

If unsure, return []

OUTPUT JSON ONLY:
[
  {{
    "start": number,
    "end": number,
    "reason": "short reason"
  }}
]
"""
    result = subprocess.run(
        ["ollama", "run", MODEL],
        input=prompt.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    salida = result.stdout.decode("utf-8", errors="ignore")
    try:
        inicio = salida.index("[")
        fin = salida.rindex("]") + 1
        return json.loads(salida[inicio:fin])
    except:
        return []

def ya_existe(clip, lista, margen=5):
    for c in lista:
        if abs(c["start"] - clip["start"]) < margen:
            return True
    return False

def eliminar_solapados(clips, iou_threshold=0.3):
    clips = sorted(clips, key=lambda x: x["start"])
    resultado = []
    for clip in clips:
        solapa = False
        for r in resultado:
            inter = min(clip["end"], r["end"]) - max(clip["start"], r["start"])
            if inter <= 0: continue
            union = max(clip["end"], r["end"]) - min(clip["start"], r["start"])
            if (inter / union) > iou_threshold:
                solapa = True
                break
        if not solapa:
            resultado.append(clip)
    return resultado

def fallback_chat(df_chat):
    if df_chat is None or df_chat.empty:
        return None
    fila = df_chat.sort_values("msg_per_sec", ascending=False).iloc[0]
    return {
        "start": float(fila["window_start"]),
        "end": float(fila["window_end"]),
        "reason": "Mayor actividad chat"
    }

def procesar_clips(carpeta_vod, ruta_txt, ruta_csv, modo_filtrado):
    salida_path = os.path.join(carpeta_vod, "clips_detectados.json")

    if os.path.exists(salida_path):
        print(f"Los clips ya fueron detectados: {salida_path}")
        return salida_path

    print("Preparando datos para Ollama...")
    
    transcripcion = cargar_transcripcion(ruta_txt)
    df_chat = cargar_chat_df(ruta_csv)
    duracion = transcripcion[-1]["end"] if transcripcion else 0

    bloques = dividir_bloques(duracion)
    candidatos = []

    total_ventanas = sum(len(subventanas(b[0], b[1])) for b in bloques)
    procesadas = 0
    analizadas_por_llm = 0

    umbral_mensajes = 0
    if modo_filtrado == "inteligente":
        print(f"MODO INTELIGENTE ACTIVADO: Filtrando usando Media Móvil (SMA) y Z-score")
    else:
        print("MODO NORMAL ACTIVADO: Analizando el 100% del vídeo.")

    print("Iniciando análisis...\n")

    for b_start, b_end in bloques:
        for s_start, s_end in subventanas(b_start, b_end):
            procesadas += 1
            
            if df_chat is not None and not df_chat.empty:
                bloque_chat = df_chat[(df_chat["window_start"] >= s_start) & (df_chat["window_end"] <= s_end)]
                mensajes_en_ventana = bloque_chat["msg_count"].sum()
                max_z_score = bloque_chat["z_score"].max() if "z_score" in bloque_chat.columns else 0
            else:
                mensajes_en_ventana = 0
                max_z_score = 0
            
            print(f"\rFragmento {procesadas}/{total_ventanas} | {s_start:.0f}s-{s_end:.0f}s | Chat: {mensajes_en_ventana} msgs      ", end="", flush=True)

            if modo_filtrado == "inteligente" and max_z_score <= 1.5:
                continue

            audio = texto_bloque(transcripcion, s_start, s_end)
            if not audio.strip():
                continue

            chat = chat_bloque(df_chat, s_start, s_end)
            clips = llamar_ollama(audio, chat)
            analizadas_por_llm += 1

            for clip in clips:
                try:
                    start_llm = float(clip["start"])
                    end_llm = float(clip["end"])

                    start, end = anclar_a_whisper(start_llm, end_llm, transcripcion)
                    dur = end - start

                    if dur < 20: continue
                    if dur > MAX_DUR: end = start + MAX_DUR

                    nuevo = {"start": start, "end": end, "reason": clip.get("reason", "")}
                    if not ya_existe(nuevo, candidatos):
                        candidatos.append(nuevo)
                except:
                    continue

    print(f"\n\nAnálisis completado. Ollama procesó {analizadas_por_llm} de {total_ventanas} fragmentos posibles.")

    if not candidatos:
        clip_fb = fallback_chat(df_chat)
        if clip_fb:
            finales = [clip_fb]
        else:
            finales = [{"start": duracion/2 - 30, "end": duracion/2 + 30, "reason": "Fallback centro"}]
    else:
        candidatos = [c for c in candidatos if 0 <= c["start"] < duracion and 0 < c["end"] <= duracion]
        candidatos = eliminar_solapados(candidatos)
        candidatos.sort(key=lambda x: (x["end"] - x["start"]))
        finales = candidatos[:MAX_CLIPS]

    with open(salida_path, "w", encoding="utf-8") as f:
        json.dump(finales, f, indent=4)

    print(f"Se han guardado {len(finales)} clips en {salida_path}")
    return salida_path


# =========================
# 6. RECORTAR CLIPS (FFMPEG)
# =========================
def recortar_video(video_in, start, end, salida_out):
    duracion = end - start
    comando = [
        "ffmpeg", "-y", "-ss", str(start), "-i", video_in, "-t", str(duracion),
        "-c:v", "libx264", "-preset", "fast", "-c:a", "aac", salida_out
    ]
    subprocess.run(comando, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def generar_clips_finales(carpeta_vod, ruta_video):
    json_path = os.path.join(carpeta_vod, "clips_detectados.json")
    
    if not os.path.exists(json_path):
        return

    with open(json_path, "r", encoding="utf-8") as f:
        try:
            clips = json.load(f)
        except json.JSONDecodeError:
            print(f"Error al leer el JSON de clips.")
            return

    if not clips:
        print(f"No hay clips en el JSON. Saltando.")
        return

    print(f"Recortando {len(clips)} clips físicamente desde {os.path.basename(ruta_video)}...")

    for i, clip in enumerate(clips, start=1):
        start = clip.get("start")
        end = clip.get("end")
        
        if start is None or end is None:
            continue
            
        nombre_clip = f"clip{i}.mp4"
        ruta_clip = os.path.join(carpeta_vod, nombre_clip)
        
        if os.path.exists(ruta_clip):
            print(f"{nombre_clip} ya existe. Saltando.")
            continue
        
        recortar_video(ruta_video, start, end, ruta_clip)
        print(f"Generado {nombre_clip} ({start:.2f}s -> {end:.2f}s)")
    print("¡Todos los recortes finalizados!")


# =========================
# MAIN PIPELINE
# =========================
def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Uso: python app.py videos.txt [0|1]")
        print("   0 -> Modo Normal (100% del vídeo)")
        print("   1 -> Modo Inteligente (Omite zonas muertas)")
        sys.exit(1)

    lista_archivo = sys.argv[1]
    
    modo_seleccionado = "inteligente"
    if len(sys.argv) == 3:
        if sys.argv[2] == "0":
            modo_seleccionado = "normal"
        elif sys.argv[2] == "1":
            modo_seleccionado = "inteligente"
        else:
            print("Parámetro incorrecto. Usa 0 (Normal) o 1 (Inteligente).")
            sys.exit(1)

    try:
        with open(lista_archivo, "r", encoding="utf-8") as f:
            urls = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"No se encontró el archivo: {lista_archivo}")
        sys.exit(1)

    # Ya no cargamos Whisper aquí fuera para ahorrar memoria desde el principio
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for url in urls:
        vod_id = url.split("/")[-1].split("?")[0]
        carpeta_vod = os.path.join(base_dir, vod_id)
        os.makedirs(carpeta_vod, exist_ok=True)

        print("\n==================================================")
        print(f" PROCESANDO VOD: {vod_id}")
        print("==================================================\n")

        try:
            ruta_video = descargar_video(url, carpeta_vod, vod_id)
            ruta_csv = descargar_chat(url, carpeta_vod, vod_id)
            
            if ruta_video:
                ruta_audio = extraer_audio(ruta_video)
                if ruta_audio:
                    # --- GESTIÓN DE MEMORIA PARA WHISPER ---
                    ruta_txt = os.path.join(carpeta_vod, f"{vod_id}.txt")
                    
                    if not os.path.exists(ruta_txt):
                        print("Cargando Whisper 'large-v2' en la GPU...")
                        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
                        compute_type = "float16" if dispositivo == "cuda" else "int8"
                        
                        # Cargamos el modelo justo antes de usarlo
                        modelo_whisper = WhisperModel("large-v2", device=dispositivo, compute_type=compute_type)
                        
                        ruta_txt = transcribir_audio(ruta_audio, modelo_whisper)
                        
                        print("Limpiando Whisper de la memoria GPU para dejar sitio a Ollama...")
                        del modelo_whisper
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                    else:
                        print(f"Transcripción ya existe: {ruta_txt}, saltando carga de Whisper.")
                    
                    # --- PROCESAMIENTO CON OLLAMA ---
                    if ruta_txt and ruta_csv:
                        # Ahora Ollama tiene los 12GB de la RTX 3060 libres para Qwen 3
                        procesar_clips(carpeta_vod, ruta_txt, ruta_csv, modo_seleccionado)
                        generar_clips_finales(carpeta_vod, ruta_video)
                        
        except Exception as e:
            print(f"Fallo general con el VOD {vod_id}: {e}")

    print("\nLOS VÍDEOS HAN SIDO PROCESADOS CON ÉXITO.")

if __name__ == "__main__":
    main()