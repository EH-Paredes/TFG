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
from faster_whisper import WhisperModel

# =========================
# CONFIGURACIÓN
# =========================
MODEL = "mistral"     
BLOCK_SIZE = 300        # 5 min
SUBWINDOW = 60          # 1 min
GAP_MERGE = 10.0        # Si dos clips están a menos de x seg de diferencia se unen 
FADE_DURATION = 0.5     # Duración del fundido a negro (en segundos)


# =========================
# 1. DESCARGAR VÍDEO
# =========================

def descargar_video(url, carpeta_vod, vod_id):
    ruta_video = os.path.join(carpeta_vod, f"{vod_id}.mp4")
    if os.path.exists(ruta_video):
        print(f"Vídeo ya existe: {ruta_video}, saltando descarga.")
        return ruta_video

    ydl_opts = {
        "format": "best[height<=720]", "outtmpl": ruta_video,
        "noplaylist": True, "merge_output_format": "mp4",
        "retries": 10, "fragment_retries": 10, "socket_timeout": 30, "continuedl": True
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
        return csv_path

    print(f"Descargando chat...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cli_path = os.path.join(base_dir, "TwitchDownloaderCLI.exe")
    comando = [cli_path, "chatdownload", "--id", vod_id, "--output", json_path]
    
    try:
        subprocess.run(comando, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        with open(json_path, "r", encoding="utf-8") as f:
            chat_data = json.load(f)
            
        mensajes_brutos = [{"time": c.get("content_offset_seconds", 0), "user": c.get("commenter", {}).get("display_name", "Unknown"), "text": c.get("message", {}).get("body", "")} for c in chat_data.get("comments", [])]
        if not mensajes_brutos: return None

        df = pd.DataFrame(mensajes_brutos)
        window_size = 10
        bins = range(0, int(df['time'].max()) + window_size + window_size, window_size)
        df['window'] = pd.cut(df['time'], bins=bins, right=False)
        
        stop_words = {"el", "la", "los", "las", "un", "una", "y", "o", "pero", "si", "no", "a", "de", "en", "por", "para", "con", "que", "es", "del", "lo", "se", "me", "te", "su", "al"}
        resultados = []
        for intervalo, grupo in df.groupby('window', observed=False):
            if len(grupo) == 0:
                resultados.append({"window_start": float(intervalo.left), "window_end": float(intervalo.right), "msg_count": 0, "msg_per_sec": 0.0, "unique_users": 0, "top_words": ""})
                continue
            palabras = re.findall(r'\b[a-z0-9áéíóúüñ]+\b', " ".join(grupo['text'].astype(str).tolist()).lower())
            top_3 = [w for w, c in Counter([p for p in palabras if p not in stop_words and len(p) > 2]).most_common(3)]
            resultados.append({"window_start": float(intervalo.left), "window_end": float(intervalo.right), "msg_count": len(grupo), "msg_per_sec": round(len(grupo)/10, 2), "unique_users": grupo['user'].nunique(), "top_words": ", ".join(top_3)})
            
        df_final = pd.DataFrame(resultados)

        # --- CÁLCULO DE MEDIA MÓVIL Y Z-SCORE ---
        ventana_sma = 30 # 30 ventanas de 10s = 5 minutos de historial
        df_final['SMA'] = df_final['msg_count'].rolling(window=ventana_sma, min_periods=1).mean()
        
        df_final['std_movil'] = df_final['msg_count'].rolling(window=ventana_sma, min_periods=1).std()
        df_final['std_movil'] = df_final['std_movil'].fillna(0) # Evitar NaNs
        
        df_final['z_score'] = df_final.apply(
            lambda x: (x['msg_count'] - x['SMA']) / x['std_movil'] if x['std_movil'] > 0 else 0, axis=1
        )
        
        df_final['SMA'] = df_final['SMA'].round(2)
        df_final['z_score'] = df_final['z_score'].round(2)
        # ----------------------------------------

        df_final.to_csv(csv_path, index=False)
        os.remove(json_path)
        return csv_path
    except Exception as e:
        print(f"Error descargando el chat: {e}")
        return None

# =========================
# 3. EXTRAER AUDIO
# =========================

def extraer_audio(ruta_video):
    ruta_audio = os.path.splitext(ruta_video)[0] + ".wav"
    if os.path.exists(ruta_audio): return ruta_audio
    print(f"Extrayendo audio...")
    subprocess.run(["ffmpeg", "-i", ruta_video, "-ar", "48000", "-ac", "1", ruta_audio], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ruta_audio

# =========================
# 4. TRANSCRIBIR AUDIO
# =========================

def transcribir_audio(ruta_audio, modelo):
    salida_txt = os.path.splitext(ruta_audio)[0] + ".txt"
    if os.path.exists(salida_txt): return salida_txt
    print(f"Transcribiendo audio (Ignorando silencios)...")
    segments, _ = modelo.transcribe(ruta_audio, task="transcribe", vad_filter=True)
    with open(salida_txt, "w", encoding="utf-8") as f:
        for s in segments: f.write(f"[{round(s.start, 2)} --> {round(s.end, 2)}] {s.text.strip()}\n")
    return salida_txt

# =========================
# 5. RESUMEN
# =========================
def cargar_transcripcion(ruta_txt):
    segmentos = []
    if os.path.exists(ruta_txt):
        with open(ruta_txt, encoding="utf-8") as f:
            for linea in f:
                m = re.match(r"\[(\d+\.\d+) --> (\d+\.\d+)\] (.+)", linea.strip())
                if m: segmentos.append({"start": float(m.group(1)), "end": float(m.group(2)), "text": m.group(3)})
    return segmentos

def texto_bloque(transcripcion, start, end):
    return "\n".join([f"[{s['start']:.2f} --> {s['end']:.2f}] {s['text']}" for s in transcripcion if not (s["end"] < start or s["start"] > end)])[:8000]

def chat_bloque(df, start, end):
    if df is None: return ""
    bloque = df[(df["window_start"] >= start) & (df["window_end"] <= end)]
    return "\n".join([f"[{f['window_start']:.0f}s-{f['window_end']:.0f}s] Msgs: {f.get('msg_count',0)} | Users: {f.get('unique_users',0)}" for _, f in bloque.iterrows()])[:4000]

def anclar_a_whisper(start_llm, end_llm, transcripcion):
    if not transcripcion: return start_llm, end_llm
    inicio = min(transcripcion, key=lambda x: abs(x["start"] - start_llm))["start"]
    fin = min(transcripcion, key=lambda x: abs(x["end"] - end_llm))["end"]
    return inicio, fin

def llamar_ollama_resumen(audio, chat):
    prompt = f"""
You are an expert video editor. Your job is to create a SUMMARY of this stream chunk.

Transcript:
{audio}
Chat:
{chat}

STRICT RULES:
- Select ALL segments where there is engaging talking, action, or high chat activity.
- EXCLUDE dead air, reading quietly, AFK moments, or boring filler.
- DO NOT invent timestamps. Only use timestamps from the transcript.
- Segments must be continuous thoughts (do not cut mid-sentence).

OUTPUT JSON ARRAY ONLY:
[
  {{ "start": number, "end": number }}
]
"""
    result = subprocess.run(["ollama", "run", MODEL], input=prompt.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        salida = result.stdout.decode("utf-8", errors="ignore")
        return json.loads(salida[salida.index("["):salida.rindex("]")+1])
    except: return []

def fusionar_clips_cercanos(clips, gap_max=GAP_MERGE):
    if not clips: return []
    clips.sort(key=lambda x: x["start"])
    fusionados = [clips[0]]
    for actual in clips[1:]:
        ultimo = fusionados[-1]
        if actual["start"] - ultimo["end"] <= gap_max:
            ultimo["end"] = max(ultimo["end"], actual["end"])
        else:
            fusionados.append(actual)
    return fusionados

def procesar_resumen(carpeta_vod, ruta_txt, ruta_csv, modo):
    salida_path = os.path.join(carpeta_vod, "resumen_detectado.json")
    if os.path.exists(salida_path): return salida_path

    print("Analizando contenido para crear el resumen...")
    transcripcion = cargar_transcripcion(ruta_txt)
    df_chat = pd.read_csv(ruta_csv) if ruta_csv and os.path.exists(ruta_csv) else None
    duracion = transcripcion[-1]["end"] if transcripcion else 0

    candidatos = []
    
    start = 0
    while start < duracion:
        end = start + BLOCK_SIZE
        
        # Filtro de Z-Score para evitar escanear partes muertas
        max_z_score = 0
        if df_chat is not None:
            bloque_chat = df_chat[(df_chat["window_start"] >= start) & (df_chat["window_end"] <= end)]
            if not bloque_chat.empty and "z_score" in bloque_chat.columns:
                max_z_score = bloque_chat["z_score"].max()
        
        # Consola interactiva
        print(f"\rEscaneando fragmento {start/60:.0f}m a {end/60:.0f}m | Max Z-Score: {max_z_score:.2f}... ", end="", flush=True)
        
        if modo == "inteligente" and max_z_score <= 1.5:
            start = end
            continue
                
        audio = texto_bloque(transcripcion, start, end)
        if audio.strip():
            clips = llamar_ollama_resumen(audio, chat_bloque(df_chat, start, end))
            for c in clips:
                try:
                    s, e = anclar_a_whisper(float(c["start"]), float(c["end"]), transcripcion)
                    if e - s > 5: # Ignorar clips de menos de 5 segundos
                        candidatos.append({"start": s, "end": e})
                except: pass
        start = end

    print("\nAnálisis completado. Fusionando cortes cercanos...")
    
    finales = fusionar_clips_cercanos(candidatos, GAP_MERGE)
    
    with open(salida_path, "w", encoding="utf-8") as f:
        json.dump(finales, f, indent=4)
    print(f"Se detectaron {len(finales)} bloques clave para el resumen.")
    return salida_path


# =========================
# 6. FUSIONAR VÍDEO FINAL
# =========================
def generar_resumen_final(carpeta_vod, ruta_video):
    json_path = os.path.join(carpeta_vod, "resumen_detectado.json")
    if not os.path.exists(json_path): return
    
    with open(json_path, "r") as f: clips = json.load(f)
    if not clips: return

    archivo_final = os.path.join(carpeta_vod, "Resumen_Final.mp4")
    if os.path.exists(archivo_final):
        print("El Resumen Final ya existe. Saltando.")
        return

    print("Extrayendo partes y aplicando fundidos a negro...")
    archivos_temporales = []
    
    for i, clip in enumerate(clips):
        start = clip["start"]
        end = clip["end"]
        dur = end - start
        tmp_mp4 = os.path.join(carpeta_vod, f"temp_part_{i}.mp4")
        archivos_temporales.append(tmp_mp4)
        
        comando_corte = [
            "ffmpeg", "-y", "-ss", str(start), "-i", ruta_video, "-t", str(dur),
            "-vf", f"fade=t=in:st=0:d={FADE_DURATION},fade=t=out:st={dur-FADE_DURATION}:d={FADE_DURATION}",
            "-af", f"afade=t=in:st=0:d={FADE_DURATION},afade=t=out:st={dur-FADE_DURATION}:d={FADE_DURATION}",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", tmp_mp4
        ]
        print(f"Cortando parte {i+1}/{len(clips)}...")
        subprocess.run(comando_corte, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Uniendo todas las partes...")
    lista_txt = os.path.join(carpeta_vod, "lista_concat.txt")
    with open(lista_txt, "w", encoding="utf-8") as f:
        for tmp in archivos_temporales:
            f.write(f"file '{os.path.basename(tmp)}'\n")

    comando_unir = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lista_txt,
        "-c", "copy", archivo_final
    ]
    subprocess.run(comando_unir, cwd=carpeta_vod, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("Limpiando archivos temporales...")
    for tmp in archivos_temporales:
        if os.path.exists(tmp): os.remove(tmp)
    if os.path.exists(lista_txt): os.remove(lista_txt)

    print(f"¡Resumen creado con éxito! Guardado en: {archivo_final}")


# =========================
# MAIN 
# =========================
def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Uso: python app.py videos.txt [0|1]")
        sys.exit(1)

    lista_archivo = sys.argv[1]
    modo_seleccionado = "inteligente" if len(sys.argv) < 3 or sys.argv[2] == "1" else "normal"

    with open(lista_archivo, "r") as f: urls = [line.strip() for line in f if line.strip()]
    base_dir = os.path.dirname(os.path.abspath(__file__))

    for url in urls:
        vod_id = url.split("/")[-1].split("?")[0]
        carpeta_vod = os.path.join(base_dir, vod_id)
        os.makedirs(carpeta_vod, exist_ok=True)

        print(f"\nPROCESANDO VOD: {vod_id}")
        ruta_video = descargar_video(url, carpeta_vod, vod_id)
        ruta_csv = descargar_chat(url, carpeta_vod, vod_id)
        
        if ruta_video:
            ruta_audio = extraer_audio(ruta_video)
            if ruta_audio:
                ruta_txt = os.path.join(carpeta_vod, f"{vod_id}.txt")
                if not os.path.exists(ruta_txt):
                    modelo_whisper = WhisperModel("large-v2", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
                    ruta_txt = transcribir_audio(ruta_audio, modelo_whisper)
                    del modelo_whisper
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                
                if ruta_txt: 
                    procesar_resumen(carpeta_vod, ruta_txt, ruta_csv, modo_seleccionado)
                    generar_resumen_final(carpeta_vod, ruta_video)
                else:
                    print("Error: No se pudo generar o encontrar la transcripción (ruta_txt).")

    print("\nRESUMEN FINALIZADO")

if __name__ == "__main__":
    main()