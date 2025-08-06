import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "modelo")))

import chromadb
from sentence_transformers import SentenceTransformer
from ollama_client import generar_respuesta_llm

# --- CONFIGURACIÓN ---
CHROMA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))
COLLECTION_NAME = "casos_derma"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
USAR_OLLAMA = True  # Cambia a False si no quieres usar LLM

# --- INICIALIZAR CLIENTE DE CHROMADB ---
chroma_client = chromadb.Client(chromadb.config.Settings(persist_directory=CHROMA_DIR))
collection = chroma_client.get_collection(name=COLLECTION_NAME)

# --- CARGAR MODELO DE EMBEDDINGS ---
embedding_model = SentenceTransformer(EMBEDDING_MODEL)


# --- FUNCIÓN PARA FORMATEAR LA RESPUESTA DEL CSV ---
def formatear_respuesta(resultados):
    documentos = resultados["documents"][0]

    respuestas = []
    for doc in documentos:
        motivo = doc.get("motivo_consulta", "")
        cie10 = doc.get("cie_10", "N/A")
        nombre_cie10 = doc.get("nombre_cie_10", "")
        tratamiento = doc.get("tratamiento", "")
        contraindicaciones = doc.get("contraindicaciones", "")

        respuesta = f"""
🧾 <b>Código CIE-10:</b> {cie10} ({nombre_cie10})  
<b>Posible tratamiento:</b> {tratamiento}  
<b>Contraindicaciones:</b> {contraindicaciones}  
"""
        respuestas.append(respuesta.strip())

    return "<br><br>".join(respuestas)


# --- FUNCIÓN PARA BUSCAR LA RESPUESTA ---
def buscar_respuesta(motivo):
    # Realizar la consulta semántica
    resultados = collection.query(
        query_texts=[motivo],
        n_results=3
    )

    if resultados and resultados['documents'][0]:
        return formatear_respuesta(resultados)

    # 🚫 Validar si no es dermatológico
    motivo_minuscula = motivo.lower()
    palabras_dermatologicas = [
        "piel", "acné", "dermatitis", "mancha", "erupción", "lesión",
        "granitos", "sarpullido", "psoriasis", "eccema", "melasma",
        "rosácea", "alopecia", "urticaria", "lunares", "ampolla", "dermatología"
    ]

    if not any(palabra in motivo_minuscula for palabra in palabras_dermatologicas):
        return "⚠️ Lo siento, solo puedo proporcionar información relacionada con condiciones dermatológicas."

    # Si no encontró resultados pero es un motivo dermatológico, usa LLM (si está activado)
    if USAR_OLLAMA:
        return generar_respuesta_llm(motivo)

    return "⚠️ No se encontró información relacionada en la base de datos."

