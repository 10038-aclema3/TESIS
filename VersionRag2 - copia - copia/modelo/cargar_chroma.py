import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import os

# --- CONFIGURACIÓN ---
ARCHIVO_XLSX = os.path.join("data", "SINTOMAS_CIE10.xlsx")
RUTA_CHROMA = "./chroma_db"
COLLECTION_NAME = "casos_derma_ext"

# --- CARGA DEL EXCEL ---
print("📥 Cargando datos desde el archivo XLSX...")
df = pd.read_excel(ARCHIVO_XLSX)

# --- VALIDACIÓN DE COLUMNAS NECESARIAS ---
columnas_necesarias = {
    "motivo_consulta", "cie_10", "nombre_cie_10",
    "tratamiento", "posible_tratamiento",
    "contraindicaciones", "zona_afectada",
    "edad_aproximada", "sexo",
    "frecuencia_episodios", "intensidad"
}

if not columnas_necesarias.issubset(df.columns):
    faltantes = columnas_necesarias - set(df.columns)
    raise ValueError(f"❌ Faltan columnas en el archivo: {faltantes}")

# --- CARGA DEL MODELO DE EMBEDDINGS ---
print("🧠 Generando embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")
textos = df["motivo_consulta"].astype(str).tolist()
embeddings = model.encode(textos).tolist()

# --- INICIALIZAR CHROMA CLIENT ---
client = chromadb.PersistentClient(path=RUTA_CHROMA)

# --- ELIMINAR COLECCIÓN ANTERIOR (si existe) ---
try:
    client.delete_collection(name=COLLECTION_NAME)
    print(f"🗑️ Colección '{COLLECTION_NAME}' eliminada.")
except:
    print(f"ℹ️ Colección '{COLLECTION_NAME}' no existía.")

# --- CREAR NUEVA COLECCIÓN ---
collection = client.create_collection(name=COLLECTION_NAME)
print(f"✅ Nueva colección '{COLLECTION_NAME}' creada.")

# --- INSERTAR DATOS EN CHROMADB ---
print("📌 Insertando registros en ChromaDB...")
for i, row in df.iterrows():
    texto = row["motivo_consulta"]

    metadata = {
        "cie_10": row["cie_10"],
        "nombre_cie_10": row["nombre_cie_10"],
        "tratamiento": row["tratamiento"],
        "posible_tratamiento": row["posible_tratamiento"],
        "contraindicaciones": row["contraindicaciones"],
        "zona_afectada": row["zona_afectada"],
        "edad_aproximada": row["edad_aproximada"],
        "sexo": row["sexo"],
        "frecuencia_episodios": row["frecuencia_episodios"],
        "intensidad": row["intensidad"]
    }

    collection.add(
        documents=[texto],
        ids=[f"caso_{i}"],
        embeddings=[embeddings[i]],
        metadatas=[metadata]
    )

print(f"✅ {len(df)} documentos cargados exitosamente en ChromaDB.")
