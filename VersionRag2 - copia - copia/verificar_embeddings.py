import chromadb
import os

# --- CONFIGURACIÓN ---
RUTA_CHROMA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chroma_db"))
COLLECTION_NAME = "casos_derma_ext"

# --- CONECTAR A CHROMADB ---
client = chromadb.PersistentClient(path=RUTA_CHROMA)

# --- ACCEDER A LA COLECCIÓN ---
try:
    collection = client.get_collection(name=COLLECTION_NAME)
    count = collection.count()
    print(f"✅ Total de documentos en la colección '{COLLECTION_NAME}': {count}")
except Exception as e:
    print(f"❌ Error: {e}")
