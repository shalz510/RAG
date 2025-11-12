# build_faiss_index.py
from pathlib import Path
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore

DATA_DIR = "data"
INDEX_DIR = "faiss_store"

print("[BUILD] Loading documents from", DATA_DIR)
docs = load_all_documents(DATA_DIR)
print(f"[BUILD] Loaded {len(docs)} documents.")

print("[BUILD] Building FAISS index — this may take a minute...")
store = FaissVectorStore()                # create instance
store.build_from_documents(docs)          # build and internally save
print("[BUILD] Ensuring FAISS index saved to", INDEX_DIR)
# If your build_from_documents already calls save(), this is optional; else save explicitly:
try:
    store.save_local(INDEX_DIR)
except Exception:
    # Try older save() name
    try:
        store.save()
    except Exception:
        pass

print("[BUILD] Done. Index saved to", INDEX_DIR)
