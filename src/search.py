# at top of src/search.py
import os
from dotenv import load_dotenv
load_dotenv()

from src.vectorstore import FaissVectorStore

# Try to import Groq and OpenAI clients (optional)
_groq_available = False
_openai_available = False
try:
    from langchain_groq import ChatGroq
    _groq_available = True
except Exception:
    _groq_available = False

try:
    from openai import OpenAI
    _openai_available = True
except Exception:
    _openai_available = False

class RAGSearch:
    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", llm_model: str = "llama-3.1-8b-instant"):
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        # Load or build vectorstore
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from src.data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        # LLM init: read keys from environment
        groq_api_key = os.getenv("GROQ_API_KEY")  # will be None if not set
        openai_api_key = os.getenv("OPENAI_API_KEY")

        self.llm_provider = None
        self.llm = None

        if groq_api_key and _groq_available:
            try:
                self.llm = ChatGroq(groq_api_key=groq_api_key, model_name=llm_model)
                self.llm_provider = "groq"
                print(f"[INFO] Groq LLM initialized: {llm_model}")
            except Exception as e:
                print("[WARN] Failed to init Groq LLM:", e)

        if self.llm is None and openai_api_key and _openai_available:
            try:
                self.llm = OpenAI(api_key=openai_api_key)
                self.llm_provider = "openai"
                print("[INFO] OpenAI client initialized.")
            except Exception as e:
                print("[WARN] Failed to init OpenAI client:", e)

        if self.llm is None:
            print("[WARN] No LLM available — RAG will only return retrieved documents.")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        #... keep your existing retrieval code, but handle LLM absence
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r.get("metadata")]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."

        if self.llm_provider == "groq":
            prompt = f"Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"
            response = self.llm.invoke([prompt])
            return response.content
        elif self.llm_provider == "openai":
            # simple OpenAI chat call (adjust to your client usage)
            prompt = f"Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"
            resp = self.llm.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role":"user","content":prompt}],
                max_tokens=512
            )
            return resp.choices[0].message.content.strip()
        else:
            # No LLM: return retrieved context as summary fallback
            return context[:4000]
