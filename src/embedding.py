# src/embedding.py
"""
Embedding pipeline used by FaissVectorStore.

Provides:
- EmbeddingPipeline(model_name=..., chunk_size=..., chunk_overlap=...)
  - chunk_documents(documents) -> list of chunk Documents (with .page_content)
  - embed_chunks(chunks) -> numpy ndarray

This module is defensive: if langchain's RecursiveCharacterTextSplitter isn't found,
it falls back to a simple splitter.
"""

from typing import List, Any
import numpy as np

# Try to import langchain text splitter (preferred)
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    _have_langchain_splitter = True
except Exception:
    _have_langchain_splitter = False

# SentenceTransformer for embeddings
try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    raise ImportError(
        "sentence-transformers is required. Install it in your venv:\n"
        "uv run python -m pip install sentence-transformers numpy\n"
    ) from e

# LangChain Document shape fallback
class SimpleDoc:
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}

class EmbeddingPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] Loaded embedding model: {model_name}")

    def _simple_split(self, text: str) -> List[str]:
        """A basic fallback splitter that splits on paragraphs and then into fixed-size windows."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        pieces = []
        for p in paragraphs:
            # if paragraph short, keep; else split into windows
            if len(p) <= self.chunk_size:
                pieces.append(p)
            else:
                # sliding window
                start = 0
                while start < len(p):
                    pieces.append(p[start:start+self.chunk_size])
                    start += self.chunk_size - self.chunk_overlap
        return pieces

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Accepts a list of Document-like objects (langchain Document or simple dict)
        and returns a list of chunk-like objects with .page_content attribute.
        """
        chunks = []
        if _have_langchain_splitter:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
            # splitter.split_documents expects langchain Documents; try to pass as-is
            try:
                chunks = splitter.split_documents(documents)
                print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks (langchain splitter).")
                return chunks
            except Exception:
                # fallback to manual splitting if the objects are not compatible
                pass

        # Fallback manual splitting path
        for doc in documents:
            # support both langchain Document and dict-like or raw str
            text = None
            if hasattr(doc, "page_content"):
                text = doc.page_content
            elif isinstance(doc, dict):
                text = doc.get("content") or doc.get("text") or doc.get("page_content")
            elif isinstance(doc, str):
                text = doc
            else:
                # try str()
                text = str(doc)

            for piece in self._simple_split(text):
                chunks.append(SimpleDoc(page_content=piece))
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks (fallback splitter).")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        """
        Expects chunk objects with `.page_content`. Returns numpy ndarray (n_chunks, dim).
        """
        texts = [getattr(c, "page_content", None) or (c.get("content") if isinstance(c, dict) else str(c)) for c in chunks]
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        embeddings = np.asarray(embeddings)
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings
