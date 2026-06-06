"""
rag_engine.py
Core RAG (Retrieval-Augmented Generation) engine for UU ITE Chatbot.
Uses:
  - intfloat/multilingual-e5-large for embeddings
  - FAISS for vector store
  - Groq API (LLaMA 3.3-70b) for answer generation
"""

import os
import re
import pickle
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq


# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"
GROQ_MODEL           = "llama-3.3-70b-versatile"
CHUNK_SIZE           = 512      # characters per chunk
CHUNK_OVERLAP        = 100      # overlap between chunks
TOP_K                = 5        # number of retrieved chunks

FAISS_INDEX_PATH     = "faiss_index.bin"
CHUNKS_STORE_PATH    = "chunks_store.pkl"


# ──────────────────────────────────────────────
# PDF LOADING & CHUNKING
# ──────────────────────────────────────────────
def load_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF, page by page.
    Returns list of {text, source, page}.
    """
    doc = fitz.open(pdf_path)
    pages = []
    source_name = Path(pdf_path).name
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = re.sub(r'\s+', ' ', text).strip()
        if text:
            pages.append({
                "text": text,
                "source": source_name,
                "page": page_num
            })
    doc.close()
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split page texts into overlapping chunks.
    Returns list of {text, source, page, chunk_id}.
    """
    chunks = []
    chunk_id = 0
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"]
                })
                chunk_id += 1
            start += chunk_size - overlap
    return chunks


def load_all_pdfs(pdf_folder: str) -> list[dict]:
    """Load and chunk all PDFs from a folder."""
    folder = Path(pdf_folder)
    all_chunks = []
    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{pdf_folder}'")
    for pdf_path in pdf_files:
        print(f"  📄 Loading: {pdf_path.name}")
        pages = load_pdf(str(pdf_path))
        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)
        print(f"     → {len(pages)} pages, {len(chunks)} chunks")
    print(f"\n✅ Total chunks: {len(all_chunks)}")
    return all_chunks


# ──────────────────────────────────────────────
# EMBEDDING & FAISS INDEX
# ──────────────────────────────────────────────
def get_embedding_model() -> SentenceTransformer:
    """Load the multilingual-e5-large model."""
    print(f"🔄 Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("✅ Embedding model loaded.")
    return model


def build_faiss_index(chunks: list[dict], model: SentenceTransformer) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index from chunk embeddings.
    multilingual-e5-large uses 'query:' and 'passage:' prefixes.
    """
    print("🔄 Building FAISS index...")
    texts = [f"passage: {c['text']}" for c in chunks]
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product = cosine sim (after normalization)
    index.add(embeddings)

    print(f"✅ FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index: faiss.IndexFlatIP, chunks: list[dict]):
    """Persist FAISS index and chunk metadata to disk."""
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(CHUNKS_STORE_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"💾 Saved index → '{FAISS_INDEX_PATH}' and chunks → '{CHUNKS_STORE_PATH}'")


def load_index() -> tuple[faiss.IndexFlatIP, list[dict]]:
    """Load persisted FAISS index and chunk metadata."""
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(CHUNKS_STORE_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"✅ Loaded index ({index.ntotal} vectors) and {len(chunks)} chunks.")
    return index, chunks


def index_exists() -> bool:
    return Path(FAISS_INDEX_PATH).exists() and Path(CHUNKS_STORE_PATH).exists()


# ──────────────────────────────────────────────
# RETRIEVAL
# ──────────────────────────────────────────────
def retrieve(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    model: SentenceTransformer,
    top_k: int = TOP_K
) -> list[dict]:
    """Retrieve top-k most relevant chunks for a query."""
    query_embedding = model.encode(
        [f"query: {query}"],
        normalize_embeddings=True
    )
    query_embedding = np.array(query_embedding, dtype="float32")

    scores, indices = index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            chunk = chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
    return results


# ──────────────────────────────────────────────
# GENERATION (Groq API)
# ──────────────────────────────────────────────
def build_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    """Build a RAG prompt from retrieved context."""
    context_parts = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Sumber {i}: {chunk['source']}, Halaman {chunk['page']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""Anda adalah asisten hukum yang ahli dalam Undang-Undang Informasi dan Transaksi Elektronik (UU ITE) Indonesia.
Jawab pertanyaan berikut berdasarkan konteks yang diberikan. Jika informasi tidak tersedia dalam konteks, katakan dengan jujur bahwa Anda tidak menemukan informasi tersebut dalam dokumen.
Selalu sebutkan sumber (nama file dan halaman) saat mengutip ketentuan hukum.

KONTEKS:
{context}

PERTANYAAN: {query}

JAWABAN:"""
    return prompt


def generate_answer(query: str, retrieved_chunks: list[dict], groq_api_key: str) -> dict:
    """
    Generate an answer using Groq API given query and retrieved context.
    Returns dict with 'answer' and 'sources'.
    """
    client = Groq(api_key=groq_api_key)
    prompt = build_prompt(query, retrieved_chunks)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=1024,
    )
    answer = response.choices[0].message.content.strip()

    # Deduplicate sources
    sources = []
    seen = set()
    for chunk in retrieved_chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"file": chunk["source"], "page": chunk["page"], "score": round(chunk["score"], 4)})

    return {"answer": answer, "sources": sources}


# ──────────────────────────────────────────────
# MAIN RAGEngine CLASS
# ──────────────────────────────────────────────
class RAGEngine:
    """
    High-level interface for the UU ITE RAG Chatbot.

    Usage:
        engine = RAGEngine(groq_api_key="gsk_...")
        engine.build(pdf_folder="data/")          # first time
        # or
        engine.load()                              # subsequent runs

        result = engine.ask("Apa sanksi pidana untuk penyebaran hoaks?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(self, groq_api_key: Optional[str] = None):
        self.groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY", "")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required. Pass it as argument or set the env variable.")
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: Optional[list[dict]] = None

    def _ensure_model(self):
        if self.model is None:
            self.model = get_embedding_model()

    def build(self, pdf_folder: str = "data/", force_rebuild: bool = False):
        """Build FAISS index from PDFs. Saves to disk for reuse."""
        if index_exists() and not force_rebuild:
            print("⚡ Index already exists. Loading from disk (use force_rebuild=True to rebuild).")
            self.load()
            return
        self._ensure_model()
        print(f"\n📂 Loading PDFs from '{pdf_folder}'...")
        self.chunks = load_all_pdfs(pdf_folder)
        self.index = build_faiss_index(self.chunks, self.model)
        save_index(self.index, self.chunks)

    def load(self):
        """Load pre-built FAISS index from disk."""
        if not index_exists():
            raise FileNotFoundError("No saved index found. Run engine.build() first.")
        self._ensure_model()
        self.index, self.chunks = load_index()

    def ask(self, query: str, top_k: int = TOP_K) -> dict:
        """
        Answer a question using RAG.
        Returns: {"answer": str, "sources": list[dict]}
        """
        if self.index is None or self.chunks is None:
            raise RuntimeError("Index not loaded. Call engine.build() or engine.load() first.")
        retrieved = retrieve(query, self.index, self.chunks, self.model, top_k=top_k)
        return generate_answer(query, retrieved, self.groq_api_key)
