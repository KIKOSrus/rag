from pathlib import Path
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

INDEX_DIR = Path(__file__).parent.parent / "models" / "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(chunks: List[Document]) -> FAISS:
    print(f"[vectorstore] Building index for {len(chunks)} chunks...")
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"[vectorstore] Index saved to {INDEX_DIR}")
    return vectorstore


def load_index() -> FAISS:
    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"Index not found at {INDEX_DIR}. "
            "Run `python src/ingest.py` first."
        )
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[vectorstore] Index loaded ({vectorstore.index.ntotal} vectors)")
    return vectorstore


def index_exists() -> bool:
    return (INDEX_DIR / "index.faiss").exists()
