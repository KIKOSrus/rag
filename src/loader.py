from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def load_file(file_path: str) -> List[Document]:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix in (".txt", ".md"):
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use PDF or TXT.")

    docs = loader.load()

    # Attach source metadata
    for doc in docs:
        doc.metadata["source_file"] = path.name

    return docs


def load_directory(dir_path: str) -> List[Document]:
    docs = []
    for p in Path(dir_path).iterdir():
        if p.suffix.lower() in (".pdf", ".txt", ".md"):
            try:
                docs.extend(load_file(str(p)))
            except Exception as e:
                print(f"[warn] Could not load {p.name}: {e}")
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[loader] {len(docs)} pages → {len(chunks)} chunks")
    return chunks
