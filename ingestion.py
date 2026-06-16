"""
ingestion.py — PDF loading, chunking, embedding, and ChromaDB storage.

Pipeline:
  PDF files → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAIEmbeddings → ChromaDB
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_PATH = "./chroma_db"

# ── Chunk settings ─────────────────────────────────────────────────────────────
# chunk_size=512: sweet spot — large enough for semantic coherence, small enough
#   to stay within context limits and return precise results.
# chunk_overlap=50: preserves context at chunk boundaries so cross-chunk topics
#   (e.g. a conclusion that references the previous paragraph) are not lost.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50


def load_pdfs(pdf_paths: list[str]) -> list:
    """
    Load each PDF with PyPDFLoader.
    Returns a flat list of Document objects, each with metadata:
      { "source": "path/to/file.pdf", "page": 0 }  (page is 0-indexed)
    """
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        pages = loader.load()         # one Document per page
        all_docs.extend(pages)
    print(f"[ingest] Loaded {len(all_docs)} pages from {len(pdf_paths)} PDFs.")
    return all_docs


def chunk_documents(documents: list) -> list:
    """
    Split documents into overlapping chunks using RecursiveCharacterTextSplitter.

    Separator priority:
      "\n\n" → paragraph breaks (best semantic boundary)
      "\n"   → line breaks
      "."    → sentence boundaries
      " "    → word boundaries (last resort)

    The splitter tries each separator in order, falling through to the next
    only when the current chunk would exceed chunk_size.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"[ingest] Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


def embed_and_store(chunks: list) -> Chroma:
    """
    Embed chunks with OpenAI text-embedding-3-small and persist to ChromaDB.

    text-embedding-3-small: 1536 dimensions, very cheap (~$0.02 per 1M tokens),
    and performs well for semantic similarity tasks.
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )
    vectorstore.persist()
    print(f"[ingest] Stored {len(chunks)} chunks in ChromaDB at '{CHROMA_PATH}'.")
    return vectorstore


def load_existing_store() -> Chroma:
    """
    Load a previously persisted ChromaDB — no re-embedding needed.
    Call this on subsequent runs after the first ingest.
    """
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
    )


def ingest_pdfs(pdf_paths: list[str]) -> Chroma:
    """
    Full ingestion pipeline: load → chunk → embed → store.
    Returns a ready-to-query Chroma vectorstore.
    """
    docs = load_pdfs(pdf_paths)
    chunks = chunk_documents(docs)
    return embed_and_store(chunks)
