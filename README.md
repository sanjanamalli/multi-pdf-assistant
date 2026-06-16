# Multi-PDF Research Assistant

A RAG (Retrieval-Augmented Generation) system built with LangChain and ChromaDB that lets you ask questions across multiple PDF documents and receive cited answers with page-level source references.

## Tech Stack

| Component        | Tool                              | Why                                              |
|------------------|-----------------------------------|--------------------------------------------------|
| Document loading | PyPDFLoader (LangChain)           | Preserves page metadata for citations            |
| Chunking         | RecursiveCharacterTextSplitter    | Respects paragraph/sentence boundaries first     |
| Embeddings       | OpenAI text-embedding-3-small     | 1536-dim, cost-effective, high quality           |
| Vector store     | ChromaDB (persistent)             | Local, free, no extra API cost                   |
| Retrieval        | MMR (Maximal Marginal Relevance)  | Diverse results, avoids redundant chunks         |
| LLM              | GPT-4o-mini via LangChain         | Deterministic (temp=0), grounded to context      |
| Frontend         | Streamlit                         | Fast prototyping, chat UI, file upload           |

## Architecture

```
Ingestion pipeline:
  PDF files → PyPDFLoader → RecursiveCharacterTextSplitter → OpenAIEmbeddings → ChromaDB

Query pipeline:
  User query → Embed query → MMR Search (ChromaDB) → LLM Chain → Answer + Citations
```

## Key Design Decisions

### Chunk size: 512 tokens, overlap: 50 tokens
- **Why 512?** Large enough to preserve semantic meaning within a passage, small enough that the retrieved context doesn't flood the LLM's context window.
- **Why 50 overlap?** Ensures that topics spanning a chunk boundary (e.g. a conclusion referencing the previous paragraph) are not lost.

### MMR over pure cosine similarity
- Pure similarity search can return 5 chunks from the same paragraph — redundant.
- MMR balances relevance AND diversity. `lambda_mult=0.5` means 50% relevance, 50% diversity.
- `fetch_k=20`: casts a wide net first (top 20 by similarity), then MMR re-ranks to select the best 5.

### Hallucination prevention
- The system prompt explicitly says: _"Use ONLY the provided context. If not found, say so."_
- `temperature=0` ensures deterministic, factual outputs with no random creativity.

### Persistent ChromaDB
- Chunks are embedded once and saved to disk (`./chroma_db/`).
- Subsequent sessions load the existing store — no re-embedding, no extra API cost.
- In production: swap `persist_directory` path for a cloud-hosted Pinecone instance.

## Setup

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt

# 2. Add your API key
cp .env.example .env
# Edit .env and add your OpenAI key

# 3. Run the app
streamlit run app.py
```

## Project Structure

```
multi_pdf_assistant/
├── app.py            ← Streamlit UI (file upload, chat interface, source display)
├── ingestion.py      ← PDF loading, chunking, embedding, ChromaDB storage
├── retrieval.py      ← MMR retriever, QA chain, citation extraction
├── requirements.txt
├── .env.example
└── chroma_db/        ← Auto-created: persisted vector embeddings
```

## Possible Enhancements (for resume / interviews)

- Swap ChromaDB for **Pinecone** for production-scale deployment
- Add **conversation memory** with `ConversationBufferMemory` for follow-up questions
- Use **HuggingFace embeddings** (`sentence-transformers/all-MiniLM-L6-v2`) to eliminate OpenAI embedding cost
- Add a **re-ranker** (Cohere Rerank API) between MMR retrieval and the LLM for even better precision
- Export answers + citations as a **PDF report** using `reportlab`
