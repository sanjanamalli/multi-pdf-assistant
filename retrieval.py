"""
retrieval.py — MMR-based retrieval, QA chain, and citation-aware answer generation.

Pipeline:
  User query → embed → MMR search ChromaDB → top-k chunks → LLM chain → answer + sources
"""

from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma

# ── Prompt ─────────────────────────────────────────────────────────────────────
# "Use ONLY the context below" — this is the key line that prevents hallucination.
# The LLM is grounded to the retrieved chunks; it cannot invent facts.
PROMPT_TEMPLATE = """You are a research assistant helping analyse uploaded documents.
Use ONLY the provided context to answer. Do not use prior knowledge.
If the answer is not found in the context, respond: "This information is not in the uploaded documents."

Context:
{summaries}

Question: {question}

Provide a clear, structured answer. Reference the source document(s) where relevant.
"""

# ── MMR parameters ─────────────────────────────────────────────────────────────
# k=5         : return top 5 final chunks to the LLM
# fetch_k=20  : fetch 20 candidate chunks first (wider net), then re-rank
# lambda_mult : 0.5 = equal balance between relevance and diversity.
#               0.0 = max diversity (MMR), 1.0 = pure similarity search.
MMR_K = 5
MMR_FETCH_K = 20
MMR_LAMBDA = 0.5


def create_qa_chain(vectorstore: Chroma) -> RetrievalQAWithSourcesChain:
    """
    Build a RetrievalQAWithSourcesChain that:
    1. Embeds the query (same model as ingestion — critical for matching)
    2. Runs MMR search to fetch diverse, relevant chunks
    3. Passes chunks + question to GPT-4 via a strict prompt
    4. Returns answer + source document references
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",   # affordable; swap to gpt-4o for higher quality
        temperature=0,          # 0 = deterministic, factual answers (no creativity)
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": MMR_K,
            "fetch_k": MMR_FETCH_K,
            "lambda_mult": MMR_LAMBDA,
        },
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["summaries", "question"],
    )

    chain = RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain


def query_documents(chain: RetrievalQAWithSourcesChain, question: str) -> dict:
    """
    Run a question through the QA chain.

    Returns:
    {
      "answer":  "The paper concludes that...",
      "sources": [{"file": "paper.pdf", "page": 3}, ...]
    }

    Deduplicates sources — the same page won't appear twice even if
    multiple retrieved chunks came from it.
    """
    result = chain({"question": question})

    # Deduplicate sources by (file, page) pair
    sources = []
    seen = set()
    for doc in result.get("source_documents", []):
        source_file = os.path.basename(doc.metadata.get("source", "Unknown"))
        page_num = doc.metadata.get("page", 0) + 1   # convert 0-indexed → 1-indexed
        key = f"{source_file}:p{page_num}"
        if key not in seen:
            sources.append({"file": source_file, "page": page_num})
            seen.add(key)

    return {
        "answer": result.get("answer", "No answer generated."),
        "sources": sources,
    }


import os
