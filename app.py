"""
app.py — Streamlit UI for the Multi-PDF Research Assistant.

Run with:  streamlit run app.py
"""

import streamlit as st
import tempfile
import os
from dotenv import load_dotenv

from ingestion import ingest_pdfs, load_existing_store, CHROMA_PATH
from retrieval import create_qa_chain, query_documents

load_dotenv()

st.set_page_config(
    page_title="Multi-PDF Research Assistant",
    page_icon="📚",
    layout="wide",
)

# ── Page header ────────────────────────────────────────────────────────────────
st.title("📚 Multi-PDF Research Assistant")
st.caption("Upload research papers or documents and ask questions across all of them.")

# ── Sidebar: upload & ingest ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="You can upload multiple PDFs at once.",
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Process PDFs", use_container_width=True, disabled=not uploaded_files):
            with st.spinner("Ingesting PDFs..."):
                # Save uploads to temp files so PyPDFLoader can read them
                temp_paths = []
                for file in uploaded_files:
                    suffix = f"_{file.name}"
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                        tmp.write(file.read())
                        temp_paths.append(tmp.name)

                try:
                    vectorstore = ingest_pdfs(temp_paths)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.qa_chain = create_qa_chain(vectorstore)
                    st.session_state.pdf_names = [f.name for f in uploaded_files]
                    st.success(f"Processed {len(uploaded_files)} PDF(s)!")
                finally:
                    for path in temp_paths:
                        os.unlink(path)

    with col2:
        if st.button("Load saved", use_container_width=True,
                     help="Load a previously processed vector store from disk."):
            if os.path.exists(CHROMA_PATH):
                with st.spinner("Loading vector store..."):
                    vectorstore = load_existing_store()
                    st.session_state.vectorstore = vectorstore
                    st.session_state.qa_chain = create_qa_chain(vectorstore)
                st.success("Loaded existing store!")
            else:
                st.warning("No saved store found. Process PDFs first.")

    # Show currently loaded docs
    if "pdf_names" in st.session_state:
        st.divider()
        st.caption("Loaded documents:")
        for name in st.session_state.pdf_names:
            st.write(f"- {name}")

    st.divider()
    st.caption("Built with LangChain · ChromaDB · GPT-4o-mini")

# ── Main: chat interface ───────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View sources"):
                for src in msg["sources"]:
                    st.write(f"- **{src['file']}** — Page {src['page']}")

# Chat input
if prompt := st.chat_input("Ask a question about your uploaded PDFs..."):

    if "qa_chain" not in st.session_state:
        st.error("No documents loaded. Upload PDFs and click 'Process PDFs' first.")
        st.stop()

    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate and show assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = query_documents(st.session_state.qa_chain, prompt)

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander(f"Sources ({len(result['sources'])})"):
                for src in result["sources"]:
                    st.write(f"- **{src['file']}** — Page {src['page']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
