"""
PDF RAG Chatbot
---------------
Upload any PDF → Ask questions → Get answers from the document.

This is a real RAG pipeline:
  1. PDF text is extracted and split into chunks
  2. Chunks are embedded using OpenAI
  3. User query is embedded and matched to closest chunks
  4. GPT-4o answers using only the matched chunks

Run:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag.loader import load_pdf
from rag.retriever import build_index, retrieve
from rag.generator import generate_answer

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="centered")
st.title("📄 PDF RAG Chatbot")
st.caption("Upload a PDF. Ask questions. Answers come only from your document.")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", type="password",
                            value=os.getenv("OPENAI_API_KEY", ""))
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 6, 3)
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown("1. PDF → text chunks\n2. Query → find closest chunks\n3. GPT-4o → answer from chunks")

# ── File upload ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file and api_key:
    # Only re-process if a new file is uploaded
    if "filename" not in st.session_state or st.session_state.filename != uploaded_file.name:
        with st.spinner("Reading and indexing PDF..."):
            chunks = load_pdf(uploaded_file)
            index, embeddings = build_index(chunks, api_key)
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.embeddings = embeddings
            st.session_state.filename = uploaded_file.name
            st.session_state.messages = []
        st.success(f"Indexed {len(chunks)} chunks from '{uploaded_file.name}'")

    # ── Chat ───────────────────────────────────────────────────────────────────
    st.markdown("### Ask a question")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Retrieved chunks"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i}:** {src[:300]}...")

    if prompt := st.chat_input("Ask something about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating..."):
                retrieved_chunks = retrieve(
                    prompt,
                    st.session_state.chunks,
                    st.session_state.embeddings,
                    api_key,
                    top_k=top_k,
                )
                answer = generate_answer(prompt, retrieved_chunks, api_key)
                st.markdown(answer)
                with st.expander("📎 Retrieved chunks used"):
                    for i, chunk in enumerate(retrieved_chunks, 1):
                        st.markdown(f"**Chunk {i}:** {chunk[:300]}...")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": retrieved_chunks,
        })

elif uploaded_file and not api_key:
    st.warning("Enter your OpenAI API key in the sidebar to continue.")
else:
    st.info("Upload a PDF to get started.")
