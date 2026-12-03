"""AI Educational Tutor powered by retrieval-augmented generation."""

import requests
import streamlit as st
from pypdf.errors import PdfReadError

from rag import Chunk, chunk_text, embed_texts, extract_text, generate_answer, rank_chunks


st.set_page_config(page_title="AI Educational Tutor", page_icon="📚", layout="wide")
st.title("📚 AI Educational Tutor")
st.caption("Ask questions about your course materials and get grounded, cited explanations.")

with st.sidebar:
    st.header("Local AI settings")
    ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
    embedding_model = st.text_input("Embedding model", value="nomic-embed-text")
    chat_model = st.text_input("Tutor model", value="llama3.2")
    top_k = st.slider("Context chunks per answer", min_value=1, max_value=8, value=4)
    st.caption("Run Ollama locally. Your documents are kept in this browser session.")

uploads = st.file_uploader(
    "Add course materials",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
    help="Upload searchable PDFs or plain-text Markdown/text files.",
)

if st.button("Build / refresh knowledge base", type="primary", disabled=not uploads):
    with st.spinner("Reading documents and creating embeddings..."):
        try:
            all_chunks: list[Chunk] = []
            for upload in uploads or []:
                text = extract_text(upload.name, upload.getvalue())
                all_chunks.extend(chunk_text(text, source=upload.name))
            vectors = embed_texts(
                [chunk.text for chunk in all_chunks],
                base_url=ollama_url,
                model=embedding_model,
            )
            st.session_state["tutor_chunks"] = all_chunks
            st.session_state["tutor_embeddings"] = vectors
            st.session_state["tutor_embedding_model"] = embedding_model
            st.success(f"Indexed {len(all_chunks)} chunks from {len(uploads or [])} document(s).")
        except (PdfReadError, requests.RequestException, ValueError) as exc:
            st.error(f"Could not build the knowledge base: {exc}")

chunks = st.session_state.get("tutor_chunks", [])
embeddings = st.session_state.get("tutor_embeddings", [])
if chunks:
    st.info(f"Knowledge base ready: {len(chunks)} chunks from your uploaded materials.")

question = st.chat_input("What would you like to learn?")
if question:
    if not chunks:
        st.warning("Upload course materials and build the knowledge base first.")
    else:
        with st.spinner("Searching your materials and preparing an explanation..."):
            try:
                query_embedding = embed_texts(
                    [question],
                    base_url=ollama_url,
                    model=st.session_state["tutor_embedding_model"],
                )[0]
                retrieved = rank_chunks(chunks, embeddings, query_embedding, top_k=top_k)
                answer = generate_answer(question, retrieved, ollama_url, chat_model)
                st.chat_message("user").write(question)
                st.chat_message("assistant").write(answer)
                with st.expander("Retrieved course passages"):
                    for chunk, score in retrieved:
                        st.markdown(f"**{chunk.source} · chunk {chunk.index} · relevance {score:.3f}**")
                        st.write(chunk.text)
            except (requests.RequestException, ValueError) as exc:
                st.error(f"Could not answer the question: {exc}")
