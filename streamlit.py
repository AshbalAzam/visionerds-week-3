import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from summarizing import summary, open_router

load_dotenv()

st.set_page_config(page_title="RAG Chat", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Indexing PDF...")
def build_vectorstore(file_bytes: bytes, file_name: str, chunk_size: int, chunk_overlap: int):
    """Loads the PDF, splits it, embeds it, and returns a Chroma store.
    Cached on (file bytes, file name, chunk_size, chunk_overlap), so re-uploading
    the same file with the same settings won't re-index it."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(file_path=tmp_path)
        document = loader.load()

        if not document or not any(d.page_content.strip() for d in document):
            raise ValueError(
                "No extractable text found in this PDF. It may be a scanned/"
                "image-only PDF — try running it through OCR first, or upload "
                "a PDF that has a real text layer."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks = splitter.split_documents(documents=document)

        if not chunks:
            raise ValueError(
                "The PDF loaded but produced 0 chunks after splitting. "
                "Try lowering the chunk size."
            )

        embedding_model = get_embedding_model()

        # unique collection name per file so re-processing a new file doesn't
        # mix chunks with a previous document
        collection_name = f"collection_{abs(hash(file_name + str(len(file_bytes))))}"
        vector = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
        )
        vector.add_documents(chunks)
        return vector, len(chunks)
    finally:
        os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "raw_chat" not in st.session_state:
    st.session_state.raw_chat = []  # list of {"role": ..., "content": ...}
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "indexed_file" not in st.session_state:
    st.session_state.indexed_file = None


# ---------------------------------------------------------------------------
# Sidebar: document upload + settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    with st.expander("Chunking / retrieval settings"):
        chunk_size = st.slider("Chunk size", 200, 2000, 500, step=50)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 100, step=25)
        top_k = st.slider("Chunks to retrieve (k)", 1, 10, 5)

    process_clicked = st.button("Process document", type="primary", use_container_width=True)

    if process_clicked:
        if uploaded_file is None:
            st.error("Upload a PDF first.")
        else:
            file_bytes = uploaded_file.getvalue()
            try:
                vectorstore, n_chunks = build_vectorstore(
                    file_bytes, uploaded_file.name, chunk_size, chunk_overlap
                )
                st.session_state.vectorstore = vectorstore
                st.session_state.indexed_file = uploaded_file.name
                st.session_state.raw_chat = []
                st.success(f"Indexed '{uploaded_file.name}' into {n_chunks} chunks.")
            except ValueError as e:
                st.error(str(e))

    if st.session_state.indexed_file:
        st.info(f"Active document: **{st.session_state.indexed_file}**")
    else:
        st.warning("No document indexed yet.")

    st.divider()

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.raw_chat = []
        st.rerun()

    missing_env = [
        k for k in ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_MODEL")
        if not os.getenv(k)
    ]
    if missing_env:
        st.error(f"Missing .env vars: {', '.join(missing_env)}")


# ---------------------------------------------------------------------------
# Main chat UI
# ---------------------------------------------------------------------------
st.title("📄 RAG Chat")
st.caption("Upload a PDF in the sidebar, click Process document, then ask questions about it.")

for msg in st.session_state.raw_chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a question about the document...")

if user_input:
    if st.session_state.vectorstore is None:
        st.warning("Upload and process a PDF first (see sidebar).")
    elif missing_env:
        st.error("Set the missing environment variables before chatting.")
    else:
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # 1. Retrieve relevant chunks for this question
                results = st.session_state.vectorstore.similarity_search(user_input, k=top_k)
                context = "\n\n".join(doc.page_content for doc in results)

                # 2. Summarize prior conversation (if any) for lightweight memory
                chat_summary = (
                    summary(st.session_state.raw_chat)
                    if st.session_state.raw_chat
                    else "No prior conversation."
                )

                # 3. Build a question that actually carries the retrieved context
                augmented_question = (
                    f"Context from the document:\n{context}\n\n"
                    f"User question: {user_input}\n\n"
                    "Answer concisely using only the context above. If the question "
                    "has a spelling mistake but is similar to something in the "
                    "context, still answer it."
                )

                try:
                    answer = open_router(chat_summary, augmented_question)
                except Exception as e:
                    answer = f"⚠️ Error calling the model: {e}"

                st.markdown(answer)

                with st.expander("Retrieved context used"):
                    st.text(context if context else "(no chunks matched)")

        st.session_state.raw_chat.append({"role": "user", "content": user_input})
        st.session_state.raw_chat.append({"role": "assistant", "content": answer})