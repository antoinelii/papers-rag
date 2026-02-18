import tempfile

import streamlit as st

from papers_rag import config
from papers_rag.embeddings.embedder import Embedder
from papers_rag.pipeline import RAGPipeline

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Cour des comptes RAG",
    layout="wide",
)

st.title("📊 RAG - Cour des comptes Reports")
st.markdown(f"Prototype powered by FAISS + {config.EMBEDDING_MODEL} + Groq \
            API with {config.CHAT_MODEL}")

# ----------------------------
# Initialize Pipeline (once)
# ----------------------------
@st.cache_resource
def init_pipeline():
    embedder = Embedder(
        config.EMBEDDING_MODEL,
        device='cpu',
        normalize_embeddings=True,
        convert_to_numpy=True,
        )
    
    rag_pipeline = RAGPipeline(embedding_function=embedder)
    rag_pipeline.load_vector_store(config.VECTOR_STORE_PATH)
    return rag_pipeline

pipeline = init_pipeline()

# ----------------------------
# Sidebar - PDF Upload
# ----------------------------
st.sidebar.header("📂 Upload PDF")

uploaded_file = st.sidebar.file_uploader(
    "Upload a report",
    type="pdf"
)

if uploaded_file is not None:
    if st.sidebar.button("Ingest PDF"):
        with st.spinner("Ingesting document..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            pipeline.ingest_pdf(tmp_path)

        st.sidebar.success("Document ingested successfully!")

# ----------------------------
# Chat Interface
# ----------------------------

st.header("Chat with the report")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask your question"):
    
    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, retrieved, scores = pipeline.ask_with_context(prompt)
        st.markdown(response)

        
        with st.expander("🔎 Retrieved Context"):
            for i, doc in enumerate(retrieved):
                st.markdown(f"**Chunk {i+1}**")
                st.write(f"Score {(scores[i] *100):.2f}% - source \
                         {doc.metadata['title']}\ - page {doc.metadata['page']}:\n \
                              {doc.page_content[:800]}\n\n")

    # Store assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
    

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    pipeline.chat_history = []