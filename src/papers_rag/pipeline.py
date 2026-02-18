from pathlib import Path

from langchain_core.documents import Document

from papers_rag import config
from papers_rag.embeddings.embedder import Embedder
from papers_rag.embeddings.vector_store import MyFAISS
from papers_rag.generation.generator import generate_answer
from papers_rag.generation.prompts import build_prompt, rewrite_query
from papers_rag.ingestion.chunking import Chunker
from papers_rag.ingestion.pdf_loader import load_pdf_with_langchain
from papers_rag.retrieval.retriever import retrieve, retrieve_with_scores

embedder = Embedder(
    config.EMBEDDING_MODEL,
    device='cpu',
    normalize_embeddings=True,
    convert_to_numpy=True,
)
class RAGPipeline:
    def __init__(
        self,
        embedding_function: Embedder=embedder,
        chunk_size: int = 900,
        chunk_overlap: int = 200,
        rewrite_queries: bool = True,
        chat_history_limit: int = 5
    ):
        
        self.embedding_function = embedding_function
        self.chunker = Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.emb_dim = len(self.embedding_function.embed_query("Hello world!"))
        self.vector_store = MyFAISS(
                       embedding_function=self.embedding_function,
                       emb_dim=self.emb_dim,
                      )
        
        self.chat_history = []  # To store conversation history if needed
        # Whether to rewrite queries based on chat history
        self.rewrite_queries = rewrite_queries
        # Number of past interactions to keep for context
        self.chat_history_limit = chat_history_limit

    def save_vector_store(self, directory: str | Path):
        self.vector_store.save(directory)
        
    def load_vector_store(self, directory: str | Path):
        self.vector_store.load(directory)

    def ingest_pdf(self,
                   filepath: str | Path,
                   progress_callback=None):
        document_name = Path(filepath).name
        # 1. Load
        docs = load_pdf_with_langchain(filepath)
        # 2. Chunk
        docs = self.chunker.chunk(docs)
        # 3. Add to vectorstore
        #self.vector_store.faiss.add_documents(docs)
        for i, doc in enumerate(docs):
            self.vector_store.faiss.add_documents([doc])

            if progress_callback:
                progress_callback(i + 1, len(docs))

        print(f"Ingested {len(docs)} chunks from {document_name}")

    def ask(self, query: str) -> str:
        if self.rewrite_queries:
            query = rewrite_query(query, self.chat_history)
        retrieved = retrieve(query, self.vector_store, k=config.TOP_K)
        prompt = build_prompt(query,
                              retrieved,
                              chat_history=self.chat_history)
        answer = generate_answer(prompt)

        self.chat_history.append({
            "user": query,
            "assistant": answer
        })
        # Maintain chat history within the limit
        if len(self.chat_history) > self.chat_history_limit:
            self.chat_history.pop(0)
        return answer
    
    def ask_with_context(self, query: str) -> tuple[str, list[Document], list]:
        if self.rewrite_queries:
            query = rewrite_query(query, self.chat_history)

        retrieved = retrieve_with_scores(query, self.vector_store, k=config.TOP_K)
        docs, scores = zip(*retrieved)
        prompt = build_prompt(query,
                              docs,
                              chat_history=self.chat_history)
        answer = generate_answer(prompt)

        self.chat_history.append({
            "user": query,
            "assistant": answer
        })
        # Maintain chat history within the limit
        if len(self.chat_history) > self.chat_history_limit:
            self.chat_history.pop(0)
        return answer, docs, scores