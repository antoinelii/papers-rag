from pathlib import Path

import faiss
import loguru
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

#from langchain_core.vectorstores import VectorStore
from papers_rag.embeddings.embedder import Embedder

logger = loguru.logger

class MyFAISS():
    """ Wrapper around FAISS langchain vectorstore to allow incremental addition of 
    documents.
    """
    def __init__(
            self,
            embedding_function: Embedder,
            emb_dim: int=384,
            distance_strategy: str = DistanceStrategy.COSINE
        ):
        self.embedding_function = embedding_function
        self.index = faiss.IndexFlatIP(emb_dim)
        self.distance_strategy = distance_strategy
        self.index_to_docstore_id = {}
        self.docstore = InMemoryDocstore()

        self.faiss = FAISS(
            embedding_function=self.embedding_function,
            index=self.index,
            docstore=self.docstore,
            index_to_docstore_id=self.index_to_docstore_id,
            distance_strategy=self.distance_strategy
        )
    
    def add_documents(
            self,
            documents: list[Document]
        ):
        self.faiss.add_documents(documents)
        
    
    def save(self,
             directory: str | Path):
        self.faiss.save_local(str(directory))
        logger.info(f"Saved FAISS index to {directory}")


    def load(
            self,
            directory: str | Path,
        ):
        logger.info(f"Loading FAISS index from {directory}")
        loaded_vector_store = FAISS.load_local(
            str(directory),
            self.embedding_function,
            allow_dangerous_deserialization=True
        )
        self.index = loaded_vector_store.index
        self.docstore = loaded_vector_store.docstore
        self.index_to_docstore_id = loaded_vector_store.index_to_docstore_id
        self.faiss = loaded_vector_store
        logger.info(f"Loaded FAISS index from {directory}")

    def delete_document(
            self,
            ids: list[str]
        ):
        self.faiss.delete(ids)

    def rebuild_index(self):
        pass

