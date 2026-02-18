from langchain_core.documents import Document

from papers_rag.config import TOP_K
from papers_rag.embeddings.vector_store import MyFAISS


def retrieve(
        query: str,
        vector_store: MyFAISS,
        k: int = TOP_K,
    ) -> list[Document]:
    return vector_store.faiss.similarity_search(query, k=k)

def retrieve_with_scores(
        query: str,
        vector_store: MyFAISS,
        k: int = TOP_K,
    ) -> list[tuple[Document, float]]:
    return vector_store.faiss.similarity_search_with_score(query, k=k)