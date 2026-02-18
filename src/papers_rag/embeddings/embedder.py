#from langchain_community.embeddings.sentence_transformer import (
#    SentenceTransformerEmbeddings,
#)
from langchain_core.embeddings import Embeddings
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer

from papers_rag.config import EMBEDDING_MODEL


class Embedder(Embeddings):
    def __init__(
            self, 
            model_name:str=EMBEDDING_MODEL,
            device:str="cpu",
            normalize_embeddings:bool=True,
            convert_to_numpy:bool=True
        ):
        #self.model = SentenceTransformer(model_name)
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.convert_to_numpy = convert_to_numpy
        self.model_kwargs = {
            "device": self.device,
        }
        self.encode_kwargs = {
            "normalize_embeddings": self.normalize_embeddings,
            "convert_to_numpy": self.convert_to_numpy,
        }
        self.model = HuggingFaceEmbeddings(
                            model_name=model_name,
                            model_kwargs=self.model_kwargs,
                            encode_kwargs=self.encode_kwargs
                        )
    
    def embed_documents(
            self,
            texts: list[str]
        ) -> list[list[float]]:
        """Embeds a list of documents (strings) and returns their vector 
        representations.
        """
        return self.model.embed_documents(texts)
    
    def embed_query(
            self,
            text: str
        ) -> list[float]:
        """Embeds a query and returns their vector representations.
        """
        return self.model.embed_query(text)
    


embedding_model = None

def embed_texts_with_sentence_transformer(
        texts: list[str],
        model_name: str = EMBEDDING_MODEL
    )-> list[list[float]]:
    """Embeds texts using the SentenceTransformer model.
    texts: List of strings to embed. Use "query: " and "passage: " correspondingly
        for asymmetric tasks such as passage retrieval in open QA, ad-hoc information
        retrieval.
        Ex : 'query: how much protein should a female eat',
            "passage: As a general guideline, the CDC's average requirement"
    
    Returns a list of embedding vectors (one per input text).
    """
    
    global embedding_model
    # Initialize model once (lazy loading)
    if embedding_model is None:
        embedding_model = SentenceTransformer(model_name)

    
    embeddings = embedding_model.encode(texts,
                                        normalize_embeddings=True,)
    return embeddings.tolist()
