from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
TESTS_DIR = ROOT_DIR / "tests"

VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# Define paths for the papers_rag module
SRC_DIR = ROOT_DIR / "src"

PAPERS_RAG_DIR = SRC_DIR / "papers_rag"
INGESTION_DIR = PAPERS_RAG_DIR / "ingestion"
EMBEDDINGS_DIR = PAPERS_RAG_DIR / "embeddings"
GENERATION_DIR = PAPERS_RAG_DIR / "generation"
RETRIEVAL_DIR = PAPERS_RAG_DIR / "retrieval"