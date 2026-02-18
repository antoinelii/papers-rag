import os

from dotenv import load_dotenv

from papers_rag.paths import DATA_DIR

load_dotenv()

#OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

CHAT_MODEL = "gpt-4o-mini"
CHAT_MODEL="openai/gpt-oss-20b"
CHAT_MODEL="llama-3.1-8b-instant"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 400
TOP_K = 5

REWRITE_QUERIES = True
CHAT_HISTORY_LIMIT = 5

VECTOR_STORE_PATH = DATA_DIR / "vector_store"
