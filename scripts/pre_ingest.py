import sys
import time
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from papers_rag import config
from papers_rag.embeddings.embedder import Embedder
from papers_rag.paths import DATA_DIR, DOCS_DIR
from papers_rag.pipeline import RAGPipeline

if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_DOCS = list(Path(DOCS_DIR).glob("*.pdf"))

def setup_logger():
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | "
               "<level>{level}</level> | "
               "{message}",
        level="INFO",
        colorize=True,
    )

def main():

    setup_logger()

    start_time = time.time()

    logger.info("🚀 Starting pre-ingestion")

    embedder = Embedder(
        config.EMBEDDING_MODEL,
        device='cpu',
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    pipeline = RAGPipeline(embedding_function=embedder,
                           chunk_size=config.CHUNK_SIZE,
                           chunk_overlap=config.CHUNK_OVERLAP,
                           rewrite_queries=config.REWRITE_QUERIES,
                           chat_history_limit=config.CHAT_HISTORY_LIMIT)


    for doc_path in DEFAULT_DOCS:
        doc_path = Path(doc_path)

        if not doc_path.exists():
            logger.warning(f"File not found: {doc_path}")
            continue

        logger.info(f"📄 Ingesting {doc_path.name}")

        with tqdm(total=0, desc=doc_path.name) as pbar:
            def update(current, total):
                if pbar.total == 0:
                    pbar.total = total
                    pbar.refresh()
                pbar.update(1)

            pipeline.ingest_pdf(doc_path, progress_callback=update)

        logger.success(f"Finished {doc_path.name}")

    logger.info("💾 Saving vector store...")
    pipeline.save_vector_store(DATA_DIR / "vector_store")

    elapsed = time.time() - start_time
    logger.success(f"✅ Pre-ingestion complete in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
