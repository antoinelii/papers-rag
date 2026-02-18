from pathlib import Path


def load_documents(folder_path: str) -> list[dict]:
    documents = []
    for path in Path(folder_path).glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        documents.append(
            {
                "doc_id": path.name,
                "text": text,
            }
        )
    return documents

