import re
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders.pdf import BasePDFLoader
from langchain_core.documents import Document


def load_pdf_with_langchain(
        filepath: str | Path,
        loader: BasePDFLoader = PyMuPDFLoader,
    ) -> list[Document]:
    """
    Alternative loading method using LangChain's PyMuPDFLoader.
    """
    pdfloader = loader(filepath, mode="page")
    docs = pdfloader.load()
    # Clean text in each Document
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    return docs


def load_pdf(
    filepath: str,
    follow_up_of: str | None = None,
    report_id: str | None = None,
    year: int | None = None,
    report_type: str = "original",
)-> list[Document]:
    """
    Loads a PDF and returns LangChain Document objects (one per page).
    """

    doc = fitz.open(filepath)
    documents = []

    for page_number, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        cleaned = clean_text(raw_text)

        if not cleaned.strip():
            continue
        
        metadata = {
            "source": Path(filepath).name,
            #"report_id": report_id,
            #"year": year,
            #"type": report_type,
            "follow_up_of": follow_up_of,
            "page": page_number,
        }

        documents.append(
            Document(
                page_content=cleaned,
                metadata=metadata,
            )
        )

    return documents


def clean_text(text: str) -> str:

    text = unicodedata.normalize("NFKC", text)

    replacements = {
        "\xa0": " ",
        "\u202f": " ",
        "\u200b": "",
        "\uf0b7": "•",
        "\xad": "",
    }

    for bad, good in replacements.items():
        text = text.replace(bad, good)

    # Fix hyphenated line breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Normalize newlines
    text = text.replace("\r\n", "\n")
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Clean spacing
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([:;!?])", r" \1", text)
    text = re.sub(r"\s+([,.])", r"\1", text)

    return text.strip()