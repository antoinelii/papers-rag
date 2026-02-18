import uuid

from langchain_core.documents import Document
from langchain_text_splitters.character import RecursiveCharacterTextSplitter


class Chunker:
    def __init__(
        self,
        chunk_size: int = 900,
        chunk_overlap: int = 200,
        separators=None,
    ):
        if separators is None:
            separators = [
                "\n\n",
                "\n",
                ". ",
                " ",
            ]

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        )

    
    def _generate_uuid(
            self,
            document_name: str,
            chunk_id: int
        ) -> str:
        namespace = uuid.uuid5(uuid.NAMESPACE_DNS, document_name)
        return str(uuid.uuid5(namespace, str(chunk_id)))

    def chunk(
            self,
            documents: list[Document]
        ) -> list[Document]:
        """
        Takes page-level Documents.
        Returns chunked Documents.
        """
        chunked_docs = self.splitter.split_documents(documents)

        # Add chunk index per page and generate unique ID for each chunk
        for i, doc in enumerate(chunked_docs):
            doc.metadata["chunk_id"] = i
            document_name = doc.metadata.get("source", "unknown")
            chunk_id = doc.metadata.get("chunk_id", i)
            # Generate unique ID for each chunk using document name and chunk index
            uid = self._generate_uuid(document_name, chunk_id)
            doc.id = uid

        return chunked_docs
