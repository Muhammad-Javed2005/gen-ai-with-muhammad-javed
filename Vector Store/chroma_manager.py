from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import settings


class ChromaVectorManager:
    """
    Enterprise manager for ChromaDB persistence, document indexing,
    and controlled retrieval operations.
    """

    def __init__(
        self,
        embedding_function: Embeddings,
        collection_name: str = "enterprise_knowledge_base",
        persist_directory: Optional[str] = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = str(
            Path(persist_directory or settings.CHROMA_PERSIST_DIRECTORY).resolve()
        )
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=embedding_function,
            persist_directory=self.persist_directory,
        )

    def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Adds validated LangChain Document chunks to Chroma.
        Optional deterministic IDs help prevent duplicate entries on re-ingestion.
        """
        if not documents:
            raise ValueError("Cannot index an empty list of documents.")

        if ids is not None and len(ids) != len(documents):
            raise ValueError("Length of 'ids' must match length of 'documents'.")

        return self._store.add_documents(documents=documents, ids=ids)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        metadata_filter: Optional[dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Retrieves top-k semantically similar documents with optional metadata filtering.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")

        return self._store.similarity_search(
            query=cleaned_query,
            k=k,
            filter=metadata_filter,
        )

    def get_retriever(
        self,
        search_type: str = "mmr",
        k: int = 4,
        metadata_filter: Optional[dict[str, Any]] = None,
    ):
        """
        Returns a LangChain retriever configured for RAG chains.
        MMR reduces redundant chunks in enterprise context windows.
        """
        search_kwargs: dict[str, Any] = {"k": k}
        if metadata_filter:
            search_kwargs["filter"] = metadata_filter

        if search_type == "mmr":
            search_kwargs["fetch_k"] = max(k * 3, 12)
            search_kwargs["lambda_mult"] = 0.5

        return self._store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )