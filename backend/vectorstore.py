"""Persistent local vector store management using LangChain InMemoryVectorStore."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.vectorstores import InMemoryVectorStore

from backend.config import VECTORSTORE_DIR, settings
from backend.embeddings import get_embeddings, split_knowledge_into_documents
from backend.scraper import load_saved_knowledge, scrape_eldorado_page

VECTORSTORE_FILE: Path = VECTORSTORE_DIR / "index.json"


def vectorstore_exists() -> bool:
    """Return True if a persisted vector store file exists on disk."""
    return VECTORSTORE_FILE.exists()


def build_and_save_vectorstore(
    knowledge: dict[str, Any] | None = None,
) -> tuple[InMemoryVectorStore, int]:
    """
    Create a vector store from scraped website knowledge and persist it to disk.
    Returns the vector store instance and the number of indexed chunks.
    """
    if knowledge is None:
        knowledge = load_saved_knowledge() or scrape_eldorado_page()

    documents = split_knowledge_into_documents(knowledge)
    if not documents:
        raise ValueError("No text chunks could be created from the scraped content.")

    embeddings = get_embeddings()
    vectorstore = InMemoryVectorStore.from_documents(documents, embeddings)

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.dump(str(VECTORSTORE_FILE))
    return vectorstore, len(documents)


def load_vectorstore() -> InMemoryVectorStore:
    """Load the persisted vector store from disk."""
    if not vectorstore_exists():
        raise FileNotFoundError(
            "Vector store not found. Run POST /refresh-knowledge or build the index first."
        )

    embeddings = get_embeddings()
    return InMemoryVectorStore.load(str(VECTORSTORE_FILE), embeddings)


def retrieve_relevant_context(query: str, k: int | None = None) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant chunks for a user query."""
    vs = load_vectorstore()
    top_k = k or settings.retrieval_k
    results = vs.similarity_search_with_score(query, k=top_k)

    formatted: list[dict[str, Any]] = []
    for doc, score in results:
        formatted.append(
            {
                "content": doc.page_content,
                "heading": doc.metadata.get("heading", "General"),
                "source": doc.metadata.get("source", settings.target_url),
                "score": float(score),
            }
        )
    return formatted
