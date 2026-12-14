"""Text chunking and Google Gemini embedding helpers."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings


def validate_gemini_key() -> None:
    """Ensure a real Gemini API key is configured before making API calls."""
    key = (settings.gemini_api_key or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Please add your Gemini API key to .env."
        )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the GoogleGenerativeAIEmbeddings instance configured in settings."""
    validate_gemini_key()
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key,
    )


def split_knowledge_into_documents(knowledge: dict[str, Any]) -> list[Document]:
    """Split scraped website sections into overlapping LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    source_url = knowledge.get("source_url", settings.target_url)
    scraped_at = knowledge.get("scraped_at", "")
    title = knowledge.get("title", "Eldorado.gg Fortnite Boosting")
    meta_description = knowledge.get("meta_description", "")

    raw_docs: list[Document] = []

    if meta_description:
        raw_docs.append(
            Document(
                page_content=f"{title}\nSummary: {meta_description}",
                metadata={
                    "source": source_url,
                    "heading": "Page Overview",
                    "scraped_at": scraped_at,
                },
            )
        )

    for section in knowledge.get("sections", []):
        heading = section.get("heading", "General")
        content = section.get("content", "").strip()
        if not content:
            continue

        raw_docs.append(
            Document(
                page_content=f"Section: {heading}\n{content}",
                metadata={
                    "source": source_url,
                    "heading": heading,
                    "scraped_at": scraped_at,
                },
            )
        )

    # Fallback if no structured sections were found
    if not raw_docs and knowledge.get("full_text"):
        raw_docs.append(
            Document(
                page_content=knowledge["full_text"],
                metadata={
                    "source": source_url,
                    "heading": title,
                    "scraped_at": scraped_at,
                },
            )
        )

    return splitter.split_documents(raw_docs)
