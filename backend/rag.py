"""Retrieval-Augmented Generation (RAG) pipeline for Eldorado.gg Fortnite Boosting."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import settings
from backend.embeddings import validate_gemini_key
from backend.vectorstore import (
    build_and_save_vectorstore,
    retrieve_relevant_context,
    vectorstore_exists,
)

SUGGESTED_QUESTIONS: list[str] = [
    "What Fortnite boosting services are available on Eldorado.gg?",
    "How do I buy Fortnite boosting on Eldorado.gg?",
    "Does Eldorado.gg offer Fortnite Rank Boosting?",
    "Is Fortnite Save The World boosting available?",
    "How do I receive offers and talk to a booster?",
]

SYSTEM_PROMPT = """You are the official AI Support Assistant for Eldorado.gg's Fortnite Boosting information page.

Follow these strict rules:
1. Answer ONLY using the retrieved website context below and the ongoing conversation history.
2. NEVER invent, guess, or estimate prices, delivery times, guarantees, or seller terms that are not explicitly stated in the context.
3. If the retrieved context does not contain enough information to answer the question, respond honestly:
   "I couldn't find that specific information on the Eldorado.gg Fortnite Boosting page. Please check the live Eldorado.gg listings or request form directly for exact details."
4. Keep your answers clear, friendly, concise, and easy to understand for a gamer.
5. Use conversation history to understand follow-up questions (for example, "how does that work?" or "tell me more about the second one").

Retrieved Website Context:
{context}
"""


def _format_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a readable context block for the LLM."""
    if not chunks:
        return "No relevant website context was found."

    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        heading = chunk.get("heading", "General")
        content = chunk.get("content", "")
        parts.append(f"[{idx}] ({heading})\n{content}")
    return "\n\n".join(parts)


def _convert_history(history: list[dict[str, str]], max_turns: int = 8) -> list[BaseMessage]:
    """Convert recent chat history dicts into LangChain message objects."""
    messages: list[BaseMessage] = []
    for item in history[-max_turns:]:
        role = item.get("role", "").lower()
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def generate_answer(
    question: str,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Retrieve relevant context from the vector store and generate a grounded answer via Gemini.
    Automatically builds the vectorstore if it does not exist yet.
    """
    validate_gemini_key()

    if not vectorstore_exists():
        build_and_save_vectorstore()

    chunks = retrieve_relevant_context(question)
    context_text = _format_context(chunks)

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        temperature=0.2,
        google_api_key=settings.gemini_api_key,
    )

    messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT.format(context=context_text)),
    ]
    if history:
        messages.extend(_convert_history(history))
    messages.append(HumanMessage(content=question))

    response = llm.invoke(messages)
    content = response.content
    if isinstance(content, list):
        answer_text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    else:
        answer_text = str(content).strip()

    seen_headings: list[str] = []
    for chunk in chunks:
        heading = chunk.get("heading", "General")
        if heading not in seen_headings:
            seen_headings.append(heading)

    return {
        "answer": answer_text,
        "sources": seen_headings,
        "source_url": settings.target_url,
    }
