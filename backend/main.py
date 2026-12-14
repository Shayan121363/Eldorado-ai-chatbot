"""FastAPI backend for the Eldorado.gg Fortnite Boosting AI Chatbot."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.genai.errors import APIError as GeminiAPIError
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.config import BUNDLED_KNOWLEDGE_FILE, KNOWLEDGE_FILE, settings
from backend.rag import SUGGESTED_QUESTIONS, generate_answer
from backend.scraper import scrape_eldorado_page
from backend.vectorstore import build_and_save_vectorstore, vectorstore_exists

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Eldorado.gg Fortnite Boosting AI Chatbot API",
    description="RAG-powered Q&A backend grounded in Eldorado.gg public Fortnite Boosting info.",
    version="1.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_widget_demo() -> FileResponse:
    """Serve the standalone HTML/CSS/JS floating chat widget demo page."""
    return FileResponse(FRONTEND_DIR / "index.html")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=30)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")
        return cleaned


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    source_url: str


class HealthResponse(BaseModel):
    status: str
    knowledge_cached: bool
    vectorstore_ready: bool
    llm_configured: bool
    chat_model: str
    embedding_model: str
    target_url: str


class RefreshResponse(BaseModel):
    status: str
    title: str
    sections_extracted: int
    chunks_indexed: int
    scraped_at: str


class SuggestedQuestionsResponse(BaseModel):
    questions: list[str]


def _handle_gemini_error(exc: GeminiAPIError) -> HTTPException:
    """Map Gemini API errors to clean HTTP status codes and messages."""
    code = getattr(exc, "code", None) or 502
    if code in (401, 403):
        return HTTPException(
            status_code=401,
            detail="Invalid or unauthorized Gemini API key. Please check GEMINI_API_KEY in .env.",
        )
    if code == 429:
        return HTTPException(
            status_code=429,
            detail="Gemini API rate limit or quota exceeded. Please wait a moment and try again.",
        )
    return HTTPException(status_code=502, detail=f"Gemini service error: {exc}")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service health and knowledge base readiness."""
    key = (settings.gemini_api_key or "").strip()
    llm_configured = bool(key and key != "your_gemini_api_key_here")
    return HealthResponse(
        status="ok",
        knowledge_cached=KNOWLEDGE_FILE.exists() or BUNDLED_KNOWLEDGE_FILE.exists(),
        vectorstore_ready=vectorstore_exists(),
        llm_configured=llm_configured,
        chat_model=settings.gemini_chat_model,
        embedding_model=settings.gemini_embedding_model,
        target_url=settings.target_url,
    )


@app.get("/suggested-questions", response_model=SuggestedQuestionsResponse)
async def get_suggested_questions() -> SuggestedQuestionsResponse:
    """Return curated starter questions for the chat interface."""
    return SuggestedQuestionsResponse(questions=SUGGESTED_QUESTIONS)


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(settings.rate_limit)
async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    """Answer a user question using RAG over Eldorado.gg Fortnite Boosting content."""
    try:
        history_dicts = [msg.model_dump() for msg in payload.history]
        result = generate_answer(payload.question, history_dicts)
        return ChatResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except GeminiAPIError as exc:
        raise _handle_gemini_error(exc) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate response: {exc}",
        ) from exc


@app.post("/refresh-knowledge", response_model=RefreshResponse)
@limiter.limit("5/minute")
async def refresh_knowledge(request: Request) -> RefreshResponse:
    """Re-scrape Eldorado.gg Fortnite Boosting page and rebuild the vector index."""
    try:
        knowledge = scrape_eldorado_page()
        _, chunk_count = build_and_save_vectorstore(knowledge)
        return RefreshResponse(
            status="refreshed",
            title=knowledge.get("title", "Eldorado.gg Fortnite Boosting"),
            sections_extracted=knowledge.get("section_count", 0),
            chunks_indexed=chunk_count,
            scraped_at=knowledge.get("scraped_at", ""),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GeminiAPIError as exc:
        raise _handle_gemini_error(exc) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to refresh knowledge base: {exc}",
        ) from exc
