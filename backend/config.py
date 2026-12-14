"""Configuration management for the Eldorado.gg Fortnite Boosting AI Chatbot."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory (eldorado-ai-chatbot/)
BASE_DIR = Path(__file__).resolve().parent.parent
IS_VERCEL = os.getenv("VERCEL") == "1"

# Read-only bundled directories (committed in repo)
BUNDLED_DATA_DIR = BASE_DIR / "data"
BUNDLED_VECTORSTORE_DIR = BASE_DIR / "vectorstore"

# Writable storage directories (/tmp on Vercel serverless, local folders otherwise)
DATA_DIR = Path("/tmp/eldorado_data") if IS_VERCEL else BUNDLED_DATA_DIR
VECTORSTORE_DIR = Path("/tmp/eldorado_vectorstore") if IS_VERCEL else BUNDLED_VECTORSTORE_DIR
KNOWLEDGE_FILE = DATA_DIR / "eldorado_fortnite_boosting.json"
BUNDLED_KNOWLEDGE_FILE = BUNDLED_DATA_DIR / "eldorado_fortnite_boosting.json"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    target_url: str = "https://www.eldorado.gg/fortnite-boosting/b/16-4"
    backend_url: str = "http://127.0.0.1:8000"
    rate_limit: str = "30/minute"

    # Chunking and retrieval tuning
    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_k: int = 5

    # HTTP scraping settings
    request_timeout: int = 15
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Ensure storage directories exist at startup
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
