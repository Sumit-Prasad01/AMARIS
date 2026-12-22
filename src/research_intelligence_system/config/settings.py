from __future__ import annotations

from typing import Optional

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OPENROUTER_API_KEY: Optional[str] = None
    TAVILY_API_KEY: Optional[str] = None
    HF_TOKEN: Optional[str] = None
    HUGGINGFACEHUB_API_TOKEN: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "HUGGINGFACEHUB_API_TOKEN",
            "HUGGINFACEHUB_API_TOKEN",
        ),
    )

    FRONTEND_ORIGIN_URL: str = "http://localhost:8501"
    BACKEND_ORIGIN_URL: str = "http://127.0.0.1:8000/api/v1"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = ""
    QDRANT_URL: str = "http://127.0.0.1:6333"
    SECRET_KEY: str = ""
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    COOKIE_SECRET: Optional[str] = None
    NEO4J_URI: str = "bolt://127.0.0.1:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = ""
    PDF_PARSER: str = "docling"  # docling | pymupdf | legacy
    DOCLING_DEVICE: str = "cpu"  # cpu | cuda (cpu keeps 0 MB VRAM on 4 GB GPU)
    DOCLING_ENABLE_OCR: bool = True
    EXTRACT_FIGURES: bool = True
    ENABLE_FIGURE_VLM: bool = True
    OPENROUTER_DEFAULT_MODEL: str = "openrouter/free"
    OPENROUTER_VLM_MODEL: str = "openrouter/free"
    OPENROUTER_FALLBACK_MODELS: str = "nvidia/nemotron-3.5-super-vl:free,google/gemma-4-31b-it:free"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    VLM_MAX_FIGURES_PER_PAPER: int = 8
    OPENALEX_EMAIL: Optional[str] = None
    SEMANTIC_SCHOLAR_API_KEY: Optional[str] = None
    REFERENCE_MAX_RESOLVE: int = 40
    SCHOLAR_CACHE_TTL_SECONDS: int = 86400
    GPU_BUDGET_GB: float = 3.0
    FORCE_CPU: bool = False
    RESIDENT_MODELS: str = "embedder,reranker"
    VERIFIER_BACKEND: str = "reranker"  # reranker | nli
    NLI_MODEL_NAME: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    VERIFIER_SUMMARY_THRESHOLD: float = 0.50
    VERIFIER_TRIPLE_THRESHOLD: float = 0.40
    VERIFIER_GAP_THRESHOLD: float = 0.45
    QA_ABSTENTION_THRESHOLD: float = 0.25
    # Phase 16: configurable retrieval & chunking
    EMBEDDING_MODEL_NAME: str = ""
    EMBEDDING_DIM: int = 384
    EMBEDDING_QUERY_PREFIX: str = ""
    QDRANT_COLLECTION_PER_MODEL: bool = False
    CONTEXTUAL_CHUNK_HEADERS: bool = True
    ENABLE_MULTI_QUERY: bool = False
    ENABLE_MMR_DIVERSIFY: bool = True
    MMR_LAMBDA: float = 0.75

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() == "production"

    @property
    def HUGGINFACEHUB_API_TOKEN(self) -> Optional[str]:
        """Backwards-compatible alias for the historical typo."""
        return self.HUGGINGFACEHUB_API_TOKEN


_WEAK_SECRET_MARKERS = (
    "replace-with",
    "change_me",
    "changeme",
    "your-secret",
    "secret-key-here",
)


def validate_startup_security(cfg: Optional[Settings] = None) -> None:
    """Fail fast when SECRET_KEY is missing, short (<32 chars), or placeholder."""
    target = cfg or settings
    key = (target.SECRET_KEY or "").strip()
    lowered = key.lower()
    if len(key) < 32 or any(marker in lowered for marker in _WEAK_SECRET_MARKERS):
        raise RuntimeError(
            "Insecure SECRET_KEY: must be at least 32 characters and not a placeholder value."
        )


settings = Settings()
