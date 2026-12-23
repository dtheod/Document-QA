"""App settings, read from environment variables or the repo's .env file."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Document-QA/.env; in Docker the variables come from the container environment instead
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    openai_api_key: str
    openai_model_name: str = "gpt-6-luna"
    embedding_model: str = "text-embedding-3-small"
    hf_token: str | None = None  # only needed by the injection check
    # dense: Chroma similarity only (legacy). hybrid: BM25 + dense fused with RRF.
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    # Child chunks fetched from each first-stage retriever before fusion
    retrieval_candidate_k: int = 20
    rrf_k: int = 60
    # Cross-encoder rerank is off by default: it downloads a model and adds latency
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_k: int = 50
    # MLflow server that receives a trace of every workflow run; tracing is off when unset
    mlflow_tracking_uri: str | None = None
    # Comma-separated list of origins allowed to call the API
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value):
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("retrieval_mode", mode="before")
    @classmethod
    def normalize_retrieval_mode(cls, value):
        if isinstance(value, str):
            return value.strip().lower()
        return value


settings = Settings()
