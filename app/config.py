from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Atenea TFM Coach"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/atenea"
    uploads_dir: Path = Field(default=Path("app_data/uploads"))
    vector_store_table: str = "atenea_chunks"
    llm_backend: str = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:0.5b"
    ollama_embed_model: str = "qwen3-embedding:0.6b"
    embed_dim: int = 1024
    max_context_chars: int = 16000
    similarity_top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return settings
