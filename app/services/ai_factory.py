from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding

from app.config import Settings


def build_embed_model(settings: Settings):
    backend = settings.llm_backend.lower()

    if backend in {"auto", "openai"} and settings.openai_api_key:
        return OpenAIEmbedding(
            api_key=settings.openai_api_key,
            model=settings.openai_embed_model,
        )

    if backend in {"auto", "ollama"} and settings.ollama_base_url:
        return OllamaEmbedding(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_embed_model,
        )

    raise RuntimeError(
        "No se ha configurado un modelo de embeddings. Define OPENAI_API_KEY o OLLAMA_BASE_URL."
    )
