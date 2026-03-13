from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy.engine import URL, make_url

from app.config import Settings
from app.models import DocumentRecord
from app.services.ai_factory import build_embed_model


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def ingest_document(self, record: DocumentRecord) -> str:
        input_path = Path(record.file_path)
        documents = SimpleDirectoryReader(input_files=[str(input_path)]).load_data()
        if not documents:
            raise ValueError(f"No se pudo leer contenido desde {input_path.name}.")

        for document in documents:
            document.metadata.update(
                {
                    "document_id": record.id,
                    "title": record.title,
                    "source": record.source,
                    "type": record.type,
                    "file_name": input_path.name,
                }
            )

        combined_text = "\n\n".join(document.text for document in documents).strip()
        if not combined_text:
            raise ValueError(f"El documento {input_path.name} no contiene texto legible.")

        vector_store = self._build_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        embed_model = build_embed_model(self.settings)
        VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=False,
        )
        return combined_text

    def _build_vector_store(self) -> PGVectorStore:
        url = make_url(self.settings.database_url)
        if not isinstance(url, URL) or not str(url.drivername).startswith("postgresql"):
            raise RuntimeError("PGVector requiere una DATABASE_URL de PostgreSQL.")

        return PGVectorStore.from_params(
            database=url.database or "",
            host=url.host or "localhost",
            password=url.password or "",
            port=str(url.port or 5432),
            user=url.username or "",
            table_name=self.settings.vector_store_table,
            embed_dim=self.settings.embed_dim,
            hybrid_search=True,
            perform_setup=True,
        )
