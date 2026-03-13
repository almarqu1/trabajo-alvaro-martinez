from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import DocumentRecord, DocumentStatus
from app.services.provider import AnswerPayload, build_ai_provider
from app.services.rag import RAGService


class QAService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = build_ai_provider(settings)
        self.rag = RAGService(settings)

    def ask(self, db: Session, question: str) -> tuple[AnswerPayload, list[dict[str, object]]]:
        count = db.scalar(
            select(func.count())
            .select_from(DocumentRecord)
            .where(DocumentRecord.status == DocumentStatus.indexed)
        )
        if not count:
            raise ValueError("Debes indexar documentos antes de hacer preguntas.")

        context, citations = self.rag.retrieve(question)
        if not citations:
            raise ValueError("No se encontraron citas relevantes para esa pregunta.")

        source_titles = [str(citation["title"]) for citation in citations]
        answer = self.provider.answer_question(question, context, source_titles)
        return answer, citations
