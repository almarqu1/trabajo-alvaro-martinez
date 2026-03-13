from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import DocumentRecord, DocumentStatus, StudyMapRecord
from app.services.provider import StudyMapPayload, build_ai_provider


class StudyMapService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = build_ai_provider(settings)

    def generate(self, db: Session) -> StudyMapRecord:
        documents = db.scalars(
            select(DocumentRecord)
            .where(DocumentRecord.status == DocumentStatus.indexed)
            .order_by(DocumentRecord.created_at.asc())
        ).all()
        if not documents:
            raise ValueError("Debes indexar al menos un documento antes de generar el mapa.")

        sources = [document.title for document in documents]
        corpus_parts: list[str] = []
        remaining = self.settings.max_context_chars
        for document in documents:
            if not document.content_text:
                continue
            excerpt = document.content_text[:remaining]
            corpus_parts.append(f"# {document.title}\n{excerpt}")
            remaining -= len(excerpt)
            if remaining <= 0:
                break

        payload: StudyMapPayload = self.provider.generate_study_map(
            corpus="\n\n".join(corpus_parts),
            sources=sources,
        )

        study_map = StudyMapRecord(
            title=payload.title,
            summary=payload.summary,
            outline_json=payload.outline,
            source_refs=payload.source_refs,
        )
        db.add(study_map)
        db.commit()
        db.refresh(study_map)
        return study_map
