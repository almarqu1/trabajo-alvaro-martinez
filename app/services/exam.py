from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import DocumentRecord, DocumentStatus, ExamSessionRecord, SessionStatus
from app.services.provider import EvaluationPayload, build_ai_provider
from app.services.rag import RAGService


def decide_next_action(score: int) -> str:
    if score < 5:
        return "review"
    if score < 8:
        return "deepen"
    return "advance"


class ExamService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = build_ai_provider(settings)
        self.rag = RAGService(settings)

    def start_session(self, db: Session, topic: str) -> ExamSessionRecord:
        self._ensure_corpus(db)
        normalized_topic = topic.strip() or "Repaso general"
        context, _ = self.rag.retrieve(normalized_topic)
        question = self.provider.generate_exam_question(
            topic=normalized_topic,
            context=context,
            weak_topics=[],
            next_action="start",
        )
        session = ExamSessionRecord(
            topic=normalized_topic,
            current_question=question,
            last_feedback="La sesion ha comenzado. Responde a la primera pregunta.",
            last_score=0,
            weak_topics=[],
            next_action="start",
            history=[],
            status=SessionStatus.active,
        )
        db.add(session)
        db.commit()
        db.refresh(session)
        return session

    def answer_session(
        self,
        db: Session,
        session_id: str,
        user_answer: str,
    ) -> ExamSessionRecord:
        session = db.get(ExamSessionRecord, session_id)
        if not session:
            raise ValueError("No existe la sesion solicitada.")

        if not user_answer.strip():
            raise ValueError("Debes escribir una respuesta antes de enviarla.")

        query = f"{session.topic}\n{session.current_question}"
        context, citations = self.rag.retrieve(query)
        evaluation = self.provider.evaluate_answer(
            topic=session.topic,
            question=session.current_question,
            user_answer=user_answer,
            context=context,
        )
        next_action = self._normalize_action(evaluation)
        next_question = self.provider.generate_exam_question(
            topic=session.topic,
            context=context,
            weak_topics=evaluation.weak_topics,
            next_action=next_action,
        )

        history = list(session.history or [])
        history.append(
            {
                "question": session.current_question,
                "user_answer": user_answer,
                "score": evaluation.score,
                "feedback": evaluation.feedback,
                "weak_topics": evaluation.weak_topics,
                "next_action": next_action,
                "next_question": next_question,
                "citations": citations,
            }
        )

        session.history = history
        session.last_feedback = evaluation.feedback
        session.last_score = evaluation.score
        session.weak_topics = evaluation.weak_topics
        session.next_action = next_action
        session.current_question = next_question
        db.commit()
        db.refresh(session)
        return session

    def _ensure_corpus(self, db: Session) -> None:
        count = db.scalar(
            select(func.count())
            .select_from(DocumentRecord)
            .where(DocumentRecord.status == DocumentStatus.indexed)
        )
        if not count:
            raise ValueError("Debes indexar documentos antes de iniciar un examen.")

    def _normalize_action(self, evaluation: EvaluationPayload) -> str:
        if evaluation.next_action in {"review", "deepen", "advance"}:
            return evaluation.next_action
        return decide_next_action(evaluation.score)
