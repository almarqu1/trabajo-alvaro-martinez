import json
import re
from dataclasses import dataclass
from typing import Any

from llama_index.llms.ollama import Ollama
from llama_index.llms.openai import OpenAI

from app.config import Settings


@dataclass
class StudyMapPayload:
    title: str
    summary: str
    outline: list[dict[str, Any]]
    source_refs: list[dict[str, str]]


@dataclass
class AnswerPayload:
    answer: str
    suggested_topics: list[str]


@dataclass
class EvaluationPayload:
    score: int
    feedback: str
    weak_topics: list[str]
    next_action: str


class BaseProvider:
    def generate_study_map(self, corpus: str, sources: list[str]) -> StudyMapPayload:
        raise NotImplementedError

    def answer_question(
        self,
        question: str,
        context: str,
        source_titles: list[str],
    ) -> AnswerPayload:
        raise NotImplementedError

    def generate_exam_question(
        self,
        topic: str,
        context: str,
        weak_topics: list[str],
        next_action: str,
    ) -> str:
        raise NotImplementedError

    def evaluate_answer(
        self,
        topic: str,
        question: str,
        user_answer: str,
        context: str,
    ) -> EvaluationPayload:
        raise NotImplementedError


class PromptJSONProvider(BaseProvider):
    def __init__(self, llm: Any, fallback: "MockProvider"):
        self.llm = llm
        self.fallback = fallback

    def _extract_json(self, raw_text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError("No se encontro un bloque JSON valido en la respuesta del modelo.")
        return json.loads(match.group(0))

    def _complete_json(self, prompt: str) -> dict[str, Any]:
        response = self.llm.complete(prompt)
        text = getattr(response, "text", str(response))
        return self._extract_json(text)

    def generate_study_map(self, corpus: str, sources: list[str]) -> StudyMapPayload:
        prompt = f"""
Devuelve JSON valido y nada mas con esta forma:
{{
  "title": "string",
  "summary": "string",
  "outline": [
    {{
      "title": "string",
      "summary": "string",
      "children": [{{"title": "string", "summary": "string", "children": [], "source_refs": ["string"]}}],
      "source_refs": ["string"]
    }}
  ],
  "source_refs": [{{"title": "string", "reason": "string"}}]
}}

Corpus academico:
{corpus}

Fuentes:
{sources}
""".strip()

        try:
            payload = self._complete_json(prompt)
            return StudyMapPayload(
                title=payload["title"],
                summary=payload["summary"],
                outline=payload["outline"],
                source_refs=payload["source_refs"],
            )
        except Exception:
            return self.fallback.generate_study_map(corpus, sources)

    def answer_question(
        self,
        question: str,
        context: str,
        source_titles: list[str],
    ) -> AnswerPayload:
        prompt = f"""
Devuelve JSON valido y nada mas con esta forma:
{{
  "answer": "string",
  "suggested_topics": ["string"]
}}

Pregunta:
{question}

Contexto recuperado:
{context}

Fuentes:
{source_titles}
""".strip()

        try:
            payload = self._complete_json(prompt)
            return AnswerPayload(
                answer=payload["answer"],
                suggested_topics=payload.get("suggested_topics", []),
            )
        except Exception:
            return self.fallback.answer_question(question, context, source_titles)

    def generate_exam_question(
        self,
        topic: str,
        context: str,
        weak_topics: list[str],
        next_action: str,
    ) -> str:
        prompt = f"""
Eres un tutor socratico. Devuelve solo una pregunta breve.

Tema: {topic}
Accion siguiente: {next_action}
Temas debiles: {weak_topics}
Contexto:
{context}
""".strip()
        try:
            response = self.llm.complete(prompt)
            return getattr(response, "text", str(response)).strip()
        except Exception:
            return self.fallback.generate_exam_question(topic, context, weak_topics, next_action)

    def evaluate_answer(
        self,
        topic: str,
        question: str,
        user_answer: str,
        context: str,
    ) -> EvaluationPayload:
        prompt = f"""
Devuelve JSON valido y nada mas con esta forma:
{{
  "score": 0,
  "feedback": "string",
  "weak_topics": ["string"],
  "next_action": "review|deepen|advance"
}}

Tema: {topic}
Pregunta: {question}
Respuesta del usuario: {user_answer}
Contexto de referencia:
{context}
""".strip()
        try:
            payload = self._complete_json(prompt)
            return EvaluationPayload(
                score=int(payload["score"]),
                feedback=payload["feedback"],
                weak_topics=payload.get("weak_topics", []),
                next_action=payload.get("next_action", "review"),
            )
        except Exception:
            return self.fallback.evaluate_answer(topic, question, user_answer, context)


class MockProvider(BaseProvider):
    def generate_study_map(self, corpus: str, sources: list[str]) -> StudyMapPayload:
        snippets = [segment.strip() for segment in corpus.split("\n\n") if segment.strip()]
        outline = []
        for index, source in enumerate(sources[:3], start=1):
            summary = snippets[index - 1][:220] if len(snippets) >= index else corpus[:220]
            outline.append(
                {
                    "title": f"Bloque {index}: {source}",
                    "summary": summary or "Resumen generado en modo fallback.",
                    "children": [],
                    "source_refs": [source],
                }
            )

        return StudyMapPayload(
            title="Mapa de estudio del corpus",
            summary="Estructura inicial generada a partir de los documentos disponibles.",
            outline=outline or [
                {
                    "title": "Tema principal",
                    "summary": corpus[:220] or "No hay suficiente contexto todavia.",
                    "children": [],
                    "source_refs": sources[:1],
                }
            ],
            source_refs=[{"title": source, "reason": "Fuente utilizada en el resumen"} for source in sources],
        )

    def answer_question(
        self,
        question: str,
        context: str,
        source_titles: list[str],
    ) -> AnswerPayload:
        answer = (
            f"Respuesta provisional para '{question}'. "
            f"El contexto apunta a que los documentos trabajan estos conceptos: {context[:280]}"
        )
        return AnswerPayload(answer=answer, suggested_topics=source_titles[:3])

    def generate_exam_question(
        self,
        topic: str,
        context: str,
        weak_topics: list[str],
        next_action: str,
    ) -> str:
        if next_action == "review" and weak_topics:
            return f"Explica de nuevo el punto debil '{weak_topics[0]}' dentro del tema '{topic}'."
        if next_action == "deepen":
            return f"Relaciona el tema '{topic}' con una implicacion practica del TFM."
        return f"Resume la idea central del tema '{topic}' usando el corpus cargado."

    def evaluate_answer(
        self,
        topic: str,
        question: str,
        user_answer: str,
        context: str,
    ) -> EvaluationPayload:
        context_keywords = {token.lower() for token in re.findall(r"[A-Za-zÀ-ÿ]{4,}", context)}
        answer_keywords = {token.lower() for token in re.findall(r"[A-Za-zÀ-ÿ]{4,}", user_answer)}
        overlap = len(context_keywords & answer_keywords)
        score = min(10, max(1, overlap // 2 + (2 if len(user_answer) > 120 else 0)))
        next_action = "review" if score < 5 else "deepen" if score < 8 else "advance"
        weak_topics = [topic] if score < 7 else []
        feedback = (
            "La respuesta necesita mas precision y referencias al corpus."
            if score < 5
            else "Respuesta correcta pero aun se puede profundizar."
            if score < 8
            else "Respuesta solida. Puedes avanzar a una pregunta mas exigente."
        )
        return EvaluationPayload(
            score=score,
            feedback=feedback,
            weak_topics=weak_topics,
            next_action=next_action,
        )


def build_ai_provider(settings: Settings) -> BaseProvider:
    fallback = MockProvider()
    backend = settings.llm_backend.lower()

    if backend in {"auto", "openai"} and settings.openai_api_key:
        llm = OpenAI(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )
        return PromptJSONProvider(llm=llm, fallback=fallback)

    if backend in {"auto", "ollama"} and settings.ollama_base_url:
        llm = Ollama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            request_timeout=120.0,
        )
        return PromptJSONProvider(llm=llm, fallback=fallback)

    return fallback
