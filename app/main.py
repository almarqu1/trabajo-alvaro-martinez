import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import engine, get_db
from app.models import Base, DocumentRecord, DocumentStatus, ExamSessionRecord, StudyMapRecord
from app.services.exam import ExamService
from app.services.qa import QAService
from app.services.rag import RAGService
from app.services.study_map import StudyMapService

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI) -> Iterator[None]:
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)

templates = Jinja2Templates(directory=str(Path("app/templates")))
app.mount("/static", StaticFiles(directory="app/static"), name="static")


def render_page(request: Request, section: str) -> dict:
    return {
        "request": request,
        "app_name": settings.app_name,
        "active_nav": section,
    }


def list_documents(db: Session) -> list[DocumentRecord]:
    return db.scalars(select(DocumentRecord).order_by(DocumentRecord.created_at.desc())).all()


def render_library(
    request: Request,
    db: Session,
    message: str = "",
    errors: list[str] | None = None,
):
    context = render_page(request, "library")
    context.update(
        {
            "documents": list_documents(db),
            "message": message or "Sube documentos para empezar a construir tu corpus de estudio.",
            "errors": errors or [],
        }
    )
    return templates.TemplateResponse("library.html", context)


@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse(url="/library", status_code=303)


@app.get("/library")
async def library(request: Request, db: Session = Depends(get_db)):
    return render_library(
        request,
        db,
        message="Persistencia e ingesta disponibles. Los documentos se indexaran al subirlos.",
    )


@app.post("/library/upload")
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    source: str = Form("manual"),
    db: Session = Depends(get_db),
):
    service = RAGService(settings)
    errors: list[str] = []
    indexed = 0

    for upload in files:
        original_name = Path(upload.filename or "documento.txt").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md"}:
            errors.append(f"{original_name}: formato no soportado.")
            continue

        document_id = str(uuid.uuid4())
        stored_path = settings.uploads_dir / f"{document_id}{suffix}"
        stored_path.write_bytes(await upload.read())

        record = DocumentRecord(
            id=document_id,
            title=Path(original_name).stem,
            type=suffix.removeprefix("."),
            source=source,
            status=DocumentStatus.pending,
            file_path=str(stored_path),
        )
        db.add(record)
        db.flush()

        try:
            record.content_text = service.ingest_document(record)
            record.status = DocumentStatus.indexed
            indexed += 1
        except Exception as exc:  # pragma: no cover - depende del proveedor externo
            record.status = DocumentStatus.failed
            record.error_message = str(exc)
            errors.append(f"{original_name}: {exc}")

        db.commit()

    message = f"Se procesaron {len(files)} archivo(s). Indexados correctamente: {indexed}."
    return render_library(request, db, message=message, errors=errors)


@app.get("/study-map")
async def study_map(request: Request, db: Session = Depends(get_db)):
    latest_map = db.scalars(select(StudyMapRecord).order_by(StudyMapRecord.created_at.desc())).first()
    context = render_page(request, "study_map")
    context.update({"study_map": latest_map, "message": ""})
    return templates.TemplateResponse("study_map.html", context)


@app.post("/study-map/generate")
async def generate_study_map(request: Request, db: Session = Depends(get_db)):
    service = StudyMapService(settings)
    latest_map = None
    message = ""
    try:
        latest_map = service.generate(db)
        message = "Mapa de estudio generado correctamente."
    except Exception as exc:  # pragma: no cover - depende del proveedor externo
        db.rollback()
        message = str(exc)
        try:
            latest_map = db.scalars(select(StudyMapRecord).order_by(StudyMapRecord.created_at.desc())).first()
        except Exception:
            latest_map = None

    context = render_page(request, "study_map")
    context.update({"study_map": latest_map, "message": message})
    return templates.TemplateResponse("study_map.html", context)


@app.get("/ask")
async def ask(request: Request):
    context = render_page(request, "ask")
    context.update({"answer": None, "citations": [], "message": ""})
    return templates.TemplateResponse("ask.html", context)


@app.post("/ask")
async def answer_question(
    request: Request,
    question: str = Form(...),
    db: Session = Depends(get_db),
):
    service = QAService(settings)
    answer = None
    citations: list[dict[str, object]] = []
    message = ""
    try:
        answer, citations = service.ask(db, question)
        message = "Respuesta generada a partir del corpus indexado."
    except Exception as exc:  # pragma: no cover - depende del proveedor externo
        message = str(exc)

    context = render_page(request, "ask")
    context.update({"answer": answer, "citations": citations, "message": message, "question": question})
    return templates.TemplateResponse("ask.html", context)


@app.get("/exam")
async def exam(request: Request, session_id: str | None = None, db: Session = Depends(get_db)):
    if session_id:
        latest_session = db.get(ExamSessionRecord, session_id)
    else:
        latest_session = db.scalars(
            select(ExamSessionRecord).order_by(ExamSessionRecord.updated_at.desc())
        ).first()
    context = render_page(request, "exam")
    context.update(
        {
            "session": latest_session,
            "history": latest_session.history if latest_session else [],
            "message": "",
        }
    )
    return templates.TemplateResponse("exam.html", context)


@app.post("/exam/start")
async def start_exam(
    request: Request,
    topic: str = Form("Repaso general"),
    db: Session = Depends(get_db),
):
    service = ExamService(settings)
    session = None
    history: list[dict[str, object]] = []
    message = ""
    try:
        session = service.start_session(db, topic)
        history = session.history
        message = "Sesion iniciada correctamente."
    except Exception as exc:  # pragma: no cover - depende del proveedor externo
        db.rollback()
        message = str(exc)

    context = render_page(request, "exam")
    context.update({"session": session, "history": history, "message": message})
    return templates.TemplateResponse("exam.html", context)


@app.post("/exam/{session_id}/answer")
async def answer_exam(
    request: Request,
    session_id: str,
    user_answer: str = Form(...),
    db: Session = Depends(get_db),
):
    service = ExamService(settings)
    session = None
    history: list[dict[str, object]] = []
    message = ""
    try:
        session = service.answer_session(db, session_id, user_answer)
        history = session.history
        message = "Respuesta evaluada. Ya tienes la siguiente pregunta."
    except Exception as exc:  # pragma: no cover - depende del proveedor externo
        db.rollback()
        try:
            session = db.get(ExamSessionRecord, session_id)
            history = session.history if session else []
        except Exception:
            session = None
            history = []
        message = str(exc)

    context = render_page(request, "exam")
    context.update({"session": session, "history": history, "message": message})
    return templates.TemplateResponse("exam.html", context)
