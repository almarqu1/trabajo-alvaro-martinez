from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import engine, get_db
from app.models import Base, DocumentRecord, ExamSessionRecord, StudyMapRecord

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


@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse(url="/library", status_code=303)


@app.get("/library")
async def library(request: Request, db: Session = Depends(get_db)):
    documents = db.scalars(select(DocumentRecord).order_by(DocumentRecord.created_at.desc())).all()
    context = render_page(request, "library")
    context.update(
        {
            "documents": documents,
            "message": "Persistencia conectada. La siguiente iteracion activara la carga y la indexacion.",
        }
    )
    return templates.TemplateResponse("library.html", context)


@app.get("/study-map")
async def study_map(request: Request, db: Session = Depends(get_db)):
    latest_map = db.scalars(select(StudyMapRecord).order_by(StudyMapRecord.created_at.desc())).first()
    context = render_page(request, "study_map")
    context.update({"study_map": latest_map})
    return templates.TemplateResponse("study_map.html", context)


@app.get("/ask")
async def ask(request: Request):
    context = render_page(request, "ask")
    context.update({"answer": None, "citations": []})
    return templates.TemplateResponse("ask.html", context)


@app.get("/exam")
async def exam(request: Request, db: Session = Depends(get_db)):
    latest_session = db.scalars(
        select(ExamSessionRecord).order_by(ExamSessionRecord.updated_at.desc())
    ).first()
    context = render_page(request, "exam")
    context.update(
        {
            "session": latest_session,
            "history": latest_session.history if latest_session else [],
        }
    )
    return templates.TemplateResponse("exam.html", context)
