from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import get_settings

settings = get_settings()
app = FastAPI(title=settings.app_name)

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
async def library(request: Request):
    context = render_page(request, "library")
    context.update(
        {
            "documents": [],
            "message": "La biblioteca se activara al conectar la persistencia y la ingesta.",
        }
    )
    return templates.TemplateResponse("library.html", context)


@app.get("/study-map")
async def study_map(request: Request):
    context = render_page(request, "study_map")
    context.update({"study_map": None})
    return templates.TemplateResponse("study_map.html", context)


@app.get("/ask")
async def ask(request: Request):
    context = render_page(request, "ask")
    context.update({"answer": None, "citations": []})
    return templates.TemplateResponse("ask.html", context)


@app.get("/exam")
async def exam(request: Request):
    context = render_page(request, "exam")
    context.update({"session": None, "history": []})
    return templates.TemplateResponse("exam.html", context)
