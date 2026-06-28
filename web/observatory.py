"""
web/observatory.py — DAEG HYBRID Observatory (minimal).

Serves a small dashboard. The /hybrid page polls the API's /hybrid/telemetry
endpoint via JS fetch to render live alpha/beta balance, cognitive state, and
grad_std.

Run standalone:  uvicorn web.observatory:app --port 8080
"""
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE = Path(__file__).parent
app = FastAPI(title="DAEG HYBRID Observatory", docs_url=None)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")

# Set your deployment URL here
API_URL = os.getenv("API_URL", "https://your-deployment-url")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/hybrid", response_class=HTMLResponse)
async def hybrid(request: Request):
    return templates.TemplateResponse("hybrid.html", {
        "request": request,
        "api_url": API_URL,
    })
