"""HTTP API and static page."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .service import ARTIFACTS, Recommender

WEB = Path(__file__).parent / "web"
app = FastAPI(title="safe-longtail")
engine = Recommender()


class Request(BaseModel):
    liked: Annotated[list[int], Field(min_length=3, max_length=200)]
    limit: str = "0.01"


@app.get("/api/search")
def search(q: Annotated[str, Query(max_length=100)] = ""):
    return engine.search(q)


@app.post("/api/recommend")
def recommend(request: Request):
    try:
        return engine.recommend(request.liked, request.limit)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/api/metrics")
def metrics():
    return {"metrics": json.loads((ARTIFACTS / "metrics.json").read_text()), "policy": engine.policy}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
