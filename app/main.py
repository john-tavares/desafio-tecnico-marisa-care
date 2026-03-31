from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.logging_config import configure_logging
from app.schemas import (
    HealthResponse,
    RagChunkResponse,
    RagQueryRequest,
    RagQueryResponse,
    TriagePredictRequest,
)
from rag.ingestion import build_vectorstore
from rag.service import GuardrailViolationError, RagService

configure_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    vectorstore = build_vectorstore()
    app.state.rag_service = RagService(vectorstore=vectorstore)
    yield


app = FastAPI(
    title="Desafio Tecnico - Marisa.Care",
    description="Senior AI Engineer",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/rag/query", response_model=RagQueryResponse)
async def rag_query(payload: RagQueryRequest, request: Request) -> RagQueryResponse:
    rag_service: RagService = request.app.state.rag_service

    try:
        result = rag_service.query(
            question=payload.question,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
        )
    except GuardrailViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunks = [RagChunkResponse(**chunk) for chunk in result["chunks"]]

    return RagQueryResponse(answer=result["answer"], chunks=chunks)


@app.post("/triage/predict")
async def triage_predict(payload: TriagePredictRequest):
    raise HTTPException(status_code=501, detail="Not Implemented")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")
