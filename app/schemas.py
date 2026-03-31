from pydantic import BaseModel, Field

from rag.ingestion import DEFAULT_SCORE_THRESHOLD, DEFAULT_TOP_K


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pergunta do usuario")
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=10, description="Quantidade de chunks recuperados")
    score_threshold: float = Field(
        DEFAULT_SCORE_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Limiar minimo de similaridade para retornar chunks",
    )

class RagChunkResponse(BaseModel):
    chunk_id: int
    source: str
    content: str
    score: float


class RagQueryResponse(BaseModel):
    answer: str
    chunks: list[RagChunkResponse]


class TriagePredictRequest(BaseModel):
    complaint: str = Field(..., min_length=1, description="Queixa principal do paciente")


class TriageFeatureImportanceItem(BaseModel):
    feature: str
    importance: float = Field(..., ge=0.0, le=1.0)


class TriagePredictResponse(BaseModel):
    urgency_class: str
    feature_importance_local: list[TriageFeatureImportanceItem]


class HealthResponse(BaseModel):
    status: str
