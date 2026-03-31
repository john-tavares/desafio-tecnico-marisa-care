from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from rag.service import GuardrailViolationError


def test_post_rag_query_returns_answer_and_chunks():
    fake_result = {
        "answer": "Resposta mockada",
        "chunks": [
            {
                "chunk_id": 1,
                "source": "dispneia.md",
                "content": "Dispneia e falta de ar",
                "score": 0.91,
            }
        ],
        "latency_ms": 10.0,
    }

    with patch("app.main.build_vectorstore", return_value=object()):
        with patch("app.main.RagService.query", return_value=fake_result):
            with TestClient(app) as client:
                response = client.post(
                    "/rag/query",
                    json={
                        "question": "O que e dispneia?",
                        "top_k": 3,
                        "score_threshold": 0.2,
                    },
                )

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "Resposta mockada"
    assert len(payload["chunks"]) == 1
    assert payload["chunks"][0]["source"] == "dispneia.md"
    assert "score" in payload["chunks"][0]


def test_post_rag_query_returns_400_when_guardrail_is_triggered():
    with patch("app.main.build_vectorstore", return_value=object()):
        with patch(
            "app.main.RagService.query",
            side_effect=GuardrailViolationError("Entrada bloqueada por PII."),
        ):
            with TestClient(app) as client:
                response = client.post(
                    "/rag/query",
                    json={
                        "question": "Meu CPF e 123.456.789-10",
                        "top_k": 3,
                        "score_threshold": 0.2,
                    },
                )

    assert response.status_code == 400
    assert response.json()["detail"] == "Entrada bloqueada por PII."
