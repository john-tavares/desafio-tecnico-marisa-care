import json
import logging
import re
from time import perf_counter

from langchain_community.vectorstores import FAISS

from rag.ingestion import build_mock_response, retrieve_chunks, serialize_documents


CPF_REGEX = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
logger = logging.getLogger("rag.query")


class GuardrailViolationError(ValueError):
    pass


class RagService:
    def __init__(self, vectorstore: FAISS):
        self.vectorstore = vectorstore

    def _validate_question(self, question: str) -> None:
        if CPF_REGEX.search(question):
            raise GuardrailViolationError("Entrada bloqueada por PII: CPF detectado na pergunta.")

    def query(self, question: str, top_k: int, score_threshold: float) -> dict:
        start = perf_counter()
        try:
            self._validate_question(question)
        except GuardrailViolationError:
            latency_ms = round((perf_counter() - start) * 1000, 2)
            logger.info(
                json.dumps(
                    {
                        "question": question,
                        "chunks": [],
                        "answer": "Consulta bloqueada por guardrail de PII.",
                        "latency_ms": latency_ms,
                    },
                    ensure_ascii=False,
                )
            )
            raise

        scored_documents = retrieve_chunks(
            vectorstore=self.vectorstore,
            question=question,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        answer = build_mock_response(scored_documents)
        chunks = serialize_documents(scored_documents)
        latency_ms = round((perf_counter() - start) * 1000, 2)

        logger.info(
            json.dumps(
                {
                    "question": question,
                    "chunks": chunks,
                    "answer": answer,
                    "latency_ms": latency_ms,
                },
                ensure_ascii=False,
            )
        )

        return {"answer": answer, "chunks": chunks, "latency_ms": latency_ms}
