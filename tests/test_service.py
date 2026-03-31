import pytest
from langchain_core.documents import Document

from rag.service import GuardrailViolationError, RagService


class FakeVectorStore:
    def __init__(self, docs_with_distance):
        self.docs_with_distance = docs_with_distance

    def similarity_search_with_score(self, question: str, k: int):
        return self.docs_with_distance[:k]


def test_query_blocks_cpf_input():
    service = RagService(vectorstore=FakeVectorStore([]))

    with pytest.raises(GuardrailViolationError):
        service.query(
            question="Meu CPF e 123.456.789-10",
            top_k=3,
            score_threshold=0.0,
        )


def test_query_returns_answer_and_chunks():
    vectorstore = FakeVectorStore(
        [(Document(page_content="Conteudo", metadata={"source": "dispneia.md"}), 0.0)]
    )
    service = RagService(vectorstore=vectorstore)

    result = service.query(question="dispneia", top_k=3, score_threshold=0.0)

    assert "answer" in result
    assert "chunks" in result
    assert "latency_ms" in result
    assert len(result["chunks"]) == 1
    assert result["chunks"][0]["source"] == "dispneia.md"
    assert 0.0 <= result["chunks"][0]["score"] <= 1.0
