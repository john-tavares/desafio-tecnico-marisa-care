from pathlib import Path

from langchain_core.documents import Document

from rag.ingestion import load_markdown_documents, retrieve_chunks, split_documents


class FakeVectorStore:
    def __init__(self, docs_with_distance):
        self.docs_with_distance = docs_with_distance

    def similarity_search_with_score(self, question: str, k: int):
        return self.docs_with_distance[:k]


def test_load_markdown_documents_uses_filename_as_source():
    docs = load_markdown_documents(Path("data"))
    sources = {doc.metadata["source"] for doc in docs}

    assert "dispneia.md" in sources
    assert all("/" not in source and "\\" not in source for source in sources)


def test_split_documents_preserves_header_metadata():
    docs = [
        Document(
            page_content="# Protocolo\n## Definicao\nDispneia importante.",
            metadata={"source": "dispneia.md"},
        )
    ]

    chunks = split_documents(docs)

    assert len(chunks) >= 1
    assert any(chunk.metadata.get("h1") == "Protocolo" for chunk in chunks)
    assert any(chunk.metadata.get("h2") == "Definicao" for chunk in chunks)
    assert all(chunk.metadata.get("source") == "dispneia.md" for chunk in chunks)


def test_retrieve_chunks_applies_score_threshold():
    fake_docs = [
        (Document(page_content="A", metadata={"source": "a.md"}), 0.0),
        (Document(page_content="B", metadata={"source": "b.md"}), 9.0),
    ]
    vectorstore = FakeVectorStore(fake_docs)

    results = retrieve_chunks(
        vectorstore=vectorstore,
        question="teste",
        top_k=2,
        score_threshold=0.5,
    )

    assert len(results) == 1
    kept_doc, kept_score = results[0]
    assert kept_doc.metadata["source"] == "a.md"
    assert kept_score == 1.0
