from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy
from langchain_core.documents import Document


DATA_DIR = Path("data")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TOP_K = 3
DEFAULT_SCORE_THRESHOLD = 0.2
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def load_markdown_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    documents = []

    for file_path in sorted(data_dir.glob("*.md")):
        content = file_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                page_content=content,
                metadata={"source": file_path.name},
            )
        )

    if not documents:
        raise FileNotFoundError(f"Nenhum arquivo .md encontrado em {data_dir.resolve()}")

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS_TO_SPLIT_ON)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks: list[Document] = []

    for document in documents:
        header_chunks = header_splitter.split_text(document.page_content)
        for header_chunk in header_chunks:
            merged_metadata = {**document.metadata, **header_chunk.metadata}
            doc_with_headers = Document(
                page_content=header_chunk.page_content,
                metadata=merged_metadata,
            )
            chunks.extend(text_splitter.split_documents([doc_with_headers]))

    return chunks


def build_vectorstore(
    data_dir: Path = DATA_DIR,
) -> FAISS:
    pages = load_markdown_documents(data_dir)
    docs = split_documents(pages)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, show_progress=False)
    return FAISS.from_documents(
        docs,
        embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )


def retrieve_chunks(
    vectorstore: FAISS,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[tuple[Document, float]]:
    docs_with_distance = vectorstore.similarity_search_with_score(question, k=top_k)
    results: list[tuple[Document, float]] = []

    for doc, distance in docs_with_distance:
        similarity = 1.0 / (1.0 + max(float(distance), 0.0))
        if similarity >= score_threshold:
            results.append((doc, similarity))

    return results


def serialize_documents(scored_documents: list[tuple[Document, float]]) -> list[dict]:
    serialized = []

    for index, (doc, score) in enumerate(scored_documents, start=1):
        serialized.append(
            {
                "chunk_id": index,
                "source": doc.metadata.get("source", "desconhecida"),
                "content": doc.page_content,
                "score": round(float(score), 4),
            }
        )

    return serialized


def build_mock_response(scored_documents: list[tuple[Document, float]]) -> str:
    if not scored_documents:
        return ("Nenhum chunk relevante foi recuperado.")
    return ("Resposta mockada com base exclusivamente nos chunks recuperados.")
