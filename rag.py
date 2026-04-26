from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Iterable

warnings.filterwarnings(
    "ignore",
    message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.",
    category=UserWarning,
)

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "chroma_db"
COLLECTION_NAME = "pdf_rag"
LANGSMITH_RUN_TAGS = ["pdf-rag", "langchain-rag-sample"]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_embeddings(provider: str) -> Embeddings:
    if provider == "openai":
        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    if provider == "ollama":
        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL"),
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")


def get_chat_model(provider: str):
    if provider == "openai":
        return ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"), temperature=0)
    if provider == "ollama":
        return ChatOllama(
            model=os.getenv("OLLAMA_CHAT_MODEL", "gemma4:latest"),
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=0,
        )
    raise ValueError(f"Unsupported chat provider: {provider}")


def load_and_split(pdf_path: Path) -> list[Document]:
    pdf_path = Path(pdf_path)
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    text_pages = [page for page in pages if page.page_content.strip()]
    if not text_pages:
        raise ValueError(
            "No extractable text was found in this PDF. If it is a scanned document, run OCR first and upload the OCR'd PDF."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [chunk for chunk in splitter.split_documents(text_pages) if chunk.page_content.strip()]
    if not chunks:
        raise ValueError("The PDF text was loaded, but no non-empty chunks were produced.")

    for chunk_number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk"] = chunk_number
        chunk.metadata["source"] = pdf_path.name
    return chunks


def build_index(pdf_path: Path, db_dir: Path, embeddings: Embeddings, reset: bool) -> Chroma:
    chunks = load_and_split(pdf_path)
    target_dir = Path(db_dir)
    build_dir = target_dir
    temp_dir = None

    if reset:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}-", dir=target_dir.parent))
        build_dir = temp_dir

    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=str(build_dir),
        )

        if temp_dir is not None:
            if target_dir.exists():
                shutil.rmtree(target_dir)
            temp_dir.replace(target_dir)
    except Exception:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    print(f"Indexed {len(chunks)} chunks from {pdf_path.name} into {target_dir}")
    return vectorstore


def open_index(db_dir: Path, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )


def format_docs(docs: Iterable[Document]) -> str:
    formatted = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page")
        page_label = f"page {page + 1}" if isinstance(page, int) else "unknown page"
        formatted.append(f"[{index}] {doc.metadata.get('source', 'PDF')}, {page_label}\n{doc.page_content}")
    return "\n\n".join(formatted)


def format_sources(docs: Iterable[Document]) -> str:
    lines = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page")
        page_label = f"page {page + 1}" if isinstance(page, int) else "unknown page"
        chunk = doc.metadata.get("chunk", "?")
        lines.append(f"[{index}] {doc.metadata.get('source', 'PDF')} - {page_label}, chunk {chunk}")
    return "\n".join(lines)


def retrieve(question: str, db_dir: Path, embeddings: Embeddings, k: int) -> list[Document]:
    vectorstore = open_index(db_dir, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k}).with_config(
        {
            "run_name": "retrieve_pdf_context",
            "tags": LANGSMITH_RUN_TAGS,
            "metadata": {"collection": COLLECTION_NAME, "k": k},
        }
    )
    return retriever.invoke(question)


def contextualize_question(question: str, chat_history: str, provider: str) -> str:
    if not chat_history.strip():
        return question

    prompt = ChatPromptTemplate.from_template(
        """Given the chat history and the latest question, rewrite the latest question as a standalone search query.

Keep the rewrite concise. Do not answer the question.

Chat history:
{chat_history}

Latest question: {question}
Standalone search query:"""
    )
    chain = (prompt | get_chat_model(provider) | StrOutputParser()).with_config(
        {
            "run_name": "contextualize_pdf_question",
            "tags": LANGSMITH_RUN_TAGS,
            "metadata": {"collection": COLLECTION_NAME, "provider": provider},
        }
    )
    return chain.invoke({"chat_history": chat_history, "question": question}).strip() or question


def answer(question: str, docs: list[Document], provider: str = "openai", chat_history: str = "") -> str:
    prompt = ChatPromptTemplate.from_template(
        """Answer the question using only the context below.

If the context does not contain the answer, say you do not know.
Cite source numbers like [1] when you use them.
Use the chat history only to understand references in the question, not as factual context.

Chat history:
{chat_history}

Context:
{context}

Question: {question}
Answer:"""
    )
    llm = get_chat_model(provider)
    chain = (prompt | llm | StrOutputParser()).with_config(
        {
            "run_name": "answer_pdf_question",
            "tags": LANGSMITH_RUN_TAGS,
            "metadata": {"collection": COLLECTION_NAME, "provider": provider},
        }
    )
    return chain.invoke({"chat_history": chat_history, "context": format_docs(docs), "question": question})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and query a LangChain RAG index for the PDF.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Chroma persistence directory.")
    parser.add_argument(
        "--embeddings",
        choices=["openai", "ollama"],
        default="openai",
        help="Embedding provider.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="Create or refresh the vector index.")
    build_parser.add_argument("pdf", type=Path, help="PDF file to index.")
    build_parser.add_argument("--reset", action="store_true", help="Delete the existing Chroma DB first.")

    query_parser = subparsers.add_parser("ask", help="Ask a question against the indexed PDF.")
    query_parser.add_argument("question")
    query_parser.add_argument("-k", type=int, default=4, help="Number of chunks to retrieve.")
    query_parser.add_argument("--no-llm", action="store_true", help="Only print retrieved chunks and sources.")

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    embeddings = get_embeddings(args.embeddings)

    if args.command == "build":
        build_index(args.pdf, args.db, embeddings, args.reset)
        return

    docs = retrieve(args.question, args.db, embeddings, args.k)
    if args.no_llm:
        print(format_docs(docs))
    else:
        print(answer(args.question, docs, args.embeddings))
    print("\nSources:")
    print(format_sources(docs))


if __name__ == "__main__":
    main()
