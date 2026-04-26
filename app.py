from __future__ import annotations

import hashlib
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
from openai import OpenAIError
from pydantic import ValidationError

from rag import DEFAULT_DB, answer, build_index, contextualize_question, get_embeddings, load_dotenv, retrieve


@dataclass(frozen=True)
class IndexResult:
    ok: bool
    message: str


def pdf_path_from_upload(pdf_file: Any) -> Path | None:
    if pdf_file is None:
        return None
    if isinstance(pdf_file, str):
        return Path(pdf_file)
    if isinstance(pdf_file, dict) and pdf_file.get("path"):
        return Path(pdf_file["path"])
    if hasattr(pdf_file, "name"):
        return Path(pdf_file.name)
    return None


def pdf_fingerprint(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as pdf:
        for chunk in iter(lambda: pdf.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def db_dir_for_pdf(embedding_provider: str, pdf_path: Path) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", pdf_path.stem).strip("-").lower() or "pdf"
    return DEFAULT_DB / embedding_provider / f"{safe_name}-{pdf_fingerprint(pdf_path)}"


def index_is_ready(db_dir: Path) -> bool:
    if not (db_dir / "chroma.sqlite3").exists():
        return False
    return any(path.is_dir() for path in db_dir.iterdir())


def ensure_index(embedding_provider: str, pdf_file: Any, rebuild: bool) -> IndexResult:
    try:
        pdf_path = pdf_path_from_upload(pdf_file)
        if pdf_path is None:
            return IndexResult(False, "Upload a PDF first.")
        if not pdf_path.exists():
            return IndexResult(False, f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            return IndexResult(False, "Please upload a PDF file.")

        embeddings = get_embeddings(embedding_provider)
        db_dir = db_dir_for_pdf(embedding_provider, pdf_path)
        should_rebuild = rebuild or not index_is_ready(db_dir)
        if should_rebuild:
            build_index(pdf_path, db_dir, embeddings, reset=True)
            return IndexResult(True, f"{embedding_provider} index ready for {pdf_path.name}.")
        return IndexResult(True, f"{embedding_provider} index already exists for {pdf_path.name}.")
    except Exception as exc:
        return IndexResult(False, format_index_error(exc))


def ensure_index_message(embedding_provider: str, pdf_file: Any, rebuild: bool) -> str:
    return ensure_index(embedding_provider, pdf_file, rebuild).message


def format_index_error(exc: Exception) -> str:
    return f"Indexing failed.\n\nError: {exc}"


def format_error(embedding_provider: str, exc: Exception) -> str:
    if embedding_provider == "openai" and is_openai_error(exc):
        return f"OpenAI request failed. Check OPENAI_API_KEY in .env.\n\nError: {exc}"
    if embedding_provider == "ollama":
        return (
            "Ollama request failed. Make sure Ollama is running and the configured models are pulled.\n\n"
            "Try:\n"
            "ollama pull gemma4:latest\n"
            "ollama pull nomic-embed-text\n\n"
            f"Error: {exc}"
        )
    return f"Indexing failed.\n\nError: {exc}"


def is_openai_error(exc: Exception) -> bool:
    return isinstance(exc, (OpenAIError, ValidationError)) or exc.__class__.__module__.startswith("openai")


def message_to_text(message: Any) -> str:
    if message is None:
        return ""
    if isinstance(message, str):
        return message
    if isinstance(message, dict):
        content = message.get("content", "")
        if content is message:
            return ""
        return message_to_text(content)
    if isinstance(message, (list, tuple)):
        return "\n".join(text for text in (message_to_text(item) for item in message) if text)
    return str(message)


def strip_display_sources(message: Any) -> str:
    return message_to_text(message).split("\n\nSources:", 1)[0].strip()


def format_chat_history(history: list[dict[str, str]] | list[tuple[str, str]], max_turns: int = 6) -> str:
    if not history:
        return ""

    turns = []
    for item in history[-max_turns:]:
        if isinstance(item, dict):
            role = item.get("role", "user").title()
            content = message_to_text(item.get("content", ""))
            if content:
                if role == "Assistant":
                    content = strip_display_sources(content)
                turns.append(f"{role}: {content}")
            continue

        if isinstance(item, (list, tuple)) and len(item) >= 2:
            user_message, assistant_message = item[0], item[1]
            if user_message:
                turns.append(f"User: {message_to_text(user_message)}")
            if assistant_message:
                turns.append(f"Assistant: {strip_display_sources(assistant_message)}")

    return "\n".join(turns)


def ask_pdf(
    question: str,
    history: list[dict[str, str]] | list[tuple[str, str]],
    pdf_file: Any,
    embedding_provider: str,
    k: int,
) -> str:
    if not question.strip():
        return ""
    if embedding_provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        return "Set OPENAI_API_KEY in .env before using OpenAI embeddings and answers."

    try:
        pdf_path = pdf_path_from_upload(pdf_file)
        if pdf_path is None:
            return "Upload a PDF first."

        embeddings = get_embeddings(embedding_provider)
        index_result = ensure_index(embedding_provider, pdf_file, rebuild=False)
        if not index_result.ok:
            return index_result.message

        chat_history = format_chat_history(history)
        retrieval_question = contextualize_question(question, chat_history, embedding_provider)
        docs = retrieve(retrieval_question, db_dir_for_pdf(embedding_provider, pdf_path), embeddings, k)
        response = answer(question, docs, embedding_provider, chat_history=chat_history)
    except Exception as exc:
        return format_error(embedding_provider, exc)

    sources = "\n".join(
        f"{index}. {doc.metadata.get('source', 'PDF')}, page {doc.metadata.get('page', 0) + 1}, "
        f"chunk {doc.metadata.get('chunk', '?')}"
        for index, doc in enumerate(docs, start=1)
    )
    return f"{response}\n\nSources:\n{sources}"


def create_app() -> gr.Blocks:
    load_dotenv()
    with gr.Blocks(title="PDF RAG") as demo:
        gr.Markdown("# PDF RAG")
        pdf_file = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
        with gr.Row():
            embedding_provider = gr.Radio(
                choices=["openai", "ollama"],
                value="openai",
                label="Provider",
            )
            k = gr.Slider(1, 8, value=4, step=1, label="Sources")
            rebuild = gr.Button("Rebuild Index", variant="secondary")
        status = gr.Textbox(label="Status", interactive=False)
        gr.ChatInterface(
            fn=ask_pdf,
            additional_inputs=[pdf_file, embedding_provider, k],
            textbox=gr.Textbox(placeholder="Ask about the PDF", show_label=False),
            analytics_enabled=False,
        )
        rebuild.click(fn=ensure_index_message, inputs=[embedding_provider, pdf_file, gr.State(True)], outputs=status)
    return demo


def choose_port() -> int:
    if os.getenv("GRADIO_SERVER_PORT"):
        return int(os.environ["GRADIO_SERVER_PORT"])

    for port in range(9000, 9100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError("No free local port found in range 9000-9099.")


if __name__ == "__main__":
    create_app().launch(server_name="127.0.0.1", server_port=choose_port())
