# LangChain PDF RAG

A small Retrieval Augmented Generation app for the PDF in this folder.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Add your OpenAI API key to `.env`.

## LangSmith Tracing

The `.env.example` file includes LangSmith tracing settings:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=langchain-rag-sample
```

When these are set, LangChain automatically sends traces to LangSmith. The retriever run is named `retrieve_pdf_context`, and the answer generation run is named `answer_pdf_question`.

## Build the Index

```bash
python3 rag.py build path/to/file.pdf --reset
```

This loads the PDF you pass, splits it into chunks, embeds the chunks, and persists them in `chroma_db/`.

## Ask Questions

```bash
python3 rag.py ask "What problem does the Transformer architecture solve?"
```

The answer includes source numbers, followed by the PDF page and chunk used for retrieval.

## Ollama

Install and start Ollama, then pull one chat model and one embedding model:

```bash
ollama pull gemma4:latest
ollama pull nomic-embed-text
```

The defaults are configured in `.env.example`:

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_CHAT_MODEL=gemma4:latest
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

Build and query with Ollama:

```bash
python3 rag.py --embeddings ollama build path/to/file.pdf --reset
python3 rag.py --embeddings ollama ask "What is multi-head attention?"
```

## Gradio App

```bash
python3 app.py
```

Open the local URL Gradio prints. The app uses the first free port in `9000-9099` unless `GRADIO_SERVER_PORT` is set.

Upload a PDF in the app, choose a provider, then ask questions. The app stores separate Chroma indexes under `chroma_db/` for each PDF and provider so OpenAI and Ollama embeddings do not conflict. Use `Rebuild Index` after changing the PDF or model for the selected provider.

The chat UI uses recent conversation history to rewrite follow-up questions for retrieval, then includes that history when generating the final answer.
