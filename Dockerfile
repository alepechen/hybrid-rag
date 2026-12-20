FROM python:3.11-slim

WORKDIR /app

# CPU-only torch first: the default Linux wheel pulls in gigabytes of CUDA libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY config.yaml ./
COPY data/docs ./data/docs

# Download the reranker at build time, so the first request doesn't wait for it.
RUN python -c "from rag.config import load_config; from rag.retrieve.rerank import load_model; \
c = load_config().reranker; load_model(c.model, c.revision)"

# The index and the embedding cache. Mount volumes here to keep them between runs.
VOLUME ["/app/data/chroma", "/app/data/cache"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"

# Secrets (GEMINI_KEY, LANGFUSE_*) come from the environment, never the image.
CMD ["uvicorn", "rag.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
