"""The FastAPI service: `uvicorn rag.api.app:app` (see the README).

This file only maps HTTP to the functions in `services.py`.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import openai
from fastapi import FastAPI, HTTPException, Request, UploadFile

from rag import tracing
from rag.api.schemas import AskRequest
from rag.api.services import Services, ingest_upload, list_documents, upload_name, warm_up
from rag.config import Config, ConfigError, apply_overrides, load_config
from rag.eval.judge import Judge, JudgeError, verify_citations
from rag.generate.answer import answer
from rag.generate.llm import LLMError, make_chat
from rag.ingest.index import CollectionNotFoundError
from rag.retrieve.pipeline import Retriever
from rag.serialize import answer_to_dict


def create_app(config: Config | None = None) -> FastAPI:
    """Build the app. `config=None` loads `config.yaml` at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = config or load_config()
        tracing.configure(cfg)
        tracing.set_run("api")
        # Questions of the service's users are not written to the on-disk embedding cache.
        retriever = Retriever(cfg, cache_questions=False)
        app.state.services = Services(cfg, retriever, make_chat(cfg))
        try:
            warm_up(retriever, cfg)
            yield
        finally:
            retriever.close()
            tracing.flush()

    app = FastAPI(title="rag-hybrid", version="0.1.0", lifespan=lifespan)

    def services_of(request: Request) -> Services:
        return request.app.state.services

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ask")
    def ask(body: AskRequest, request: Request) -> dict[str, Any]:
        services = services_of(request)
        cfg = apply_overrides(services.config, strategy=body.strategy, mode=body.mode)
        try:
            # One trace for the whole request: retrieval, the answer and the judge.
            with tracing.request("ask", input={"question": body.question}) as run:
                result = answer(body.question, cfg, services.retriever, services.chat)
                if body.verify:
                    if services.judge is None:
                        services.judge = Judge.from_config(cfg)
                    verify_citations(result, services.judge)
        except CollectionNotFoundError as error:
            raise HTTPException(409, str(error)) from error
        except openai.APITimeoutError as error:
            raise HTTPException(504, f"the language model timed out: {error}") from error
        except openai.RateLimitError as error:
            raise HTTPException(503, f"the language model is rate limited: {error}") from error
        except (LLMError, JudgeError, openai.OpenAIError) as error:
            raise HTTPException(502, f"the language model failed: {error}") from error
        except ConfigError as error:
            raise HTTPException(500, str(error)) from error
        return answer_to_dict(result, run.trace_id)

    @app.get("/v1/documents")
    def documents(request: Request) -> dict[str, Any]:
        return list_documents(services_of(request).config)

    @app.post("/v1/ingest")
    def ingest(file: UploadFile, request: Request) -> dict[str, Any]:
        """Save one `.md` or `.pdf` file to the docs folder and index it in every strategy."""
        name = upload_name(file.filename)
        return {"source": name, "ingested": ingest_upload(services_of(request), name, file.file)}

    return app


app = create_app()
