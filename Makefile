.PHONY: install test lint ingest ask eval api

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

ingest:
	rag ingest --strategy fixed --reset
	rag ingest --strategy headers --reset
	rag ingest --strategy semantic --reset

# Q is read from the environment so quotes and $ in a question are not re-parsed by the shell.
export Q
ask:
	rag ask "$$Q"

eval:
	rag eval

api:
	uvicorn rag.api.app:app --port 8000
