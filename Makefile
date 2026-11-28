.PHONY: install test lint ingest ask eval

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .
	ruff format --check .

ingest:
	rag ingest

# Q is read from the environment so quotes and $ in a question are not re-parsed by the shell.
export Q
ask:
	rag ask "$$Q"

eval:
	rag eval
