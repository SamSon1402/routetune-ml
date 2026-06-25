.PHONY: install train recommend test lint mcp

install:
	poetry install

train:
	poetry run python scripts/train.py

recommend:
	poetry run python scripts/recommend.py --instrument $(INST) --regime $(REGIME)

mcp:
	poetry run python -m routetune.mcp_server

test:
	poetry run pytest -q

lint:
	poetry run ruff check src tests && poetry run mypy src
