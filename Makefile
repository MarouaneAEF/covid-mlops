.PHONY: up

up:
	uv export --no-dev --no-emit-project --no-hashes -q -o requirements.txt
	uv run bentoml build
	uv run bentoml containerize covid_service:latest -t covid-bento:latest
	docker compose up -d --build