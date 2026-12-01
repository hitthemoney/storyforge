# Recipes use the "target: ; command" form so this file contains no tab characters
# (GNU Make 3.81 on macOS does not support .RECIPEPREFIX).
PYTHON ?= python3.13
VENV := .venv
BIN := $(VENV)/bin
PROMPT ?= In this town, every lie appears above your head
ACCEPTANCE_PROMPT := In this town, every lie appears as a number above your head, but one quiet child is born with a number that never changes

.PHONY: setup doctor test test-all lint format full-story acceptance web web-dev benchmark benchmark-full clean-runs voice-setup voice-server

setup: ; (test -d $(VENV) || $(PYTHON) -m venv $(VENV)) && $(BIN)/pip install --upgrade pip && $(BIN)/pip install -e ".[dev]" && cd apps/web && pnpm install && pnpm build

doctor: ; $(BIN)/storyforge doctor --ping

voice-setup: ; $(BIN)/pip install -e ".[kokoro]" && $(BIN)/python scripts/setup_kokoro.py

voice-server: ; $(BIN)/python scripts/kokoro_server.py --port 8880

test: ; $(BIN)/pytest -q

test-all: ; $(BIN)/pytest -q -m ""

lint: ; $(BIN)/ruff format --check . && $(BIN)/ruff check . && cd apps/web && pnpm lint && pnpm exec prettier --check .

format: ; $(BIN)/ruff format . && $(BIN)/ruff check --fix . && cd apps/web && pnpm exec prettier --write .

full-story: ; $(BIN)/storyforge generate --prompt "$(PROMPT)" --duration 120 --seed 42 --quality final --output runs/full-story

acceptance: ; $(BIN)/storyforge generate --prompt "$(ACCEPTANCE_PROMPT)" --duration 120 --seed 42 --quality final --output runs/acceptance-story

web: ; cd apps/web && pnpm build && cd ../.. && $(BIN)/storyforge serve --host 127.0.0.1 --port 8000

web-dev: ; cd apps/web && pnpm dev

benchmark: ; $(BIN)/python -m benchmarks.run_benchmark --mode plan --output runs/benchmark && $(BIN)/python -m benchmarks.report --input runs/benchmark --output docs/benchmark-report.md

benchmark-full: ; $(BIN)/python -m benchmarks.run_benchmark --mode preview --output runs/benchmark-full && $(BIN)/python -m benchmarks.report --input runs/benchmark-full --output docs/benchmark-report-full.md

clean-runs: ; rm -rf runs/full-story runs/acceptance-story runs/benchmark runs/benchmark-full
