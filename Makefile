# Recipes use the "target: ; command" form so this file contains no tab characters
# (GNU Make 3.81 on macOS does not support .RECIPEPREFIX).
# First interpreter that satisfies requires-python in pyproject.toml (override: make setup PYTHON=/path/to/python).
PYTHON ?= $(shell bash scripts/check_prereqs.sh --find-python)
VENV := .venv
BIN := $(VENV)/bin
PROMPT ?= In this town, every lie appears above your head
ACCEPTANCE_PROMPT := In this town, every lie appears as a number above your head, but one quiet child is born with a number that never changes

.PHONY: setup prereqs venv-ready web-tools web-install doctor test test-all lint format full-story acceptance web web-dev benchmark benchmark-full clean-runs voice-setup voice-server

# Checks prerequisites first and installs nothing system-wide. Safe to rerun: the venv and node_modules are reused.
setup: prereqs ; (test -x $(BIN)/python || $(PYTHON) -m venv $(VENV)) && $(BIN)/python -m pip install --upgrade pip && $(BIN)/python -m pip install -e ".[dev]" && $(MAKE) web-install && cd apps/web && pnpm build && cd ../.. && (test -f .env || (cp .env.example .env && echo "Created .env from .env.example: put your HOPSCOTCH_API_KEY in it.")) && echo "Setup complete. Next: make voice-setup (optional), add HOPSCOTCH_API_KEY to .env, then make doctor."

prereqs: ; @bash scripts/check_prereqs.sh

venv-ready: ; @test -x $(BIN)/storyforge || (echo "StoryForge is not installed in $(VENV) yet. Run: make setup" && exit 1)

web-tools: ; @bash scripts/check_prereqs.sh --web

# Reinstalls frontend packages only when package.json or the lockfile changed (or node_modules is missing).
web-install: web-tools apps/web/node_modules/.modules.yaml

apps/web/node_modules/.modules.yaml: apps/web/package.json apps/web/pnpm-lock.yaml ; cd apps/web && pnpm install --frozen-lockfile && touch node_modules/.modules.yaml

doctor: venv-ready ; $(BIN)/storyforge doctor --ping

voice-setup: venv-ready ; $(BIN)/pip install -e ".[kokoro]" && $(BIN)/python scripts/setup_kokoro.py

voice-server: venv-ready ; $(BIN)/python scripts/kokoro_server.py --port 8880

test: venv-ready ; $(BIN)/pytest -q

test-all: venv-ready ; $(BIN)/pytest -q -m ""

lint: venv-ready web-install ; $(BIN)/ruff format --check . && $(BIN)/ruff check . && cd apps/web && pnpm lint && pnpm exec prettier --check .

format: venv-ready web-install ; $(BIN)/ruff format . && $(BIN)/ruff check --fix . && cd apps/web && pnpm exec prettier --write .

full-story: venv-ready ; $(BIN)/storyforge generate --prompt "$(PROMPT)" --duration 120 --seed 42 --quality final --output runs/full-story

acceptance: venv-ready ; $(BIN)/storyforge generate --prompt "$(ACCEPTANCE_PROMPT)" --duration 120 --seed 42 --quality final --output runs/acceptance-story

web: venv-ready web-install ; cd apps/web && pnpm build && cd ../.. && $(BIN)/storyforge serve --host 127.0.0.1 --port 8000

web-dev: web-install ; cd apps/web && pnpm dev

benchmark: venv-ready ; $(BIN)/python -m benchmarks.run_benchmark --mode plan --output runs/benchmark && $(BIN)/python -m benchmarks.report --input runs/benchmark --output docs/benchmark-report.md

benchmark-full: venv-ready ; $(BIN)/python -m benchmarks.run_benchmark --mode preview --output runs/benchmark-full && $(BIN)/python -m benchmarks.report --input runs/benchmark-full --output docs/benchmark-report-full.md

clean-runs: ; rm -rf runs/full-story runs/acceptance-story runs/benchmark runs/benchmark-full
