# fde-01-2: Structured Outputs, Fallbacks & Basic Tracing

Companion repository for LearnAI.dev: FDE Roadmap, Module 01.2.

## What This Project Demonstrates

- Schema-enforced outputs: Parses JSON and validates fields with Pydantic (`TriageResult`).
- Bounded retries and fallbacks: Retries primary calls within a configured attempt budget and falls back cleanly with full trace metadata.
- Basic tracing and summaries: Logs structured per-request trace fields and summarizes counts, token totals, average latency, and p95 latency.

## Project Structure

```text
fde-01-2/
├── .github/
│   └── workflows/
│       └── pytest.yml
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── src/
│   └── fde_01_2/
│       ├── __init__.py
│       ├── runner.py
│       ├── schemas.py
│       └── tracing.py
└── tests/
    ├── test_runner.py
    └── test_tracing.py
