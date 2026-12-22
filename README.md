---
title: InsightIQ
sdk: docker
app_port: 8000
---

# InsightIQ: AI-Powered Business Data Analyst Agent

InsightIQ is an AI-powered business data analyst agent that lets non-technical users ask natural-language questions (in **English** or **Roman Urdu**) about any CSV dataset. It profiles the dataset, generates safe pandas & Plotly code using **Groq** (`llama-3.3-70b-versatile`), executes it in an AST-restricted sandbox with **3-attempt self-correction**, performs **deterministic pandas root-cause analysis**, and tracks evaluation accuracy in **MLflow**.

---

## Problem Statement

Businesses collect sales, customer, and operational CSV data every day, yet non-technical decision-makers often wait on analysts to write SQL or pandas scripts for simple questions—and even longer to diagnose *why* a KPI dropped. InsightIQ bridges this gap with conversational analytics, transparent code inspection, interactive charts, and deterministic root-cause attribution.

---

## Architecture

```mermaid
flowchart LR
    U["User (Streamlit UI / CLI)"] -->|Question + Session ID| API["FastAPI Backend (/ask, /root-cause)"]
    API --> MEM["5-Turn Conversation Memory"]
    API --> PROF["CSV Data Profiler"]
    API --> ROUTER{"Root-Cause Question?"}
    ROUTER -->|Yes| RC["Deterministic Pandas Root-Cause Analyzer"]
    RC --> GROQ_EX["Groq LLM (Narration Only)"]
    ROUTER -->|No| GROQ_CG["Groq LLM (Pandas & Plotly Codegen)"]
    GROQ_CG --> EXEC["AST-Restricted Sandbox Executor"]
    EXEC -->|Error <= 3 tries| GROQ_CG
    EXEC -->|Result + Fig| GROQ_EX
    GROQ_EX --> LOG["JSONL Query Logger"]
    GROQ_EX --> U
    EVAL["30-Question Eval Suite"] --> MLF["MLflow Tracking"]
```

---

## Key Features

- **Automatic CSV Data Profiling (`src/profiler.py`)**: Detects encoding, auto-parses date columns, computes missing counts, types, ranges, and sample rows so the LLM uses exact column names.
- **Groq Pandas & Plotly Code Generation + Self-Correction (`src/llm_agent.py`)**: Generates Python code producing `result` and optional Plotly `fig`, with up to 3 automatic error-correction retries.
- **AST-Restricted Execution Sandbox (`src/executor.py`)**: Blocks `import`, `open`, `exec`, `eval`, `os`, `sys`, `subprocess`, and any private/dunder (`_`) attribute access before executing code.
- **Deterministic Root-Cause Analyzer (`src/root_cause.py`)**: Computes period-over-period totals, percentage deltas, and top contributing dimensions (`Region`, `Category`, `Sub-Category`, `Segment`, `Product Name`) purely in pandas; Groq only narrates verified numbers.
- **5-Turn Conversation Memory (`src/memory.py`)**: Supports follow-up queries like *"What about West region?"* or *"aur Technology ka?"*.
- **Transparency ("Show Code" Expander)**: Every response displays the generated Python code, mode, retry attempts, and latency.
- **FastAPI + Streamlit + Docker + CI**: Full REST API (`api/main.py`), interactive web UI (`app.py`), JSONL telemetry logging (`logs/queries.jsonl`), Dockerfile, and GitHub Actions CI (`ruff` + `pytest`).
- **30-Question Benchmark + MLflow (`eval/run_eval.py`)**: Evaluates accuracy, latency, first-try rate, and self-correction rate on the Superstore Sales dataset (`data/superstore.csv`).

---

## Project Structure

```text
insightiq/
├── api/
│   └── main.py              # FastAPI endpoints (/health, /profile, /upload, /ask, /root-cause, /logs)
├── data/
│   └── superstore.csv       # Sample Superstore Sales dataset
├── eval/
│   ├── questions.py         # 30 curated evaluation questions + pandas ground truth
│   └── run_eval.py          # Evaluation runner & MLflow experiment logger
├── logs/
│   └── queries.jsonl        # Structured query telemetry logs
├── src/
│   ├── executor.py          # AST-validated restricted sandbox executor
│   ├── llm_agent.py         # Groq LangChain agent, self-correction & narration
│   ├── logger.py            # JSONL query logger
│   ├── memory.py            # 5-turn sliding conversation memory
│   ├── profiler.py          # CSV loader, date parser, schema profiler
│   └── root_cause.py        # Deterministic pandas period-over-period driver ranking
├── tests/
│   ├── test_api_and_eval.py
│   ├── test_profiler_and_executor.py
│   └── test_root_cause_and_agent.py
├── app.py                   # Streamlit web UI
├── cli.py                   # Terminal CLI
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup

```bash
cd insightiq
cp .env.example .env
# Add your free Groq API key (https://console.groq.com/keys) to .env:
# GROQ_API_KEY=gsk_...
```

Install dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Run Terminal CLI (Quick Test)

```bash
python cli.py --question "What are total sales by region?"
```

### 3. Run FastAPI + Streamlit App

Terminal 1 (FastAPI backend):
```bash
uvicorn api.main:app --reload --port 8000
```

Terminal 2 (Streamlit UI):
```bash
streamlit run app.py
```

*(Note: `app.py` also runs standalone if FastAPI is offline, making single-process Hugging Face Spaces deployment seamless.)*

### 4. Run Telegram Voice & CSV Bot (Shopkeeper Mode)

1. Create a free bot token with `@BotFather` on Telegram and add `TELEGRAM_BOT_TOKEN=...` in `.env` (alongside `GROQ_API_KEY`).
2. Start the bot:
```bash
python -m bot.telegram_bot
```
Shopkeepers can upload any `.csv` file in Telegram, get an instant plain-number summary, and ask questions via **voice messages** (transcribed via Groq `whisper-large-v3-turbo`) or text.

### 5. Run 30-Question Evaluation & MLflow Tracking

Dry-run verification (no API key needed; validates all 30 ground-truth functions + deterministic root-cause queries):
```bash
python -m eval.run_eval --dry-run
```

Full live Groq evaluation (requires `GROQ_API_KEY`):
```bash
python -m eval.run_eval
mlflow ui
```

### 5. Run with Docker

```bash
docker compose up --build
```
- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`

### 6. Lint & Tests

```bash
ruff check .
pytest -v
```

---

## Limitations

1. **In-process Python Sandbox**: AST validation blocks unsafe imports, file I/O, and dunder access, but does not enforce OS-level CPU/memory cgroups (for multi-tenant production, run execution inside ephemeral microVMs/containers).
2. **Single-Table CSV Scope**: Designed for tabular single-CSV analysis rather than multi-table SQL joins.
3. **LLM Variability & Rate Limits**: Code generation quality and throughput depend on the configured Groq model and free-tier rate limits; deterministic root-cause mode eliminates LLM math errors for period comparisons.
4. **Roman Urdu Nuance**: Complex mixed-language phrasing may occasionally require clearer column hints or a follow-up clarification.
