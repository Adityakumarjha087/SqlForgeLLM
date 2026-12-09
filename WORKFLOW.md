# How SQLForge works

SQLForge has two halves that share one Python package (`src/sqlforge`):

1. **An ML pipeline** that turns the Spider text-to-SQL dataset into training data, fine-tunes
   `Qwen/Qwen2.5-Coder-1.5B-Instruct` with SFT (QLoRA) and then GRPO (RL with execution-based
   rewards), and scores every stage by execution accuracy on the Spider dev set.
2. **A serving stack**: a FastAPI service that turns a question plus a database schema into a
   SQLite query, runs it in a read-only sandbox, and a Next.js page (`web/`) that drives it.

The piece that ties both halves together is the **safe SQL executor**
(`src/sqlforge/execution.py`): read-only SQLite connection, a single SELECT validated by
parsing with sqlglot, a deadline enforced by SQLite's progress handler, and a row cap. It is the
data-quality filter, the eval metric, the GRPO reward and the serving sandbox.

## Request / data flow

```mermaid
flowchart LR
    subgraph Browser
        UI[Next.js page<br/>web/app/page.tsx]
        LS[(localStorage<br/>theme · last DB · history)]
    end
    subgraph API[FastAPI · sqlforge.serving.app]
        RL[Per-IP token bucket<br/>/generate-sql, /query]
        SCH[extract_schema<br/>lru_cache]
        BE{Model backend<br/>SQLFORGE_BACKEND}
        EX[Safe executor<br/>read-only · SELECT only · timeout · row cap]
    end
    DB[(SQLite databases<br/>&lt;db_root&gt;/&lt;db_id&gt;/&lt;db_id&gt;.sqlite)]
    UI <--> LS
    UI -- GET /health, /databases, /schema/{db_id} --> API
    UI -- POST /query {question, db_id} --> RL --> SCH --> BE
    SCH --> DB
    BE -- SQL --> EX --> DB
    EX -- columns, rows, truncated, error --> UI
    BE -.-> M1[demo: rule-based]
    BE -.-> M2[mock]
    BE -.-> M3[transformers + LoRA adapter]
    BE -.-> M4[vLLM]
    BE -.-> M5[Ollama GGUF]
```

Training side:

```mermaid
flowchart LR
    S[Spider zip<br/>scripts/download_spider.py] --> P[scripts/build_dataset.py<br/>dedupe · parse · execute · leak guard]
    P --> SFT[training/sft.py<br/>QLoRA SFT]
    SFT --> G[training/grpo.py<br/>rewards: format, execution,<br/>correctness, degenerate]
    P --> E[scripts/run_eval.py<br/>execution accuracy]
    SFT --> E
    G --> E
    E --> A[scripts/analyze_errors.py<br/>per-feature accuracy, charts]
    G --> MA[scripts/merge_adapter.py] --> SERVE[Serving backends]
```

## Main components

| Path | Responsibility |
|---|---|
| `src/sqlforge/config.py` | Loads a stage's YAML from `configs/` into a Pydantic model; any top-level field can be overridden with `SQLFORGE_<FIELD>`. |
| `src/sqlforge/execution.py` | Safe SQLite execution (see above). |
| `src/sqlforge/data/` | Schema extraction to prompt text (`schema.py`), prompt building (`prompting.py`), dataset filtering and splits (`pipeline.py`). |
| `src/sqlforge/eval/` | Batched generation (`generate.py`) and scoring: execution match, order sensitivity, exact match (`metrics.py`). |
| `src/sqlforge/analysis.py` | Error analysis by SQL feature and the charts in `docs/assets/`. |
| `src/sqlforge/serving/app.py` | FastAPI app: `/health`, `/databases`, `/schema/{db_id}`, `/generate-sql`, `/query`; input validation, `db_id` allow-listing, CORS, per-IP rate limit. |
| `src/sqlforge/serving/backends.py` | Model backends: `demo` (rule-based translator for the hosted demo), `mock`, `transformers`, `vllm`, `ollama`. |
| `training/` | `sft.py`, `grpo.py` and the unit-tested reward functions in `rewards.py`. |
| `scripts/` | Download, dataset build, eval, error analysis, adapter merge, latency benchmark, demo database builder. |
| `notebooks/` | Thin Colab wrappers for the GPU stages (baseline eval, SFT, GRPO). |
| `web/` | Next.js 15 + TypeScript single page: database picker, schema browser (tables / DDL), question box with example questions and a length counter, highlighted SQL, results table with CSV export, recent-question history, light/dark theme toggle. |

## Data

There is no application database. The API reads SQLite files only, always read-only:

- **Spider databases** (`data/raw/spider_data/database/`, downloaded, gitignored) for local runs,
  training and evaluation.
- **Demo databases** (`data/demo/database/concert_singer`, `student_courses`) built by
  `scripts/make_demo_db.py` and committed, so the hosted API needs no download.
- Processed datasets are JSONL files under `data/processed/` (gitignored), built by
  `scripts/build_dataset.py`.

The browser keeps the theme, the last selected database and recent questions in `localStorage`.

## External services

- **Hugging Face Hub**: base model and adapter downloads.
- **Weights & Biases** (optional): training logs; falls back to local logging.
- **Google Colab (T4)**: GPU for training and full evaluation.
- **Render**: hosts the API (`render.yaml`, free plan, `SQLFORGE_BACKEND=demo`).
- **Vercel**: hosts the web UI.

## Local setup

```bash
uv sync                                     # core deps (no torch)
uv run uvicorn sqlforge.serving.app:app --port 8000   # set SQLFORGE_BACKEND=demo or mock first
cd web && npm ci && npm run dev             # http://localhost:3000
```

With `SQLFORGE_BACKEND=demo` and `SQLFORGE_DB_ROOT=data/demo/database` the API runs without any
download. `docker compose up` starts the API (mock backend by default) and the UI together.
The ML stages need `uv sync --group ml` (and `--group train` for training); see the README.

## Tests

```bash
uv run pytest            # offline unit tests (config, data, execution, metrics, rewards, serving)
uv run ruff check . && uv run ruff format --check .
cd web && npm run build  # type-checks the frontend
```

## Deployment

- **API**: Render web service `sqlforge-api`, defined in `render.yaml`. Build:
  `pip install uv && uv sync --frozen --no-dev`; start: `uvicorn sqlforge.serving.app:app`;
  health check `/health`. Pushes to `main` redeploy it. The free instance sleeps when idle.
- **Web**: Vercel project `sqlforge`, deployed from `web/` with the Vercel CLI
  (`vercel deploy --prod`), with `NEXT_PUBLIC_API_URL` pointing at the Render API at build time.
  The page is statically prerendered and calls the API from the browser.

## Environment variables

API (all optional, each overrides the field of the same name in `configs/serve.yaml`):
`SQLFORGE_BACKEND`, `SQLFORGE_MODEL_ID`, `SQLFORGE_ADAPTER`, `SQLFORGE_OLLAMA_MODEL`,
`SQLFORGE_OLLAMA_URL`, `SQLFORGE_DB_ROOT`, `SQLFORGE_MAX_NEW_TOKENS`,
`SQLFORGE_MAX_QUESTION_CHARS`, `SQLFORGE_EXEC_TIMEOUT_S`, `SQLFORGE_EXEC_ROW_LIMIT`,
`SQLFORGE_RATE_LIMIT_PER_MINUTE`. Render also sets `PYTHON_VERSION`.

Training / data: `HF_TOKEN`, `WANDB_API_KEY` (see `.env.example`).

Web (build time): `NEXT_PUBLIC_API_URL`.
