# SQLForge

**Teaching a 1.5B-parameter LLM to write correct SQL — supervised fine-tuning, then
reinforcement learning against real query execution (GRPO), all on free-tier compute.**

Ask a question in plain English, get a SQLite query that actually runs and returns the
right rows. Every stage is measured by **execution accuracy** on the Spider dev set,
through an eval harness built *before* any training.

**Live demo:** https://sqlforge-ecru.vercel.app (API: https://sqlforge-api.onrender.com). The free host has no GPU, so the demo runs in *demo mode*: a small rule-based translator answers the suggested questions over sample databases. The fine-tuned model runs locally or on a GPU host (see below). The free API sleeps when idle, so the first request can take ~50 s.

| Light theme | Dark theme |
|---|---|
| ![SQLForge in the light theme: schema browser, a join question, the generated SQL and its result rows](docs/screenshots/desktop-light.png) | ![SQLForge in the dark theme with the same question and result](docs/screenshots/desktop-dark.png) |

<img src="docs/screenshots/mobile.png" alt="SQLForge on a 390px-wide phone screen" width="260">

*The live demo (demo backend) at 1440x900 in both themes and on a phone. Locally,
`docker compose up` serves the UI on http://localhost:3000 with the mock backend; set
`SQLFORGE_BACKEND` to serve the real model.*

## Results

| Model | Execution accuracy | Exact match | Status |
|---|---|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base) | **70.0%** (smoke test, 20 dev examples) | 60.0% | ✅ Eval harness verified end to end |
| + SFT (QLoRA, 2 epochs) | — | — | ⏳ Pending: Colab GPU run ([notebook 02](notebooks/02_sft.ipynb)) |
| + GRPO (execution rewards) | — | — | ⏳ Pending: Colab GPU run ([notebook 03](notebooks/03_grpo.ipynb)) |

> The baseline is a local smoke test on the first 20 Spider dev examples; full-set
> (1,034 examples) numbers will be lower. Full results, per-category breakdowns and
> charts are logged in [docs/results.md](docs/results.md) as each run completes.

![overall](docs/assets/overall_accuracy.png)
![by category](docs/assets/accuracy_by_category.png)

## Architecture

```mermaid
flowchart LR
    A[Spider dataset<br/>9.7k questions · 166 DBs] --> B[Data pipeline<br/>dedupe · parse · execute · leak guard]
    B --> C[SFT · QLoRA<br/>completion-only loss]
    C --> D[GRPO<br/>format + execution + correctness rewards]
    B --> E[Eval harness<br/>safe executor · execution accuracy]
    C --> E
    D --> E
    D --> F[FastAPI<br/>vLLM · transformers · Ollama GGUF]
    F --> G[Next.js UI]
    E --> H[Error analysis<br/>per-SQL-feature accuracy]
```

**The core loop:** the same safe SQL executor (read-only, parse-validated,
timeout-bounded) is the data-quality filter, the eval metric, the GRPO reward, and the
serving sandbox. One component, four jobs, tested once.

## Web UI

A Next.js page over the API (`web/`). The sidebar browses the selected database's
schema — tables, column types, primary keys, and foreign keys that jump to the table
they reference — with a filter and a DDL tab showing exactly the text the model is
prompted with. Example questions are generated from that schema, a counter enforces
the API's question-length cap (read from `/health`; 500 by default), and recent
questions are kept per browser. Results show the highlighted SQL with latency, the rows (long values clipped, full text on hover)
and a CSV download that guards against spreadsheet formula injection. It follows the
system light/dark setting or a manual toggle, meets WCAG AA contrast, announces
progress to screen readers, and works at phone width.

## Reproduce it

Everything is scripted; GPU steps run on a **free Colab T4** via the thin notebooks in
`notebooks/` (set `REPO_URL` in the first cell).

```bash
# Local setup (uv: https://docs.astral.sh/uv/)
uv sync                                     # light core (no torch)
uv run pytest                               # 95 tests, all offline
uv run python scripts/download_spider.py    # 205MB official spider_data.zip
uv run python scripts/build_dataset.py      # filters + splits -> data/processed/

# Eval smoke test on CPU/MPS (downloads the 1.5B model)
uv sync --group ml
uv run python scripts/run_eval.py --name smoke --limit 20 --batch-size 4
```

| Step | Where | How |
|---|---|---|
| 1. Baseline eval | Colab T4 | `notebooks/01_baseline_eval.ipynb` (~40 min) |
| 2. SFT | Colab T4 | `notebooks/02_sft.ipynb` (~2 h, resumable) |
| 3. GRPO | Colab T4 | `notebooks/03_grpo.ipynb` (2–3 sessions, resumable) |
| 4. Error analysis | anywhere | `scripts/analyze_errors.py base=... sft=... grpo=...` |
| 5. Serve + UI | anywhere | `docker compose up` (mock backend by default) |
| 6. Latency bench | anywhere | `scripts/benchmark_latency.py --log-results` |

To serve the real model locally on CPU: `scripts/merge_adapter.py`, convert to GGUF
Q8_0 with llama.cpp, `ollama create sqlforge`, then `SQLFORGE_BACKEND=ollama` — the
full recipe is in [docs/decisions.md](docs/decisions.md).

## Repo layout

```
configs/        yaml per stage (data, sft, grpo, serve) — SQLFORGE_* env overrides
src/sqlforge/   config, seeding, safe executor, data pipeline, eval, analysis, serving
training/       sft.py, grpo.py, rewards.py (unit-tested reward components)
scripts/        download, build_dataset, run_eval, analyze_errors, inspect_outputs,
                merge_adapter, benchmark_latency
notebooks/      thin Colab wrappers (01 baseline, 02 SFT, 03 GRPO)
tests/          95 offline tests with tiny fixtures
docs/           decisions.md · results.md · failures.md · grpo-explained.md · assets/
web/            Next.js + TypeScript frontend
```

## Design docs

- [WORKFLOW.md](WORKFLOW.md) — how the pieces fit: request flow, components, deployment, env vars
- [docs/decisions.md](docs/decisions.md) — every non-obvious choice, with alternatives
- [docs/grpo-explained.md](docs/grpo-explained.md) — GRPO vs PPO vs DPO, and the catch
- [docs/results.md](docs/results.md) — append-only metrics log
- [docs/failures.md](docs/failures.md) — what broke, incl. reward-hacking inspection
- [docs/interview-qa.md](docs/interview-qa.md) — 10 questions this project should
  prepare you to answer

## Limitations and future work

- **Execution accuracy has false positives**: a wrong query can return the right rows
  on a particular database state (e.g. missing ORDER BY on already-sorted data). Fix:
  test-suite evaluation over multiple database variants (Zhong et al.).
- **Single-dialect**: SQLite only. Spider 2.0 / BIRD (messier schemas, external
  knowledge) are the natural next benchmark.
- **Full-schema prompts**: no schema linking; very large schemas fall back to a lossy
  compact format. A retrieval step over tables would scale past Spider-sized DBs.
- **GRPO scale**: 2000 prompts × 8 samples on one T4; more prompts, larger groups, or
  a 7B base would likely widen the RL gain.
- **Rate limiting is in-memory per process** — swap for Redis behind a real LB.
