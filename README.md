# Intelligent Tabular Dataset Analysis & Optimisation System

A local-first, full-stack data-science platform that profiles tabular CSV datasets, detects data-quality issues, computes statistical and graph relationships, performs local LLM semantic reasoning via Ollama (`qwen3:4b`), fuses evidence into human-approved recommendations, applies versioned transformations, and validates before-and-after results.

---

## Architecture Overview

- **Frontend (`frontend/`)**: React + TypeScript + Vite + Tailwind CSS + Recharts + React Flow (`@xyflow/react`).
- **Backend (`backend/`)**: Modular FastAPI application with clean separation:
  - `app/ingestion/`: CSV validation, encoding fallback, schema & dtype inference, paginated preview.
  - `app/profiling/`: Column-level statistics, quartiles, skewness, kurtosis, distribution hints, constant/identifier flags.
  - `app/data_quality/`: Missingness & co-missingness patterns, duplicate rows/columns, outliers (IQR + Z-score), invalid dates, mixed types.
  - `app/statistical_analysis/` & `app/relationship_analysis/`: Pearson, Spearman, Mutual Information, VIF, KS distribution similarity, redundancy clusters, NetworkX graph builder.
  - `app/semantic_analysis/`: Local Ollama (`qwen3:4b`) client using compact metadata only, strict Pydantic JSON validation, retry handling, graceful offline fallback, and Python mathematical/statistical hypothesis verification.
  - `app/decision_engine/`: Evidence fusion across quality, statistics, semantic verification, and target relevance (`KEEP`, `REMOVE`, `TRANSFORM`, `COMBINE`, `REVIEW`).
  - `app/optimisation/`: Applies only human-approved transformations to create immutable versioned CSVs and `TransformationLog` audit records.
  - `app/validation/` & `app/reporting/`: Original vs optimised comparison, leak-free `train_test_split` downstream evaluation, and downloadable Markdown reports.
  - `app/database.py`: SQLite + SQLAlchemy persistence.

### Key Engineering & Privacy Guarantees
- **100% Local AI**: No cloud LLM APIs. All semantic reasoning runs locally through Ollama (`http://localhost:11434`).
- **Graceful Degradation**: If Ollama is offline, all statistical profiling, quality checks, recommendations, optimisation, and validation continue working.
- **No Silent Data Mutation**: Original CSVs are never modified; high-risk actions always require explicit human approval.
- **No Unverified LLM Claims**: Every LLM relationship hypothesis is independently tested in Python.

---

## Prerequisites & Setup

### 1. Local Ollama (`qwen3:4b`)
Start Ollama and ensure `qwen3:4b` is pulled:
```zsh
ollama serve
ollama pull qwen3:4b
ollama list
```

### 2. Environment Variables
Copy `.env.example` to `.env` if you want custom values:
```zsh
cp .env.example .env
```
Available settings:
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `qwen3:4b`)
- `OLLAMA_REQUEST_TIMEOUT` (default `120.0`)
- `OLLAMA_TEMPERATURE` (default `0.1`)
- `OLLAMA_ENABLED` (default `true`)

### 3. Backend Setup & Startup
```zsh
cd backend
python3 -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs are available at `http://localhost:8000/docs`.

### 4. Frontend Setup & Startup
```zsh
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Running Tests

### Backend (`pytest`)
```zsh
cd backend
python3 -m pytest -v
```

### Frontend (`vitest`)
```zsh
cd frontend
npm run build
npm test
```

---

## Performance Notes & Known Limitations
- Pairwise Mutual Information is capped at the first 30 eligible non-constant columns (`max_cols=30`) and sampled up to 5,000 rows (`head(5000)`) to keep interactive analysis responsive on MacBook Air M2 (16GB RAM).
- For wide datasets (500–1,000+ columns), correlation matrices and VIF scale quadratically/cubically; `compute_vif` is best suited for `<100` numerical columns.
- Local `qwen3:4b` semantic inference typically takes 20–45 seconds depending on column count; `OLLAMA_REQUEST_TIMEOUT=120.0` is recommended.
