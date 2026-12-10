# Spec — Ruff + Pre-commit + Pyright LSP + Code Quality Refactoring

WHAT and WHY only. No low-level implementation code.

## Goal

Establish automated Python static quality gates (`ruff` check + format, `pre-commit` hooks, and `pyright` static type checking / LSP via `pyrightconfig.json`), document mandatory quality/LSP checks in `AGENTS.md`, capture a baseline diagnostic report (`lint-report.md`), and resolve all Ruff and Pyright findings across 5 logical subsystems in isolated git worktrees without altering FastAPI/OpenAPI contracts, SQLite schema, `pipeline_spec.json` geometry, or OCR/generator business logic.

## Non-goals

- Modifying C++20 native code (`native/`), `pipeline_spec.json`, ONNX model weights, or HTTP API contracts (`openapi_specification.yaml`, `api_specification.md`).
- Adding dev tooling (`ruff`, `pre-commit`, `pyright`) to Docker runtime `backend/requirements.txt`.
- Changing DB table schemas or breaking `X-Teacher-UUID` multi-teacher isolation / 152-ФЗ Zero-Photo guarantees.

## Assumptions

- Python 3.12 (`>=3.12`) is the project runtime target per `pyproject.toml`.
- `backend/tests` (200 tests at baseline) exercises the core backend API, generators, checker, task extractor, and OCR bridge contracts.

## Spec Deltas (OpenSpec — against `docs/specs/README.md`)

### ADDED
- `pyproject.toml`: `[dependency-groups].dev` (`ruff`, `pre-commit`, `pyright`) and `[tool.ruff*]` configuration targeting `py312` with `line-length = 120`, rules `E, F, W, I, B, UP, SIM` (ignoring `E501`, extending FastAPI immutable dependency calls).
- `.pre-commit-config.yaml`: `ruff-pre-commit` (`ruff-check --fix --exit-non-zero-on-fix` and `ruff-format`).
- `pyrightconfig.json`: Pyright CLI + LSP configuration (`basic` mode, Python 3.12, `extraPaths: ["backend", "."]`, `.venv`).
- `AGENTS.md`: Verified Ruff / Pyright LSP / pre-commit commands and mandatory code-quality/LSP contract-preservation boundary.

### MODIFIED
- Existing Python modules across `backend/app/`, `backend/tests/`, `v3/`, `benchmark/`, and root ML/utility scripts cleaned to satisfy Ruff (`check` + `format`) and Pyright with zero errors while preserving exact runtime behavior and contracts.

### REMOVED
- None.

## Acceptance Criteria

Each criterion maps 1-to-1 to an entry in `checks.json` (starting as `"FAIL"`):

- `AC-1`: `pyproject.toml`, `.pre-commit-config.yaml`, `pyrightconfig.json`, and `AGENTS.md` (< 120 lines) are configured, `pre-commit` hook is installed, and `pyright-langserver.exe` is available in `.venv`.
- `AC-2`: Baseline lint & type report saved in `harness/changes/active/ruff-pyright-code-quality/lint-report.md` partitioned into 5 logical tasks.
- `AC-3`: `.\.venv\Scripts\ruff.exe check .` exits 0 with zero errors across the entire repository.
- `AC-4`: `.\.venv\Scripts\ruff.exe format --check .` exits 0 with zero files needing reformatting.
- `AC-5`: `.\.venv\Scripts\pyright.exe` exits 0 with zero type errors across the entire repository.
- `AC-6`: `.\.venv\Scripts\pre-commit.exe run --all-files` passes all hooks cleanly.
- `AC-7`: Independent Fresh-Context Audit completed in `reviews/review.md` with verdict `accept` or `accept-with-notes` and zero contract/logic regressions; Pull Request created on GitHub.

## Open Questions

- None.
