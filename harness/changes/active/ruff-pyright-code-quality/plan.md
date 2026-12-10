# Plan (ExecPlan) — Ruff + Pre-commit + Pyright LSP + Code Quality Refactoring

HOW the spec is delivered. Living plan updated across sessions.

## Approach

1. **Tooling & Baseline:** Configure `ruff` (target `py312`, line-length `120`, rules `E, F, W, I, B, UP, SIM` ignoring `E501`), `pre-commit` (`ruff-pre-commit` v0.17.6), and `pyright` (`pyrightconfig.json` `basic` mode + `pyright-langserver.exe` LSP). Record baseline findings in `lint-report.md` (1205 Ruff lint findings, 83 files needing reformatting, 294 Pyright errors + 2 warnings).
2. **Architect Analysis & Cross-Agent Coordination:** Spawn 5 read-only `architect_analyst` subagents (one per strictly disjoint subsystem) to analyze the code + `lint-report.md` and propose minimal, DRY/KISS, contract-preserving architectural changes. Coordinate cross-module dependencies (e.g., SQLAlchemy 2.0 `Mapped` typing in `backend/app/models/`, shared schemas/services/tests) across agents before implementation.
3. **Isolated Worktree Implementation:** Spawn 5 separate `task_implementer` subagents, each working in its own git worktree and branch (`chore/ruff-pyright-task-<slug>`), verifying Ruff, Pyright, and relevant tests locally before committing.
4. **Integration & Independent Fresh-Context Audit:** Merge all 5 branches into `chore/ruff-pyright-code-quality`, remove temporary worktrees, run full-repo Ruff + Pyright + pre-commit + `pytest`, and have a separate `code_auditor` subagent verify zero logical/architectural/contract regressions (`reviews/review.md`).
5. **PR Creation:** Finalize ECL checks, push `chore/ruff-pyright-code-quality`, and open a Pull Request to `main`.

## Milestones

1. **M1 — Tooling, `AGENTS.md`, & Baseline Report:** `pyproject.toml`, `.pre-commit-config.yaml`, `pyrightconfig.json`, `AGENTS.md`, `lint-report.md`, and active ECL change committed cleanly.
2. **M2 — Architect Analysis & Cross-Agent Alignment:** All 5 architectural plans + cross-module agreements finalized in this `plan.md`.
3. **M3 — Per-Task Worktree Implementation & Integration:** All 5 task branches implemented, verified, merged, and temporary worktrees cleaned up.
4. **M4 — Independent Audit & PR:** `reviews/review.md` verdict `accept` (or `accept-with-notes`), `checks.json` all `"PASS"`, pushed and PR opened.

## File Ownership

| File / Area | Writer | Notes |
|---|---|---|
| `pyproject.toml`, `.pre-commit-config.yaml`, `pyrightconfig.json`, `AGENTS.md`, `harness/changes/active/ruff-pyright-code-quality/*`, `docs/STATUS.md` | Orchestrator | Tooling config, ECL docs, PR |
| `backend/app/__init__.py`, `backend/app/main.py`, `backend/app/core/**`, `backend/app/models/**`, `backend/app/schemas/**`, `backend/app/routers/**` | Task 1 (`backend-api-core`) | FastAPI routers, schemas, ORM models, core |
| `backend/app/generators/**` | Task 2 (`backend-generators`) | Tatar & Russian task generators, phonetics, checker, PDF blank |
| `backend/app/services/**` | Task 3 (`backend-services`) | Blank recognition service, C++20 bridge, task extractor |
| `backend/tests/**` | Task 4 (`backend-tests`) | Pytest suites (all 200 tests) |
| `v3/**`, `benchmark/**`, root `*.py` scripts | Task 5 (`ml-pipeline-and-scripts`) | ML training/eval & root utility scripts |

Rule: one writer per file. Parallel work is read-only analysis or strictly disjoint files in isolated worktrees.

## Risks & Mitigations

- **SQLAlchemy 1.x `Column(...)` causes ~140+ Pyright errors across models/routers/services/tests** → Architect evaluates clean SQLAlchemy 2.0 `Mapped`/`mapped_column` typing migration in `backend/app/models/` without changing DB columns/constraints, coordinated across Tasks 1, 3, and 4.
- **Blindly moving `E402` imports breaks `matplotlib.use('Agg')` or `sys.path` setup** → Keep runtime ordering intact; use clean structure or targeted `# noqa: E402` where initialization before imports is mandatory.
- **Adding `strict=True` to `zip()` (`B905`) on unequal iterables** → Verify iterable lengths before choosing `strict=True` vs `strict=False`.
- **Worktrees do not contain `.venv`** → All worktree agents invoke main repo `.venv\Scripts\{ruff,pyright,python}.exe`.

## Surprises & Discoveries

- `2026-12-10`: `.git/` is protected from writes inside the Windows AppContainer sandbox (`Permission denied` on `.git/refs/heads/*.lock`). Git branch/worktree/commit operations and `uv pip install` require `BypassSandbox: true`, while read-only checks, Ruff, Pyright, and `pytest` run cleanly inside the sandbox.
- `2026-12-10`: Pyright baseline reported 294 errors + 2 warnings across 101 files: ~140+ errors stem from SQLAlchemy 1.x `Column(...)` declarations in `backend/app/models/` (`Column[str]` vs `str`), and 75 errors in `tatar_ocr_augmentation.py` stem from `_draw_smooth_polyline(..., thickness: int)` receiving `float` arguments.

## Decision Log

- `2026-12-10`: Pin `ruff-pre-commit` to `v0.17.6` matching `.venv` `ruff==0.17.6`, `pyright==1.1.414`, `pre-commit==4.7.0`.
- `2026-12-10`: Configure `extend-immutable-calls` in `[tool.ruff.lint.flake8-bugbear]` for FastAPI `Depends`, `Header`, `Query`, `Path`, `Body`, `File`, `Form`, `Cookie`, `Security` so idiomatic FastAPI endpoints do not trigger false `B008` errors.
