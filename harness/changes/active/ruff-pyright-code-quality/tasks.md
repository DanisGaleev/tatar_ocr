# Tasks — Ruff + Pre-commit + Pyright LSP + Code Quality Refactoring

Atomic, ordered slices. Each task names its writer and maps to `checks.json`.

| # | Task | Files owned | Check IDs | Status | Verification evidence |
|---|---|---|---|---|---|
| 0 | Tooling setup (`ruff`, `pre-commit`, `pyright`, `AGENTS.md`, `lint-report.md`) | `pyproject.toml`, `.pre-commit-config.yaml`, `pyrightconfig.json`, `AGENTS.md`, `harness/...` | `AC-1`, `AC-2` | done | `ruff 0.17.6`, `pre-commit 4.7.0`, `pyright 1.1.414`, `AGENTS.md` 48 lines, `lint-report.md` saved |
| 1 | `backend-api-core` (Architect -> Implementer in worktree) | `backend/app/__init__.py`, `backend/app/main.py`, `backend/app/core/**`, `backend/app/models/**`, `backend/app/schemas/**`, `backend/app/routers/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | pending | - |
| 2 | `backend-generators` (Architect -> Implementer in worktree) | `backend/app/generators/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | pending | - |
| 3 | `backend-services` (Architect -> Implementer in worktree) | `backend/app/services/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | pending | - |
| 4 | `backend-tests` (Architect -> Implementer in worktree) | `backend/tests/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | pending | - |
| 5 | `ml-pipeline-and-scripts` (Architect -> Implementer in worktree) | `v3/**`, `benchmark/**`, root `*.py` | `AC-3`, `AC-4`, `AC-5` | pending | - |
| 6 | Merge worktrees, full-repo verify, Fresh-Context Audit, push & PR | All branch changes | `AC-3`..`AC-7`, `GATE-BACKEND`, `GATE-SPECS` | pending | - |

## Session Handoff

- **Last completed slice:** Phase 2 Architect analysis & cross-module coordination across all 5 tasks (`plan.md` updated).
- **Next immediate step:** Confirm Phase 2 SQLAlchemy 2.0 `DeclarativeBase` + `Mapped` migration & launch Phase 3 isolated worktree implementers.
- **Uncommitted / tricky state:** `chore/ruff-pyright-code-quality` branch active; M1 files ready to commit.

## Completion Definition

- [ ] Every check in `checks.json` has `"status": "PASS"` with recorded `command` + `evidence`.
- [ ] No open question in `spec.md` was silently guessed.
- [ ] Spec Deltas from `spec.md` synced into living docs (`docs/specs/README.md`).
- [ ] Independent Fresh-Context Review in `reviews/review.md` recorded with verdict `accept` (or `accept-with-notes`).
