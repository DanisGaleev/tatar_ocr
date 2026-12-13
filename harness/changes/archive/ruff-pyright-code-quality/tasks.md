# Tasks — Ruff + Pre-commit + Pyright LSP + Code Quality Refactoring

Atomic, ordered slices. Each task names its writer and maps to `checks.json`.

| # | Task | Files owned | Check IDs | Status | Verification evidence |
|---|---|---|---|---|---|
| 0 | Tooling setup (`ruff`, `pre-commit`, `pyright`, `AGENTS.md`, `lint-report.md`) | `pyproject.toml`, `.pre-commit-config.yaml`, `pyrightconfig.json`, `AGENTS.md`, `harness/...` | `AC-1`, `AC-2` | done | `ruff 0.17.6`, `pre-commit 4.7.0`, `pyright 1.1.414`, `AGENTS.md` 48 lines, `lint-report.md` saved |
| 1 | `backend-api-core` (Architect -> Implementer in worktree) | `backend/app/__init__.py`, `backend/app/main.py`, `backend/app/core/**`, `backend/app/models/**`, `backend/app/schemas/**`, `backend/app/routers/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | done | `ruff check`/`format`/`pyright` 0 errors; SQLite `DDL_PARITY_DIFFS: 0`; `200 passed` (`55b206f`) |
| 2 | `backend-generators` (Architect -> Implementer in worktree) | `backend/app/generators/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | done | `ruff check`/`format`/`pyright` 0 errors; `200 passed` (`810b5be`) |
| 3 | `backend-services` (Architect -> Implementer in worktree) | `backend/app/services/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | done | `ruff check`/`format` 0 errors; `33 passed`; post-merge `pyright` 0 errors (`c91c624`) |
| 4 | `backend-tests` (Architect -> Implementer in worktree) | `backend/tests/**` | `AC-3`, `AC-4`, `AC-5`, `GATE-BACKEND` | done | `ruff check`/`format` 0 errors; `200 passed`; post-merge `pyright` 0 errors (`ce4653b`) |
| 5 | `ml-pipeline-and-scripts` (Architect -> Implementer in worktree) | `v3/**`, `benchmark/**`, root `*.py` | `AC-3`, `AC-4`, `AC-5` | done | `ruff check`/`format`/`pyright` 0 errors; `main.py --test` & `evaluate_blanks.py` passed (`9a9c324`) |
| 6 | Merge worktrees, full-repo verify, Fresh-Context Audit, push & PR | All branch changes | `AC-3`..`AC-7`, `GATE-BACKEND`, `GATE-SPECS` | done | Full-repo `ruff`/`pyright`/`pre-commit`/`pytest` passed; `reviews/review.md` `accept-with-notes`; PR #11 created |

## Session Handoff

- **Last completed slice:** PR #11 (`https://github.com/DanisGaleev/tatar_ocr/pull/11`) created and all `checks.json` items marked `PASS`.
- **Next immediate step:** User review/merge of PR #11 and confirmation to archive `harness/changes/active/ruff-pyright-code-quality/`.
- **Uncommitted / tricky state:** `chore/ruff-pyright-code-quality` branch active; M1 files ready to commit.

## Completion Definition

- [ ] Every check in `checks.json` has `"status": "PASS"` with recorded `command` + `evidence`.
- [ ] No open question in `spec.md` was silently guessed.
- [ ] Spec Deltas from `spec.md` synced into living docs (`docs/specs/README.md`).
- [ ] Independent Fresh-Context Review in `reviews/review.md` recorded with verdict `accept` (or `accept-with-notes`).
