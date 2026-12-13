# ADR 0005: Backend Layered Boundaries, Complexity Caps & Architecture Map Sync

- **Status:** Accepted
- **Date:** 2026-12-12

## Context
As the FastAPI backend grew (analytics, submissions, constructor, classes, Russian/Tatar generators, blank recognition), several routers accumulated 420–636 lines mixing HTTP wiring, SQL queries, and domain calculations. Without executable architectural boundaries, iterative feature additions risk scattering logic across layers, duplicating existing helpers, growing God-files/God-classes, and introducing circular imports.

## Decision
1. **Directed Layered Dependencies (DAG) in `backend/app/`:**
   - `models/` must not import `routers/`, `services/`, `schemas/`, or `generators/`.
   - `schemas/` must not import `models/`, `routers/`, `services/`, or `generators/`.
   - `generators/` (pure domain) must not import `routers/`, `services/`, `models/`, `schemas/`, `fastapi`, or `sqlalchemy`.
   - `services/` must not import `routers/` or `fastapi` (`HTTPException`) — services raise domain exceptions translated to HTTP statuses by routers.
   - `routers/` must remain thin HTTP adapters and must not introduce new router-to-router imports (extract shared logic into `services/`).
2. **Mechanical Complexity & Size Guardrails (Ratchet Pattern):**
   - Ruff enforces `C901` (`max-complexity = 15`), `PLR0912` (`max-branches = 15`), `PLR0913` (`max-args = 7`), and `PLR0915` (`max-statements = 60`) across all new code; pre-existing legacy hotspots are explicitly listed in `per-file-ignores` and ratcheted against growth.
   - `backend/tests/test_architecture.py` enforces layer DAG, file size (`<= 350` lines for new files; frozen ceilings for legacy files), function size (`<= 80` lines for new functions; frozen ceilings for legacy functions), and class method count (`<= 12` public methods) — favoring composition over base super-classes.
3. **Living Architecture Map (`docs/ARCHITECTURE.md`):**
   - Registered as a living specification in `docs/specs/README.md`.
   - Keeps module roles and a concise **Public Capability & Reuse Registry** (never duplicating every internal method; agents use `pyright-lsp` for exact signatures).
   - `backend/tests/test_architecture.py` verifies `docs/ARCHITECTURE.md` stays synchronized with actual modules on disk.

## Consequences
- New features cannot silently bloat legacy routers or create circular/cross-layer shortcuts without tripping `pytest` or `ruff`/`pre-commit`.
- Agents check `docs/ARCHITECTURE.md` before designing new work to reuse existing primitives (`teacher_scope`, `checker`, `phonetics`, `registry`, `pdf_blank`, `blank_recognition_service`, `task_extractor`) and update it whenever modules or public capabilities change.
- Refactoring legacy hotspots incrementally lowers ratchet ceilings until legacy exceptions are removed.
