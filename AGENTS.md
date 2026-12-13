# AGENTS.md

## Project
- **Tatar OCR («Кара куян»)** — backend (FastAPI + SQLite), C++20 native OCR core (`tatar_ocr_core`), ML training/eval pipeline (`v3/`), and shared declarative spec (`pipeline_spec.json`).
- **Zero-Photo & 152-ФЗ:** worksheet camera frames stay on the teacher's device; backend ingests only structured JSON results (`backend/app/routers/submissions.py`). Textbook-photo extraction (`backend/app/routers/constructor.py`) is an explicit isolated exception and must not store raw student photos.
- **Sister repository:** `kara_kuyan_frontend` (consumes `native/` as a Git submodule and the FastAPI OpenAPI contract).

## Context Loading Order
1. `AGENTS.md` (this file)
2. `docs/ECL.md` (change lifecycle)
3. `docs/STATUS.md` (current state & Session Handoff)
4. Active change in `harness/changes/active/<slug>/` (`summary.md`, `spec.md`, `plan.md`, `tasks.md`, `checks.json`) if present
5. Only the task-specific docs/specs needed (`docs/ARCHITECTURE.md`, `docs/specs/README.md`, `docs/adr/`)

## Verified Commands (Windows PowerShell)
- **Backend unit & API tests:**
  `.\.venv\Scripts\python.exe -m pytest backend\tests -q`
- **Single backend test file (preferred during iteration):**
  `.\.venv\Scripts\python.exe -m pytest backend\tests\test_api.py -q`
- **Run FastAPI backend locally:**
  `.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000`
- **Build C++20 native core (`tatar_ocr_core` + `tatar_ocr_native`):**
  `cmake -S native -B native\build -DCMAKE_BUILD_TYPE=Release`
  `cmake --build native\build --config Release`
- **OCR 12-sheet benchmark (note `--model`, not `--onnx`):**
  `.\.venv\Scripts\python.exe v3\evaluate_blanks.py --model models\tatar_ocr_v4_handwritten39_int8.onnx`
- **Lint & format (Ruff):**
  `.\.venv\Scripts\ruff.exe check .`
  `.\.venv\Scripts\ruff.exe format --check .`
- **Static type check / LSP (Pyright):**
  `.\.venv\Scripts\pyright.exe` *(configured via `pyrightconfig.json`; live MCP LSP server `pyright-lsp` via `jons-mcp-pyright`)*
- **Pre-commit hooks:**
  `.\.venv\Scripts\pre-commit.exe install`
  `.\.venv\Scripts\pre-commit.exe run --all-files`

## Hard Boundaries
- **Autopilot (no user memorization):** Drive the ECL/OpenSpec/checks.json workflow proactively from plain user requests ("add feature X", "fix bug Y"). Never expect the user to remember harness commands or file names; guide them with concise checkpoints ("Confirm plan?", "Ready to close/archive?").
- **No structured implementation without an active change** in `harness/changes/active/` (see `docs/ECL.md` for Small vs Structured Change).
- **One active change** at a time; at most one writer per file.
- **Default-FAIL verification:** every criterion in `checks.json` starts `"status": "FAIL"` and flips to `"PASS"` only with recorded `command` + `evidence`. Never claim tests/builds pass unless run after the final edit.
- **Honest failure & no test tampering:** if existing or new logic contradicts the spec, domain rules, or invariants, report the defect explicitly and stop/escalate — never rationalize broken logic. Never weaken assertions, skip checks, or rewrite failing tests to fit a broken implementation. Changing an existing test is allowed ONLY when the spec itself changes and is recorded in `spec.md` + `Decision Log`.
- **Spec-first TDD gate:** for behavioral changes and bugfixes, follow `Analyze (pyright-lsp) -> Spec -> Failing Tests (Red) -> Implementation (Green) -> Full Verification`. Tests derived from `spec.md` before implementation act as the locked behavioral contract.
- **Real & adversarial tests (no over-mocking / no tautologies):** tests must exercise real project code (real SQLite with FK pragmas, real FastAPI routes/schemas, real domain/native logic) — never mock the unit under test, and never test mock return values or third-party library internals. Mock ONLY external network/paid boundaries (e.g. Yandex OCR/GPT) and test *our* failure handling (timeouts, 5xx, malformed JSON). Cover happy-path state, boundaries, and negative/logic-breaking (adversarial) cases.
- **Role separation (Structured Changes):** separate concerns across distinct agents/passes for non-trivial changes — Architect (read-only analysis & cross-module contract alignment), Test Author (spec-driven Red tests), Implementer (production code only, cannot relax locked tests), and Fresh-Context Auditor (independent diff, test-integrity, and verification pass). Agree cross-module contracts in `plan.md` before editing.
- **C++20 / Python / Android parity:** `native/` is compiled by Android NDK (`TATAR_OCR_BUILD_PYTHON=OFF`) in `kara_kuyan_frontend` and via `pybind11` here. Keep `pipeline_spec.json` as SSOT; do not diverge C++ and Python geometry/preprocessing logic.
- **Contract integrity:** any API change requires checking `api_specification.md` and `openapi_specification.yaml` (OpenSpec delta) without breaking `kara_kuyan_frontend` assumptions silently.
- **Code quality & LSP integrity:** always run `ruff check .`, `ruff format --check .`, and `pyright` (and use the Pyright LSP for symbol navigation, type checking, and safe refactoring) before finishing any Python change to preserve FastAPI/Pydantic API contracts, cross-module interfaces, and codebase integrity. Pre-commit runs Ruff automatically on commit — never bypass hooks (`--no-verify`) to hide failures.
- **Update relevant ADR** in `docs/adr/` before altering architectural invariants.
- **Architectural consistency & reuse (`ADR-0005`):** consult `docs/ARCHITECTURE.md` (Layer DAG + Public Capability Registry) before designing new features so logic is placed in the right layer and existing helpers are reused rather than duplicated. Keep routers thin, avoid God-classes/super-classes, respect Ruff complexity limits (`C901`, `PLR0912/0913/0915`) and `backend/tests/test_architecture.py`, and sync `docs/ARCHITECTURE.md` whenever modules or public capabilities change.
- **Workspace hygiene:** never leave temporary `tmp_*` / `test_*` / `debug_*` scripts in the repo.

## Pyright LSP MCP Protocol (Contract & Transitive-Logic Safety)
Use the `pyright-lsp` MCP server (`references`, `definition`, `type_definition`, `symbol_info`, `type_info`, `document_symbols`, `diagnostics`, `preview_rename`) **before editing** whenever a change can affect callers or downstream logic:
- **Altering method, class, or module logic:** trace all direct and transitive callers (`references` -> `definition` / `symbol_info`) to verify hidden invariants and side effects are not broken.
- **Changing input/output types or signatures:** inspect `type_info`, `type_definition`, and every call site via `references` before editing so FastAPI/Pydantic schemas, `native/` bridges, and tests stay aligned.
- **Changing domain meaning with identical primitive types** (e.g. same `int`/`float`/`str` signature, but different units, coordinate frame, scale, or semantics): static type checks alone will NOT catch semantic drift — audit every caller returned by `references` and `symbol_info` to update or validate all consumers consistently.
- **Safe renames & post-edit check:** run `preview_rename` before renaming symbols, and verify modified files with `diagnostics` plus repo-wide `ruff` + `pyright`.

## Rule Evolution (Error-Driven)
- Keep this file concise (< 120 lines). Add a rule only when an agent repeats the same mistake twice; prune obsolete rules instead of piling up prose.
