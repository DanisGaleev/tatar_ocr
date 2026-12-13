# Architecture Map (`tatar_ocr`)

Compact living map for fast context loading, module placement, and capability reuse. Keep concise: list modules and **public reusable entry points only** — use `pyright-lsp` (`document_symbols`, `symbol_info`, `references`) for exact signatures and internal helpers. Sync whenever modules or public capabilities change (enforced by `backend/tests/test_architecture.py`).

## 1. Four Subsystems

| Subsystem | Location | Role | Consumed By |
|---|---|---|---|
| **Declarative Spec (SSOT)** | `pipeline_spec.json` | Canvas `2100×2970`, ArUco `DICT_4X4_50` IDs/anchors, thresholds, 39-letter Tatar alphabet, default ONNX path | `native/`, `blank_pipeline.py`, `backend/app/`, `kara_kuyan_frontend` |
| **Native C++20 OCR Core** | `native/` (`tatar_ocr::NativeBlankScanner`) | ArUco rectification, grid snapping, border suppression, batched `(N, 1, 64, 64)` ONNX Runtime inference, `pybind11` module `tatar_ocr_native` | Python (`blank_pipeline.py`, `blank_scanner_bridge.py`), Android NDK submodule in `kara_kuyan_frontend` |
| **ML Training & Evaluation** | `v3/`, `models/`, `benchmark/` | `TatarOCRNetV3_MultiScale` training (`train_v4.py`), INT8 ONNX export, 12-blank canonical eval (`v3/evaluate_blanks.py`) | `models/*.onnx`, `docs/PIPELINE.md` |
| **FastAPI Backend** | `backend/app/` | Teacher auth (`X-Teacher-UUID`), classes/rosters, task bank & generators (Tatar + Russian), test assembly + PDF blanks + offline bundle, Zero-Photo submission sync & transient OCR, analytics, Excel gradebook export, model manifest | `kara_kuyan_frontend` |

## 2. Backend Module Layout (`backend/app/`)

- **App entrypoint:** `main.py` — FastAPI app, lifespan/seeding, exception handlers, `/health`.
- **`core/`** — infrastructure & cross-cutting primitives:
  - `core/config.py` — `Settings` (SQLite `DATABASE_URL`, A4 constants, Yandex OCR/GPT env vars).
  - `core/database.py` — SQLAlchemy 2.0 `Base`, async engine (`PRAGMA foreign_keys=ON`), `get_db`, `init_db`.
  - `core/teacher_scope.py` — `X-Teacher-UUID` normalization and ownership checks (`normalize_teacher_uuid`, `assert_class_access`).
- **`models/`** — SQLAlchemy 2.0 ORM (`DeclarativeBase` + `Mapped`), zero business logic:
  - `models/teacher.py`, `models/school.py`, `models/task.py`, `models/test.py`, `models/submission.py`.
- **`schemas/`** — Pydantic HTTP request/response DTOs (synced with `openapi_specification.yaml`):
  - `schemas/auth.py`, `schemas/classes.py`, `schemas/task.py`, `schemas/test.py`, `schemas/submission.py`, `schemas/analytics.py`.
- **`generators/`** — pure domain algorithms (no FastAPI/SQLAlchemy/DB I/O):
  - Core & shared: `base.py`, `registry.py`, `phonetics.py`, `checker.py`, `pdf_blank.py`, `lexicon.py`.
  - Tatar generators: `antonyms.py`, `case_inflection.py`, `lexicon_tasks.py`, `morphology.py`, `phonetics_tasks.py`, `plural_affixes.py`, `reading_tasks.py`, `syntax_tasks.py`, `translation.py`, `word_formation.py`.
  - Russian primary-school (1–4) generators: `russian/lexicon.py`, `russian/phonetics.py`, `russian/lexicon_tasks.py`, `russian/morphology_tasks.py`, `russian/orthography_tasks.py`, `russian/phonetics_tasks.py`.
- **`services/`** — business orchestration, transactions, and external/native integrations (domain exceptions, no `HTTPException`):
  - `services/blank_scanner_bridge.py` — C++20 `tatar_ocr_native` loader & RAM-only blank scan wrapper.
  - `services/blank_recognition_service.py` — transient in-RAM blank recognition, QR resolution, grading, optional auto-save.
  - `services/task_extractor/` — textbook-photo extraction pipeline (`base.py`, `service.py`, `yandex_ocr.py`, `yandex_gpt.py`, `mock_extractor.py`).
- **`routers/`** — HTTP adapters only (status codes, DI, request/response wiring):
  - `routers/auth.py`, `routers/classes.py`, `routers/constructor.py`, `routers/assignments.py`, `routers/submissions.py`, `routers/analytics.py`, `routers/reports.py`, `routers/model.py`.

## 3. Layer Dependency Rules & Feature Placement (`ADR-0005`)

Enforced mechanically by `backend/tests/test_architecture.py` and Ruff (`C901`, `PLR0912/0913/0915`):

| Code Type | Must Live In | Forbidden Imports |
|---|---|---|
| HTTP routes, headers, status mapping, DI | `routers/` (thin adapters) | Other `routers/*` (no new router-to-router imports) |
| Business flows, DB orchestration, external APIs | `services/` | `routers/`, `fastapi` (`HTTPException`) — raise domain exceptions |
| Pure linguistic/grading/PDF/OCR algorithms | `generators/` | `routers/`, `services/`, `models/`, `schemas/`, `fastapi`, `sqlalchemy` |
| HTTP DTOs & validation | `schemas/` | `models/`, `routers/`, `services/`, `generators/` |
| ORM tables & DB constraints | `models/` | `routers/`, `services/`, `schemas/`, `generators/` |

- **Thin-router rule:** never append new business logic directly to legacy fat routers (`analytics.py`, `submissions.py`, `constructor.py`, `classes.py`); add only a thin endpoint adapter and place orchestration in `services/`.
- **Anti-bloat rule:** new files `<= 350` lines, new functions `<= 80` lines, classes `<= 12` public methods; prefer composition and small functions over base super-classes.

## 4. Public Capability & Reuse Registry

Check here **before** creating a new helper or service (inspect exact signatures with `pyright-lsp`):

| Capability | Module | Public Entry Points | Reuse When |
|---|---|---|---|
| Multi-teacher access isolation | `core/teacher_scope.py` | `normalize_teacher_uuid`, `assert_class_access` | Enforcing `X-Teacher-UUID` ownership on classes/students/submissions |
| Answer normalization & grading | `generators/checker.py` | `normalize_char`, `normalize_answer`, `verify_question_cells`, `calculate_final_grade`, `verify_test_submission`, `GradingScale` | Checking OCR answers or computing grades from teacher scale |
| Tatar phonetics & OCR cell rules | `generators/phonetics.py` | `OCR_ALPHABET`, `build_expected_cells`, `validate_ocr_answer`, `clean_word_for_language`, `PhoneticsError` | Validating 1–12 cell answers, Tatar vowel harmony, inflections |
| Russian phonetics & orthography | `generators/russian/phonetics.py` | `clean_russian_word`, `mask_orthogram_combination`, `analyze_russian_phonetics` | Russian primary-school task generation & validation |
| Task generator registry | `generators/registry.py` | `registry.list_supported_types`, `registry.get_generator`, `registry.assemble_variants` | Generating Tatar (`tt`) or Russian (`ru`) tasks & test variants |
| A4 PDF & image blank rendering | `generators/pdf_blank.py` | `render_blank_pdf`, `render_batch_blanks_pdf`, `render_blank_image` | Rendering ArUco+QR exam sheets matching `pipeline_spec.json` |
| C++20 native OCR scanner bridge | `services/blank_scanner_bridge.py` | `get_blank_scanner_bridge`, `NativeBlankScannerBridge` | Invoking `tatar_ocr_native` in RAM |
| Transient blank recognition flow | `services/blank_recognition_service.py` | `get_blank_recognition_service`, `BlankRecognitionService.recognize_and_verify` | Server-side blank OCR + verification + optional submission save |
| Textbook photo task extraction | `services/task_extractor/service.py` | `get_task_extractor_service`, `TaskExtractorService.extract_from_image` | Extracting structured tasks from textbook photos (Yandex/Mock) |

## 5. Cross-Repo Contract with `kara_kuyan_frontend`

- **Shared C++20 submodule:** `kara_kuyan_frontend` compiles `native/src/tatar_ocr.cpp` with `TATAR_OCR_BUILD_PYTHON=OFF` against OpenCV 5 + `onnxruntime-android`. Breaking `NativeBlankScanner` signatures or `pipeline_spec.json` schema breaks the mobile build.
- **Shared HTTP API:** Mobile client targets `/api/v1/*` documented in `api_specification.md` and `openapi_specification.yaml`.
- **Zero-Photo boundary:** Student worksheet photos are never persisted on disk, database, or logs (`ADR-0004`).
