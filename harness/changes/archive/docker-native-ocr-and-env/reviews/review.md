# Independent Review: `docker-native-ocr-and-env`

Verdict: accept-with-notes

- **Reviewer:** Fresh-Context Evaluator (`research` subagent)
- **Branch:** `fix/docker-native-ocr-and-env` (against `origin/main` `0e329d1`)
- **Reviewed Scope:** `git diff origin/main`, `.dockerignore`, `backend/Dockerfile`, `backend/docker-compose.yml`, `native/src/py_module.cpp`, `harness/changes/active/docker-native-ocr-and-env/{spec.md,plan.md,tasks.md,checks.json}`

## 1. API Contract & Zero-Photo (152-ФЗ) + Secrets Hygiene
- **Pass — Zero API/schema drift:** `git diff origin/main -- backend/app docs/specs` is empty; routers, Pydantic schemas, DB models, `api_specification.md`, and `openapi_specification.yaml` are untouched.
- **Pass — Zero-Photo / 152-ФЗ preserved:** No changes to `backend/app/routers/submissions.py` or `constructor.py`; no student photo persistence introduced.
- **Pass — Secrets excluded from image:** `.dockerignore` retains `.env`, `.env.*`, `**/.env`, and `**/.env.*` exclusions, and `backend/Dockerfile` never copies `.env` into any build layer. `backend/docker-compose.yml` removes the empty `${YANDEX_*:-}` overrides in `environment:` and loads `../.env` (`required: false`) at container runtime via `env_file`.

## 2. C++20 / Python / Android NDK Parity
- **Pass — Zero `pybind11` leaks into `tatar_ocr_core`:** `git diff origin/main -- native/include native/src/tatar_ocr.cpp` is empty; `native/include/tatar_ocr.hpp` and `native/src/tatar_ocr.cpp` are untouched, preserving `TATAR_OCR_BUILD_PYTHON=OFF` Android NDK and C++ core parity.
- **Pass — Portable fix in `native/src/py_module.cpp:39`:** Changing `py::array_t<uint8_t>({0, 0})` to `py::array_t<uint8_t>(std::vector<py::ssize_t>{0, 0})` resolves GCC 14 + pybind11 2.13 overload ambiguity and matches the `std::vector<py::ssize_t>` pattern already used on lines 41–51. Portable across GCC 14.2.0 (Debian Trixie) and MSVC.
- **Pass — Build context hygiene:** `.dockerignore` whitelists only `native/CMakeLists.txt`, `native/include/`, and `native/src/` while keeping `native/build/` excluded.

## 3. ML Benchmark Evaluator
- **Pass (N/A) — No ML/SSOT changes:** `git diff origin/main -- pipeline_spec.json models` is empty; `pipeline_spec.json` and `models/tatar_ocr_v4_handwritten39_int8.onnx` are unchanged, so re-running `v3/evaluate_blanks.py` is not required.

## 4. Backend QA & Hygiene
- **Pass — Backend test suite:** Independent execution of `.\.venv\Scripts\python.exe -m pytest backend\tests -q` passed (`200 passed` in 23.83s).
- **Pass — Repo & harness hygiene:** Only the 4 expected code/config files and harness artifacts are modified; zero temporary/scratch scripts left in the repository.
- **Notes / Deployment Caveats:**
  - **Existing `/data` volume ownership:** `backend/Dockerfile` runs as non-root `appuser` (UID `10001`). On hosts with a pre-existing root-owned `tatar_ocr_data` named volume, ensure ownership is migrated to `10001:10001` if SQLite readonly errors occur.
  - **Spec wording alignment:** `spec.md` AC-2 and AC-3 updated to match Debian Trixie `libonnxruntime1.21` and `../.env`-only `env_file` prior to archival.
