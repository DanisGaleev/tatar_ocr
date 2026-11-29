# Spec: `docker-native-ocr-and-env`

## Goal
Fix two production `HTTP 503` failures observed on `https://api.kara-kuyan.it-aul.ru`:
1. `POST /api/v1/submissions/recognize` and `/recognize-base64` fail with `503` because `tatar_ocr_native` C++20 module is not built or installed in the Docker image.
2. `POST /api/v1/constructor/scan-task` and `/scan-task-base64` fail with `503` (`YANDEX_API_KEY is not configured`) because `backend/docker-compose.yml` overrides Yandex variables with empty `${VAR:-}` defaults instead of loading the existing project-root `.env`.

## Non-goals
- Do not bake `.env` or secret keys into the Docker image (`.dockerignore` must keep excluding `.env` and `**/.env`).
- Do not change API contracts, DB schema, `pipeline_spec.json`, or C++20 OCR recognition logic/ABI.
- Do not break Android NDK (`TATAR_OCR_BUILD_PYTHON=OFF`) or Windows native builds.

## Assumptions
- Project root contains `.env` on deployment hosts with `YANDEX_API_KEY`, `YANDEX_FOLDER_ID`, etc.
- Docker Compose v2.24+ (v5.1.2 locally) supports `env_file` entries with `path` and `required: false`.
- `python:3.12-slim-trixie` provides Debian OpenCV 4.10 (`opencv2/objdetect/aruco_detector.hpp`), matching `opencv-python-headless==4.10.0.84`.

## Acceptance Criteria
- **AC-1:** `.dockerignore` allows `native/CMakeLists.txt`, `native/include/`, and `native/src/` while keeping `native/build/` and all `.env` files excluded.
- **AC-2:** `backend/Dockerfile` uses a multi-stage build on `python:3.12-slim-trixie` to compile `tatar_ocr_native` against OpenCV 4.10 + ONNX Runtime 1.21 (`libonnxruntime-dev`) + `nlohmann/json` + `pybind11`, installs only runtime shared libraries (`libopencv-*410`, `libonnxruntime1.21`) in the final non-root image, and places `tatar_ocr_native*.so` where `NativeBlankScannerBridge` loads it cleanly.
- **AC-3:** `backend/docker-compose.yml` loads project-root `../.env` (`required: false`) via `env_file` without clobbering `YANDEX_*` values with empty `${VAR:-}` defaults, while pinning container `DATABASE_URL=sqlite+aiosqlite:////data/tatar_ocr.db`.
- **AC-4:** Local Docker container built and started via `docker compose` serves `200 OK` on `/health`, recognizes real blank `benchmark/images/blank_01.jpg` via `POST /api/v1/submissions/recognize` (no `503`), and runs live Yandex OCR/GPT via `POST /api/v1/constructor/scan-task` (no `503 YANDEX_API_KEY is not configured`).
- **AC-5:** Existing backend `pytest` suite passes without regressions.

## Spec Deltas (ADDED / MODIFIED / REMOVED)
- **MODIFIED** `backend/Dockerfile` & `.dockerignore`: Docker backend image now builds and bundles the C++20 `tatar_ocr_native` module and ONNX Runtime C++ shared library for server-side blank recognition.
- **MODIFIED** `backend/docker-compose.yml`: Compose service loads project-root `../.env` (with optional `backend/.env` override) via `env_file` instead of clobbering Yandex vars with empty defaults.
- *(No changes to `api_specification.md`, `openapi_specification.yaml`, `pipeline_spec.json`, or `docs/adr/`.)*
