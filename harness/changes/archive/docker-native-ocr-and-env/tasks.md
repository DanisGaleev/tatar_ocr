# Tasks: `docker-native-ocr-and-env`

- [x] **T1:** Update `.dockerignore` to include `native/CMakeLists.txt`, `native/include/`, `native/src/` while excluding `native/build/` and `.env*` (files: `.dockerignore`)
- [x] **T2:** Convert `backend/Dockerfile` to multi-stage build compiling C++20 `tatar_ocr_native` + ONNX Runtime 1.21 on `python:3.12-slim-trixie`, plus fix GCC 14 `py::array_t<uint8_t>` overload ambiguity in `native/src/py_module.cpp:39` (files: `backend/Dockerfile`, `native/src/py_module.cpp`)
- [x] **T3:** Update `backend/docker-compose.yml` to load project-root `../.env` via `env_file` without empty Yandex env overrides (files: `backend/docker-compose.yml`)
- [x] **T4:** Build & start local Docker container and verify `/health`, `/api/v1/submissions/recognize` + `/recognize-base64`, and `/api/v1/constructor/scan-task` on `benchmark/images/blank_01.jpg`, then tear down container
- [x] **T5:** Run `backend/tests` (`200 passed`) and independent Fresh-Context Evaluator review into `reviews/review.md` (`accept-with-notes`)
- [x] **T6:** Update `checks.json`, `docs/STATUS.md`, archive change, commit, push branch, and output PR link

## Session Handoff
- All acceptance criteria verified and archived into `harness/changes/archive/docker-native-ocr-and-env/`.
