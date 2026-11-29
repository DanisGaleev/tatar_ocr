# ExecPlan: `docker-native-ocr-and-env`

## Approach
1. Whitelist `native/CMakeLists.txt`, `native/include/`, and `native/src/` in `.dockerignore` (keeping `native/build/` and `.env*` excluded).
2. Convert `backend/Dockerfile` into a 2-stage build on `python:3.12-slim-trixie`:
   - `native-builder`: installs `build-essential`, `cmake`, `curl`, `ca-certificates`, `libopencv-dev`, `nlohmann-json3-dev`, `pybind11-dev`, downloads official ONNX Runtime C++ SDK `1.20.1` (`x64`/`aarch64` via `TARGETARCH`), compiles `tatar_ocr_native` with `-Wl,--as-needed`, and verifies linked shared libraries via `ldd`.
   - `runtime`: installs slim OpenCV runtime libs + `libgomp1` + `libglib2.0-0` + fonts, copies `libonnxruntime.so*` into `/usr/local/lib` + `ldconfig`, copies `tatar_ocr_native*.so` into `/app/native/build/`, keeps `backend/requirements.txt`, `fonts/`, `pipeline_spec.json`, `models/tatar_ocr_v4_handwritten39_int8.onnx`, `backend/app/`, and non-root `appuser`.
3. Update `backend/docker-compose.yml` to load `../.env` and `.env` (`required: false`) via `env_file`, removing empty-string `${YANDEX_*:-}` overrides in `environment:`.
4. Build and run container locally via `docker compose -f backend/docker-compose.yml up -d --build`, test `/health`, `POST /api/v1/submissions/recognize` with `benchmark/images/blank_01.jpg`, and `POST /api/v1/constructor/scan-task` with `benchmark/images/blank_01.jpg` (and a textbook-like exercise image if helpful), then stop the local container.

## Rejected Alternatives
- **Baking `.env` into Docker image:** Rejected for security (secrets must never enter image layers).
- **Python-only fallback for `/submissions/recognize`:** Rejected because `AGENTS.md` mandates C++20 / Python / Android parity through `tatar_ocr_core`.

## Milestones & File Ownership
- **M1:** Update `.dockerignore`, `backend/Dockerfile`, `backend/docker-compose.yml` (owner: main agent).
- **M2:** Build Docker image, inspect `ldd` & runtime import, verify `/health`, `/submissions/recognize`, and `/constructor/scan-task` against live running local container (owner: main agent).
- **M3:** Run `backend/tests` and fresh-context evaluator review (owner: main agent + fresh-context `research` subagent).
- **M4:** Update `docs/STATUS.md`, archive active change, commit, push `fix/docker-native-ocr-and-env`, provide GitHub PR URL.

## Surprises & Discoveries
- `native/include/tatar_ocr.hpp` includes `<opencv2/objdetect/aruco_detector.hpp>` (OpenCV >= 4.7), so pinning `python:3.12-slim-trixie` (Debian 13, OpenCV 4.10) avoids Debian 12 OpenCV 4.6 build failures.
- `backend/docker-compose.yml` previously had `YANDEX_API_KEY=${YANDEX_API_KEY:-}`, which clobbers `env_file` and evaluates to `""` when Compose is run from `backend/` while `.env` sits in repo root.
- GCC 14 + pybind11 2.13 in Debian Trixie rejected ambiguous `py::array_t<uint8_t>({0, 0})` in `native/src/py_module.cpp:39`; fixed cleanly with `std::vector<py::ssize_t>{0, 0}` matching lines 41–51.

## Decision Log
- 2026-11-29: Pin Docker base image to `python:3.12-slim-trixie` for OpenCV 4.10 parity with `opencv-python-headless==4.10.0.84`.
- 2026-11-29: GitHub `onnxruntime-linux-x64-1.20.1.tgz` returned 404; switched to official Debian Trixie packages `libonnxruntime-dev` (builder) and `libonnxruntime1.21` (runtime) for zero external tarball downloads and multi-arch support.
