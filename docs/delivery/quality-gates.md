# Quality Gates

Every gate follows the **Default-FAIL** rule: a gate passes only with an observed command + output recorded after the final edit.

| Contour | Gate | Command / Check | Current Baseline |
|---|---|---|---|
| **Backend API & Domain** | Pytest suite | `.\.venv\Scripts\python.exe -m pytest backend\tests -q` | ✅ `204 passed` (incl. `test_architecture.py`) |
| **Architectural Fitness** | Layer DAG, size/method ratchets & `ARCHITECTURE.md` sync | `.\.venv\Scripts\python.exe -m pytest backend\tests\test_architecture.py -q` | ✅ Enforced by `ADR-0005` |
| **Test Design & Integrity** | Real, boundary & adversarial tests | Audit `tests/` diff: real SQLite (FK pragma) & domain code; mocks ONLY for external network/paid APIs (testing *our* failure handling); happy-path state + boundaries + adversarial/logic-breaking cases; zero weakened assertions | ✅ Enforced by `AGENTS.md` & `reviews/review.md` |
| **Lint, Complexity & Format (Ruff)** | Ruff check (`C901`, `PLR0912/0913/0915`) & format | `.\.venv\Scripts\ruff.exe check .` & `.\.venv\Scripts\ruff.exe format --check .` | ✅ `0 errors`, all files formatted |
| **Static Types & LSP (Pyright)** | Pyright CLI + `pyright-lsp` MCP | `.\.venv\Scripts\pyright.exe` + `pyright-lsp` pre-edit caller/type trace | ✅ `0 errors, 0 warnings` (2026-12-10) |
| **API Contract** | OpenAPI & prose sync | Diff `backend/app/routers/` + `schemas/` against `openapi_specification.yaml` & `api_specification.md` | ⚠️ Manual diff required on API edits |
| **Native C++20 Core** | CMake Release build | `cmake -S native -B native\build -DCMAKE_BUILD_TYPE=Release` then `cmake --build native\build --config Release` | ⏳ Verify whenever `native/` changes |
| **Android NDK Compatibility** | No Python-only leak in `tatar_ocr_core` | Keep `tatar_ocr.hpp`/`tatar_ocr.cpp` free of `<pybind11/...>` (`TATAR_OCR_BUILD_PYTHON=OFF` safe) | ✅ Enforced by `native/CMakeLists.txt` |
| **ML / OCR Pipeline** | 12-blank benchmark | `.\.venv\Scripts\python.exe v3\evaluate_blanks.py --model models\tatar_ocr_v4_handwritten39_int8.onnx` | ✅ Recorded in `docs/PIPELINE.md` (`96.88%` Acc_char) |
| **Dataset / Augmentation** | Pipeline test script | `.\.venv\Scripts\python.exe main.py --test` | ✅ Passed 5/5 stages (2026-12-10) |
| **Privacy (Zero-Photo / 152-ФЗ)** | No student blank persistence | Audit `backend/app/routers/` & `services/` for disk/DB image writes | ✅ Enforced by ADR-0004 |
