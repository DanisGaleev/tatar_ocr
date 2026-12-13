# Independent Review (Fresh-Context Evaluator) — <title>

Evaluated in a fresh context / independent review pass against `spec.md`, `checks.json`, and actual workspace state.

## Verdict

`pending` <!-- accept | accept-with-notes | changes-required -->

## Evaluator Verification

- [ ] Read `spec.md` deltas and `checks.json` before inspecting code.
- [ ] Audited `tests/` diff: zero weakened/deleted assertions, no over-mocking of internal logic, no tautological/third-party-only tests, and boundary + adversarial cases are present.
- [ ] Verified new/bugfix tests fail without the fix (or would fail on a violated invariant) and no broken logic was rationalized away.
- [ ] Re-ran key test/build/lint/type/eval commands independently (never trust narrated results).
- [ ] Verified every `"PASS"` item in `checks.json` reflects the **final** edited state.
- [ ] Verified living specs (`docs/specs/README.md`) match `spec.md` Spec Deltas.

## Subsystem Lenses Applied

- **API Contract & Zero-Photo (152-ФЗ):** <PASS / N/A / finding>
- **C++20 / Python / Android NDK Parity:** <PASS / N/A / finding>
- **ML Benchmark & Metrics (`ocr_metrics_specification.md`):** <PASS / N/A / finding>
- **Backend QA, Migrations & Hygiene:** <PASS / N/A / finding>

## Deviations from Plan

| Deviation | Justified? | Note |
|---|---|---|

## Issues Found

- <none | issue → severity → required action>

## Residual Risks

- <what remains unverified or deferred>
