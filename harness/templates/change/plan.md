# Plan (ExecPlan) — <title>

HOW the spec is delivered. Living plan updated across sessions.

## Approach

<chosen approach and why; rejected alternatives in one line each>

## Existing Capabilities Reused (from `docs/ARCHITECTURE.md` & `pyright-lsp`)

- `<module / entry point>` — <what is reused instead of re-implementing; write "None (verified via ARCHITECTURE.md)" only if genuinely new>

## Layer Placement & Anti-Bloat Check (`ADR-0005`)

- **Target layers:** `<routers -> services -> generators/models; schemas>` (confirm thin routers, domain exceptions in `services/`, no God-classes/super-classes)
- **Architecture map impact:** `<no new modules | update docs/ARCHITECTURE.md on close>`

## Milestones

1. **M1 — <slice/interface/tests>:** <verifiable milestone>
2. **M2 — <implementation>:** <verifiable milestone>
3. **M3 — <verification & spec sync>:** <verifiable milestone>

## File Ownership

| File / Area | Writer | Notes |
|---|---|---|
| `<path>` | `<agent>` | <scope> |

Rule: one writer per file. Parallel work is read-only analysis or strictly disjoint files.

## Risks & Mitigations

- <risk> → <mitigation>

## Surprises & Discoveries

*(Update during execution whenever codebase/tests/build reveal unexpected facts)*
- `<YYYY-MM-DD>`: <observation and impact on plan>

## Decision Log

*(Record mid-flight technical choices so context resets do not lose rationale)*
- `<YYYY-MM-DD>`: <decision> — <why>
