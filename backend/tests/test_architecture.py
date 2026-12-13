"""Executable architectural fitness tests for backend/app/ (ADR-0005).

Enforces:
1. Directed layered dependency boundaries (no forbidden cross-layer imports).
2. File size, class public-method count, and function length caps with frozen
   ratchet ceilings for pre-existing legacy hotspots (may shrink, never grow).
3. Synchronization between actual backend/app/ modules and docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP = REPO_ROOT / "backend" / "app"
ARCHITECTURE_DOC = REPO_ROOT / "docs" / "ARCHITECTURE.md"

# New-code caps (ADR-0005)
MAX_NEW_FILE_LINES = 350
MAX_CLASS_PUBLIC_METHODS = 12
MAX_NEW_FUNC_LINES = 80

# Legacy file line ceilings (ratchet: shrink allowed, growth fails CI)
LEGACY_FILE_LINE_CEILINGS: dict[str, int] = {
    "generators/lexicon.py": 578,
    "generators/morphology.py": 477,
    "generators/pdf_blank.py": 514,
    "generators/phonetics.py": 465,
    "generators/russian/lexicon.py": 482,
    "generators/russian/orthography_tasks.py": 405,
    "main.py": 595,
    "routers/analytics.py": 636,
    "routers/classes.py": 421,
    "routers/constructor.py": 536,
    "routers/submissions.py": 537,
    "services/blank_recognition_service.py": 428,
    "services/task_extractor/yandex_gpt.py": 365,
}

# Legacy function line ceilings (ratchet: shrink allowed, growth fails CI)
LEGACY_FUNC_LINE_CEILINGS: dict[tuple[str, str], int] = {
    ("generators/checker.py", "verify_question_cells"): 110,
    ("generators/pdf_blank.py", "_draw_blank_page"): 281,
    ("generators/registry.py", "assemble_variants"): 118,
    ("main.py", "seed_initial_data"): 341,
    ("routers/analytics.py", "compute_handwriting_metrics"): 81,
    ("routers/analytics.py", "get_student_analytics"): 168,
    ("routers/analytics.py", "get_class_analytics"): 162,
    ("routers/analytics.py", "get_assignment_analytics"): 121,
    ("routers/assignments.py", "get_blank_pdf"): 82,
    ("routers/classes.py", "assign_test_to_class"): 89,
    ("routers/constructor.py", "assemble_modular_test"): 131,
    ("routers/reports.py", "_build_gradebook_xlsx"): 93,
    ("routers/reports.py", "export_gradebook"): 97,
    ("routers/submissions.py", "_upsert_verified_submission"): 93,
    ("services/blank_recognition_service.py", "recognize_and_verify"): 223,
    ("services/task_extractor/mock_extractor.py", "classify_and_extract"): 146,
    ("services/task_extractor/service.py", "extract_from_image"): 192,
    ("services/task_extractor/yandex_gpt.py", "classify_and_extract"): 153,
}

# Single pre-existing router-to-router import (do not add new entries; move shared helpers to services/)
LEGACY_ALLOWED_IMPORTS: set[tuple[str, str]] = {
    ("routers/assignments.py", "app.routers.classes"),
}

FORBIDDEN_LAYER_PREFIXES: dict[str, tuple[str, ...]] = {
    "models": ("app.routers", "app.services", "app.schemas", "app.generators"),
    "schemas": ("app.models", "app.routers", "app.services", "app.generators"),
    "generators": (
        "app.routers",
        "app.services",
        "app.models",
        "app.schemas",
        "fastapi",
        "sqlalchemy",
    ),
    "services": ("app.routers", "fastapi"),
    "routers": ("app.routers",),
}


def _collect_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_backend_layer_dependency_dag() -> None:
    """Enforce directed layer boundaries across backend/app/ (ADR-0005)."""
    violations: list[str] = []

    for path in sorted(BACKEND_APP.rglob("*.py")):
        rel = path.relative_to(BACKEND_APP).as_posix()
        if rel == "routers/__init__.py":
            continue
        layer = rel.split("/")[0] if "/" in rel else "root"
        forbidden = FORBIDDEN_LAYER_PREFIXES.get(layer)
        if not forbidden:
            continue

        for mod in sorted(_collect_imports(path)):
            if (rel, mod) in LEGACY_ALLOWED_IMPORTS:
                continue
            if any(mod == prefix or mod.startswith(f"{prefix}.") for prefix in forbidden):
                violations.append(f"{rel} [{layer}] imports forbidden module `{mod}`")

    assert not violations, "Layer dependency violations (see ADR-0005):\n" + "\n".join(violations)


def test_no_god_classes_or_unbounded_file_growth() -> None:
    """Prevent God-files and God-classes while ratcheting legacy hotspots (ADR-0005)."""
    file_violations: list[str] = []
    class_violations: list[str] = []

    for path in sorted(BACKEND_APP.rglob("*.py")):
        rel = path.relative_to(BACKEND_APP).as_posix()
        source = path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        ceiling = LEGACY_FILE_LINE_CEILINGS.get(rel, MAX_NEW_FILE_LINES)

        if line_count > ceiling:
            file_violations.append(
                f"{rel}: {line_count} lines exceeds limit {ceiling} "
                "(extract new logic into a focused service/module per ADR-0005)"
            )

        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                public_methods = [
                    item.name
                    for item in node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_")
                ]
                if len(public_methods) > MAX_CLASS_PUBLIC_METHODS:
                    class_violations.append(
                        f"{rel}:{node.name} has {len(public_methods)} public methods (max {MAX_CLASS_PUBLIC_METHODS})"
                    )

    assert not file_violations, "File size ratchet violations:\n" + "\n".join(file_violations)
    assert not class_violations, "God-class public method cap violations:\n" + "\n".join(class_violations)


def test_no_unbounded_function_growth() -> None:
    """Keep new functions <= 80 lines and prevent legacy functions from growing (ADR-0005)."""
    violations: list[str] = []

    for path in sorted(BACKEND_APP.rglob("*.py")):
        rel = path.relative_to(BACKEND_APP).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno is not None:
                length = node.end_lineno - node.lineno + 1
                ceiling = LEGACY_FUNC_LINE_CEILINGS.get((rel, node.name), MAX_NEW_FUNC_LINES)
                if length > ceiling:
                    violations.append(
                        f"{rel}:{node.name} is {length} lines (limit {ceiling}); split helper logic cleanly"
                    )

    assert not violations, "Function length ratchet violations:\n" + "\n".join(violations)


def test_architecture_md_stays_in_sync_with_backend_modules() -> None:
    """Ensure docs/ARCHITECTURE.md lists every backend/app module and has no dead paths."""
    doc_text = ARCHITECTURE_DOC.read_text(encoding="utf-8")

    missing_modules: list[str] = []
    for path in sorted(BACKEND_APP.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        rel = path.relative_to(BACKEND_APP).as_posix()
        # Check either full relative path (e.g. routers/auth.py) or basename inside its section
        if rel not in doc_text and path.name not in doc_text:
            missing_modules.append(rel)

    assert not missing_modules, (
        "Modules missing from docs/ARCHITECTURE.md (sync Architecture Map per ADR-0005):\n"
        + "\n".join(f"- backend/app/{m}" for m in missing_modules)
    )

    # Verify explicit backend-layer file paths referenced in backticks still exist on disk
    stale_refs: list[str] = []
    layer_pattern = re.compile(r"`((?:core|models|schemas|routers|services|generators)/[a-zA-Z0-9_/]+\.py)`")
    for match in layer_pattern.finditer(doc_text):
        rel_ref = match.group(1)
        if not (BACKEND_APP / rel_ref).exists():
            stale_refs.append(rel_ref)

    assert not stale_refs, "Stale/deleted module paths found in docs/ARCHITECTURE.md:\n" + "\n".join(stale_refs)
