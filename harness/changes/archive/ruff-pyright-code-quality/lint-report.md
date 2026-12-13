# Baseline Lint & Type Report (Ruff + Pyright)

- **Branch:** `chore/ruff-pyright-code-quality`
- **Tools:** `ruff 0.17.6`, `pre-commit 4.7.0`, `pyright 1.1.414` (`basic` mode, Python 3.12)
- **Ruff lint total:** 1205 findings
- **Ruff format:** 83 files would be reformatted
- **Pyright total:** 294 errors, 2 warnings across 101 analyzed files

## Summary by Rule

### Ruff Lint Rules
| Code | Count |
|---|---:|
| `UP045` | 297 |
| `UP006` | 254 |
| `W293` | 168 |
| `I001` | 112 |
| `E402` | 112 |
| `F401` | 93 |
| `UP035` | 81 |
| `UP017` | 16 |
| `UP015` | 13 |
| `B904` | 12 |
| `SIM116` | 7 |
| `SIM118` | 5 |
| `SIM108` | 5 |
| `F541` | 5 |
| `UP007` | 4 |
| `F841` | 4 |
| `B905` | 4 |
| `SIM103` | 3 |
| `UP012` | 3 |
| `UP024` | 2 |
| `SIM300` | 1 |
| `W291` | 1 |
| `B007` | 1 |
| `F821` | 1 |
| `SIM105` | 1 |

### Pyright Rules
| Severity | Rule | Count |
|---|---|---:|
| error | `reportArgumentType` | 194 |
| error | `reportAttributeAccessIssue` | 36 |
| error | `reportGeneralTypeIssues` | 23 |
| error | `reportOptionalMemberAccess` | 16 |
| error | `reportPrivateImportUsage` | 8 |
| error | `reportCallIssue` | 7 |
| error | `reportOptionalSubscript` | 5 |
| warning | `reportMissingImports` | 2 |
| error | `reportOperatorIssue` | 2 |
| error | `reportOptionalOperand` | 1 |
| error | `reportReturnType` | 1 |
| error | `reportUndefinedVariable` | 1 |

## Files Requiring Reformatting (`ruff format --check .`)
- `backend/app/core/config.py`
- `backend/app/core/database.py`
- `backend/app/generators/antonyms.py`
- `backend/app/generators/base.py`
- `backend/app/generators/case_inflection.py`
- `backend/app/generators/checker.py`
- `backend/app/generators/lexicon.py`
- `backend/app/generators/lexicon_tasks.py`
- `backend/app/generators/morphology.py`
- `backend/app/generators/pdf_blank.py`
- `backend/app/generators/phonetics.py`
- `backend/app/generators/plural_affixes.py`
- `backend/app/generators/reading_tasks.py`
- `backend/app/generators/registry.py`
- `backend/app/generators/russian/lexicon.py`
- `backend/app/generators/syntax_tasks.py`
- `backend/app/generators/translation.py`
- `backend/app/main.py`
- `backend/app/models/school.py`
- `backend/app/models/submission.py`
- `backend/app/models/task.py`
- `backend/app/models/teacher.py`
- `backend/app/models/test.py`
- `backend/app/routers/analytics.py`
- `backend/app/routers/assignments.py`
- `backend/app/routers/auth.py`
- `backend/app/routers/classes.py`
- `backend/app/routers/constructor.py`
- `backend/app/routers/model.py`
- `backend/app/routers/reports.py`
- `backend/app/routers/submissions.py`
- `backend/app/schemas/analytics.py`
- `backend/app/schemas/classes.py`
- `backend/app/schemas/submission.py`
- `backend/app/schemas/task.py`
- `backend/app/schemas/test.py`
- `backend/app/services/blank_recognition_service.py`
- `backend/app/services/blank_scanner_bridge.py`
- `backend/app/services/task_extractor/base.py`
- `backend/app/services/task_extractor/mock_extractor.py`
- `backend/app/services/task_extractor/service.py`
- `backend/app/services/task_extractor/yandex_gpt.py`
- `backend/app/services/task_extractor/yandex_ocr.py`
- `backend/tests/test_api.py`
- `backend/tests/test_blank_recognition.py`
- `backend/tests/test_checker.py`
- `backend/tests/test_generators.py`
- `backend/tests/test_ground_truth_lexicon.py`
- `backend/tests/test_new_generators.py`
- `backend/tests/test_phonetics.py`
- `backend/tests/test_russian_api_and_isolation.py`
- `backend/tests/test_russian_generators.py`
- `backend/tests/test_school_and_analytics_api.py`
- `backend/tests/test_stage1_critical_fixes.py`
- `backend/tests/test_stage2_ocr_pdf_generators.py`
- `backend/tests/test_stage3_auth_manifest_openapi.py`
- `backend/tests/test_task_extractor.py`
- `benchmark/README.md`
- `benchmark/create_ground_truth.py`
- `blank_pipeline.py`
- `docs/PIPELINE.md`
- `export_final_dataset.py`
- `finetune_advanced_pipeline.py`
- `generate_collection_pdf.py`
- `generate_modular_blank.py`
- `main.py`
- `pipeline_debug.py`
- `process_realdataset.py`
- `run_finetuning_uppercase.py`
- `tatar_ocr_augmentation.py`
- `tatar_ocr_dataset.py`
- `test_pipeline.py`
- `train_tatar_ocr.py`
- `train_tatar_ocr_v2.py`
- `v3/architecture.py`
- `v3/compare_v2_v3.py`
- `v3/dataset.py`
- `v3/evaluate_blanks.py`
- `v3/finetune_v3_stage2.py`
- `v3/screen_architectures.py`
- `v3/train_v3.py`
- `v3/train_v4.py`
- `visualize_pipeline.py`

## Task 1: backend-api-core
- **Ruff lint findings:** 285 across 26 files
- **Pyright diagnostics:** 149 across 8 files

### `backend/app/core/config.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L12:1 `W293` Blank line contains whitespace
- L34:1 `W293` Blank line contains whitespace

### `backend/app/core/database.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` Import from `collections.abc` instead: `AsyncGenerator`

### `backend/app/core/teacher_scope.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L7:33 `UP045` Use `X | None` for type annotations
- L7:75 `UP045` Use `X | None` for type annotations
- L26:60 `UP045` Use `X | None` for type annotations
**Pyright:**
- L28:8 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool] | Column[str] | Literal[''] | None"

### `backend/app/main.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L260:1 `W293` Blank line contains whitespace

### `backend/app/models/__init__.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted

### `backend/app/models/school.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L14:64 `UP017` Use `datetime.UTC` alias
- L30:64 `UP017` Use `datetime.UTC` alias
- L44:65 `UP017` Use `datetime.UTC` alias

### `backend/app/models/submission.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L19:64 `UP017` Use `datetime.UTC` alias
- L25:64 `UP017` Use `datetime.UTC` alias

### `backend/app/models/task.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L19:64 `UP017` Use `datetime.UTC` alias

### `backend/app/models/teacher.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L18:64 `UP017` Use `datetime.UTC` alias
- L19:64 `UP017` Use `datetime.UTC` alias
- L19:109 `UP017` Use `datetime.UTC` alias

### `backend/app/models/test.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L15:64 `UP017` Use `datetime.UTC` alias

### `backend/app/routers/__init__.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted

### `backend/app/routers/analytics.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L4:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L4:1 `UP035` `typing.List` is deprecated, use `list` instead
- L4:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L35:25 `UP006` Use `dict` instead of `Dict` for type annotation
- L49:23 `UP045` Use `X | None` for type annotations
- L49:46 `UP045` Use `X | None` for type annotations
- L53:28 `UP017` Use `datetime.UTC` alias
- L57:71 `UP045` Use `X | None` for type annotations
- L69:17 `UP006` Use `list` instead of `List` for type annotation
- L69:22 `UP006` Use `dict` instead of `Dict` for type annotation
- L71:6 `UP006` Use `dict` instead of `Dict` for type annotation
- L175:21 `UP045` Use `X | None` for type annotations
- L342:21 `UP045` Use `X | None` for type annotations
- L506:21 `UP045` Use `X | None` for type annotations
- L520:23 `UP006` Use `dict` instead of `Dict` for type annotation
- L520:28 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L520:45 `UP006` Use `dict` instead of `Dict` for type annotation
**Pyright:**
- L64:22 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "x" of type "ConvertibleToFloat" in function "__new__"
- L198:13 [error] `reportArgumentType` Argument of type "str | Column[str] | None" cannot be assigned to parameter "teacher_uuid" of type "str | None" in function "_get_teacher_flag_threshold"
- L208:23 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "full_name" of type "str" in function "__init__"
- L209:24 [error] `reportArgumentType` Argument of type "Column[str] | Literal['Билгесез']" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L243:58 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L250:34 [error] `reportArgumentType` Argument of type "Column[datetime]" cannot be assigned to parameter "dt" of type "datetime | None" in function "_format_utc_z"
- L253:31 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "submission_id" of type "str" in function "__init__"
- L254:31 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "assignment_id" of type "str" in function "__init__"
- L257:23 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "score" of type "float" in function "__init__"
- L258:27 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "max_score" of type "float" in function "__init__"
- L259:23 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade" of type "int" in function "__init__"
- L264:36 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L296:35 [error] `reportArgumentType` Argument of type "str | None" cannot be assigned to parameter "topic_name_tt" of type "str" in function "__init__"
- L324:19 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "full_name" of type "str" in function "__init__"
- L325:20 [error] `reportArgumentType` Argument of type "Column[str] | Literal['Билгесез']" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L357:64 [error] `reportArgumentType` Argument of type "str | Column[str]" cannot be assigned to parameter "teacher_uuid" of type "str | None" in function "_get_teacher_flag_threshold"
- L371:24 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L380:32 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_id" of type "str" in function "__init__"
- L381:31 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "full_name" of type "str" in function "__init__"
- L401:58 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L412:36 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L442:35 [error] `reportArgumentType` Argument of type "str | None" cannot be assigned to parameter "topic_name_tt" of type "str" in function "__init__"
- L472:28 [error] `reportArgumentType` Argument of type "Column[str] | Unknown" cannot be assigned to parameter "student_id" of type "str" in function "__init__"
- L473:27 [error] `reportArgumentType` Argument of type "Column[str] | str | Unknown" cannot be assigned to parameter "full_name" of type "str" in function "__init__"
- L491:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L522:29 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L551:19 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "title" of type "str" in function "__init__"
- L563:58 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L565:20 [error] `reportArgumentType` Argument of type "Column[int] | Literal[1]" cannot be assigned to parameter "x" of type "ConvertibleToInt" in function "__new__"
- L565:20 [error] `reportArgumentType` Argument of type "Column[int] | Literal[1]" cannot be assigned to parameter "x" of type "ConvertibleToInt" in function "__new__"
- L568:36 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L594:36 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_id" of type "str" in function "__init__"
- L595:38 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_name" of type "str" in function "__init__"
- L620:15 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "title" of type "str" in function "__init__"

### `backend/app/routers/assignments.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L17:15 `UP045` Use `X | None` for type annotations
- L18:13 `UP045` Use `X | None` for type annotations
- L19:15 `UP045` Use `X | None` for type annotations
- L20:21 `UP045` Use `X | None` for type annotations
- L23:5 `I001` Import block is un-sorted or un-formatted
- L98:21 `UP045` Use `X | None` for type annotations
- L113:14 `UP045` Use `X | None` for type annotations
- L119:1 `W293` Blank line contains whitespace
- L145:1 `W293` Blank line contains whitespace
- L156:1 `W293` Blank line contains whitespace
- L162:1 `W293` Blank line contains whitespace
- L181:17 `UP045` Use `X | None` for type annotations
- L182:21 `UP045` Use `X | None` for type annotations
- L234:5 `I001` Import block is un-sorted or un-formatted
**Pyright:**
- L83:55 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L127:34 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L135:61 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Any | ColumnElement[bool] | bool"
- L169:58 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L197:34 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L242:15 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "title" of type "str"
- L245:22 [error] `reportArgumentType` Argument of type "Column[str] | None" cannot be assigned to parameter "student_name" of type "str | None"
- L247:18 [error] `reportArgumentType` Argument of type "Column[str] | Literal['tt']" cannot be assigned to parameter "language" of type "str"

### `backend/app/routers/auth.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L59:43 `UP017` Use `datetime.UTC` alias
**Pyright:**
- L50:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "device_os" for class "TeacherModel"
- L51:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "app_version" for class "TeacherModel"
- L52:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "teacher_name" for class "TeacherModel"
- L53:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "school_name" for class "TeacherModel"
- L54:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "grade_5_min_pct" for class "TeacherModel"
- L55:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "grade_4_min_pct" for class "TeacherModel"
- L56:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "grade_3_min_pct" for class "TeacherModel"
- L58:21 [error] `reportAttributeAccessIssue` Cannot assign to attribute "confidence_flag_threshold" for class "TeacherModel"
- L59:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "updated_at" for class "TeacherModel"
- L66:22 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "teacher_uuid" of type "str" in function "__init__"
- L67:22 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "teacher_name" of type "str" in function "__init__"
- L70:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_5_min_pct" of type "int" in function "__init__"
- L71:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_4_min_pct" of type "int" in function "__init__"
- L72:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_3_min_pct" of type "int" in function "__init__"
- L74:39 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "confidence_flag_threshold" of type "float" in function "__init__"

### `backend/app/routers/classes.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L32:21 `UP045` Use `X | None` for type annotations
- L69:21 `UP045` Use `X | None` for type annotations
- L114:21 `UP045` Use `X | None` for type annotations
- L190:21 `UP045` Use `X | None` for type annotations
- L280:21 `UP045` Use `X | None` for type annotations
- L346:21 `UP045` Use `X | None` for type annotations
- L349:5 `I001` Import block is un-sorted or un-formatted
**Pyright:**
- L89:18 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_id" of type "str" in function "__init__"
- L90:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L93:28 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_id" of type "str" in function "__init__"
- L94:27 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "last_name" of type "str" in function "__init__"
- L95:28 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "first_name" of type "str" in function "__init__"
- L96:29 [error] `reportArgumentType` Argument of type "Column[str] | Literal['']" cannot be assigned to parameter "middle_name" of type "str | None" in function "__init__"
- L97:27 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "full_name" of type "str" in function "__init__"
- L98:28 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "short_name" of type "str" in function "__init__"
- L234:20 [error] `reportAttributeAccessIssue` Cannot assign to attribute "due_date" for class "ClassAssignmentModel"
- L236:20 [error] `reportAttributeAccessIssue` Cannot assign to attribute "status" for class "ClassAssignmentModel"
- L254:74 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L258:12 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "id" of type "str" in function "__init__"
- L261:26 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "assignment_title" of type "str" in function "__init__"
- L262:24 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "total_variants" of type "int" in function "__init__"
- L263:55 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L264:49 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L265:16 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "status" of type "str" in function "__init__"
- L311:78 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L316:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "id" of type "str" in function "__init__"
- L318:31 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "assignment_id" of type "str" in function "__init__"
- L319:34 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "assignment_title" of type "str" in function "__init__"
- L320:32 [error] `reportArgumentType` Argument of type "Column[int] | Literal[1]" cannot be assigned to parameter "total_variants" of type "int" in function "__init__"
- L321:59 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L322:53 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L323:24 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "status" of type "str" in function "__init__"
- L333:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_name" of type "str" in function "__init__"
- L371:34 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L382:15 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "title" of type "str"
- L384:18 [error] `reportArgumentType` Argument of type "list[dict[str, Column[str]]]" cannot be assigned to parameter "students" of type "List[Dict[str, str]]"
- L385:18 [error] `reportArgumentType` Argument of type "Column[str] | Literal['tt']" cannot be assigned to parameter "language" of type "str"

### `backend/app/routers/constructor.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L5:8 `F401` `re` imported but unused
- L8:1 `UP035` `typing.List` is deprecated, use `list` instead
- L47:15 `UP045` Use `X | None` for type annotations
- L51:38 `UP006` Use `list` instead of `List` for type annotation
- L53:12 `UP045` Use `X | None` for type annotations
- L54:15 `UP045` Use `X | None` for type annotations
- L55:16 `UP045` Use `X | None` for type annotations
- L56:18 `UP045` Use `X | None` for type annotations
- L57:16 `UP045` Use `X | None` for type annotations
- L58:12 `UP045` Use `X | None` for type annotations
- L93:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L102:1 `W293` Blank line contains whitespace
- L128:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L152:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L154:16 `UP006` Use `list` instead of `List` for type annotation
- L170:1 `W293` Blank line contains whitespace
- L211:1 `W293` Blank line contains whitespace
- L216:1 `W293` Blank line contains whitespace
- L232:1 `W293` Blank line contains whitespace
- L250:1 `W293` Blank line contains whitespace
- L275:1 `W293` Blank line contains whitespace
- L290:1 `W293` Blank line contains whitespace
- L328:44 `UP006` Use `list` instead of `List` for type annotation
- L330:15 `UP045` Use `X | None` for type annotations
- L339:1 `W293` Blank line contains whitespace
- L382:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L407:18 `UP045` Use `X | None` for type annotations
- L438:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L450:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L452:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L479:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L492:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L504:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L506:9 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
**Pyright:**
- L225:42 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool] | bool"
- L225:43 [error] `reportArgumentType` Argument of type "str" cannot be assigned to parameter "key" of type "Column[str]" in function "__getitem__"
- L253:25 [error] `reportArgumentType` Argument of type "str" cannot be assigned to parameter "key" of type "Column[str]" in function "__getitem__"
- L262:60 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "word" of type "str" in function "build_expected_cells"
- L262:83 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "cell_count" of type "int | None" in function "build_expected_cells"
- L343:12 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[str]"
- L345:32 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L354:25 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "test_id" of type "str" in function "__init__"
- L355:26 [error] `reportArgumentType` Argument of type "Column[str] | Literal['tt']" cannot be assigned to parameter "language" of type "str" in function "__init__"
- L356:23 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "title" of type "str" in function "__init__"
- L357:29 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_level" of type "int" in function "__init__"

### `backend/app/routers/model.py`
**Ruff:**
- L6:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L6:1 `UP035` `typing.List` is deprecated, use `list` instead
- L18:20 `UP006` Use `list` instead of `List` for type annotation
- L21:30 `UP006` Use `dict` instead of `Dict` for type annotation
- L22:26 `UP015` Unnecessary mode argument
- L27:25 `UP006` Use `list` instead of `List` for type annotation
- L31:23 `UP006` Use `list` instead of `List` for type annotation
- L38:24 `UP006` Use `list` instead of `List` for type annotation
- L39:26 `UP006` Use `list` instead of `List` for type annotation
- L45:23 `UP006` Use `list` instead of `List` for type annotation
- L62:23 `UP006` Use `list` instead of `List` for type annotation
- L63:25 `UP006` Use `dict` instead of `Dict` for type annotation
- L63:35 `UP006` Use `list` instead of `List` for type annotation
- L64:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L64:31 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/routers/reports.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L4:1 `UP035` `typing.List` is deprecated, use `list` instead
- L46:14 `UP006` Use `list` instead of `List` for type annotation
- L47:11 `UP006` Use `list` instead of `List` for type annotation
- L47:16 `UP006` Use `list` instead of `List` for type annotation
- L141:21 `UP045` Use `X | None` for type annotations
**Pyright:**
- L52:8 [error] `reportOptionalMemberAccess` "title" is not a known attribute of "None"
- L58:8 [error] `reportOptionalMemberAccess` "merge_cells" is not a known attribute of "None"
- L59:5 [error] `reportOptionalSubscript` Object of type "None" is not subscriptable
- L60:5 [error] `reportOptionalSubscript` Object of type "None" is not subscriptable
- L61:5 [error] `reportOptionalSubscript` Object of type "None" is not subscriptable
- L62:8 [error] `reportOptionalMemberAccess` "row_dimensions" is not a known attribute of "None"
- L64:5 [error] `reportOptionalSubscript` Object of type "None" is not subscriptable
- L67:5 [error] `reportOptionalSubscript` Object of type "None" is not subscriptable
- L79:8 [error] `reportOptionalMemberAccess` "row_dimensions" is not a known attribute of "None"
- L81:19 [error] `reportOptionalMemberAccess` "cell" is not a known attribute of "None"
- L92:12 [error] `reportOptionalMemberAccess` "row_dimensions" is not a known attribute of "None"
- L97:23 [error] `reportOptionalMemberAccess` "cell" is not a known attribute of "None"
- L118:19 [error] `reportOptionalMemberAccess` "columns" is not a known attribute of "None"
- L120:40 [error] `reportArgumentType` Argument of type "int | None" cannot be assigned to parameter "col_idx" of type "int" in function "get_column_letter"
- L123:43 [error] `reportOptionalOperand` Operator ">" not supported for "None"
- L125:12 [error] `reportOptionalMemberAccess` "column_dimensions" is not a known attribute of "None"
- L184:63 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[datetime]"
- L188:13 [error] `reportCallIssue` No overloads for "round" match the provided arguments
- L188:19 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "number" of type "_SupportsRound2[_T@round]" in function "round"
- L189:13 [error] `reportCallIssue` No overloads for "round" match the provided arguments
- L189:19 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "number" of type "_SupportsRound2[_T(1)@round]" in function "round"
- L220:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "class_name" of type "str"
- L221:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "test_title" of type "str"

### `backend/app/routers/submissions.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L5:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L5:1 `UP035` `typing.List` is deprecated, use `list` instead
- L5:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L44:30 `UP045` Use `X | None` for type annotations
- L46:29 `UP017` Use `datetime.UTC` alias
- L48:30 `UP017` Use `datetime.UTC` alias
- L100:21 `UP045` Use `X | None` for type annotations
- L101:6 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L101:12 `UP006` Use `dict` instead of `Dict` for type annotation
- L101:22 `UP006` Use `dict` instead of `Dict` for type annotation
- L101:39 `UP006` Use `dict` instead of `Dict` for type annotation
- L119:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L119:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L161:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L161:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L164:6 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L229:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L229:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L230:18 `UP006` Use `dict` instead of `Dict` for type annotation
- L233:20 `UP045` Use `X | None` for type annotations
- L233:29 `UP006` Use `dict` instead of `Dict` for type annotation
- L234:23 `UP045` Use `X | None` for type annotations
- L234:32 `UP006` Use `dict` instead of `Dict` for type annotation
- L234:37 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L235:6 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L251:14 `UP045` Use `X | None` for type annotations
- L329:21 `UP045` Use `X | None` for type annotations
- L338:20 `UP006` Use `dict` instead of `Dict` for type annotation
- L339:23 `UP006` Use `dict` instead of `Dict` for type annotation
- L339:28 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L378:21 `UP045` Use `X | None` for type annotations
- L402:20 `UP006` Use `list` instead of `List` for type annotation
- L406:15 `UP045` Use `X | None` for type annotations
- L407:20 `UP045` Use `X | None` for type annotations
- L408:17 `UP045` Use `X | None` for type annotations
- L409:21 `UP045` Use `X | None` for type annotations
- L442:16 `UP045` Use `X | None` for type annotations
- L443:20 `UP045` Use `X | None` for type annotations
- L444:14 `UP045` Use `X | None` for type annotations
- L445:17 `UP045` Use `X | None` for type annotations
- L446:15 `UP045` Use `X | None` for type annotations
- L447:27 `UP045` Use `X | None` for type annotations
- L449:21 `UP045` Use `X | None` for type annotations
- L489:20 `UP045` Use `X | None` for type annotations
- L490:14 `UP045` Use `X | None` for type annotations
- L491:17 `UP045` Use `X | None` for type annotations
- L492:15 `UP045` Use `X | None` for type annotations
- L493:27 `UP045` Use `X | None` for type annotations
- L495:21 `UP045` Use `X | None` for type annotations
- L523:21 `UP045` Use `X | None` for type annotations
**Pyright:**
- L54:32 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L83:32 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "client_submission_uuid" of type "str | None" in function "__init__"
- L84:20 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_id" of type "str" in function "__init__"
- L85:22 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "student_name" of type "str" in function "__init__"
- L86:17 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "variant" of type "int" in function "__init__"
- L87:20 [error] `reportArgumentType` Argument of type "Column[datetime]" cannot be assigned to parameter "checked_at" of type "datetime | None" in function "__init__"
- L88:23 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "overall_score" of type "float" in function "__init__"
- L89:19 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "max_score" of type "float" in function "__init__"
- L90:21 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "final_grade" of type "int" in function "__init__"
- L91:32 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "teacher_reviewed_flags" of type "int" in function "__init__"
- L112:34 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L144:8 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "str | Column[str]"
- L150:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_5_min_pct" of type "int" in function "__init__"
- L151:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_4_min_pct" of type "int" in function "__init__"
- L152:33 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_3_min_pct" of type "int" in function "__init__"
- L156:12 [error] `reportReturnType` Type "tuple[Dict[int, Dict[str, Any]], dict[Column[str], StudentModel], GradingScale, Any | Column[str] | Literal['tt']]" is not assignable to return type "Tuple[Dict[int, Dict[str, Any]], Dict[str, StudentModel], GradingScale, str]"
- L284:21 [error] `reportAttributeAccessIssue` Cannot assign to attribute "client_submission_uuid" for class "SubmissionModel"
- L286:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "variant" for class "SubmissionModel"
- L287:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "checked_at" for class "SubmissionModel"
- L288:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "overall_score" for class "SubmissionModel"
- L289:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "max_score" for class "SubmissionModel"
- L290:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "final_grade" for class "SubmissionModel"
- L291:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "teacher_reviewed_flags" for class "SubmissionModel"
- L292:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "questions_results_json" for class "SubmissionModel"
- L313:8 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "Column[str] | Literal[False]"
- L314:9 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "key" of type "str" in function "__setitem__"
- L397:71 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "submission_id" of type "str" in function "__init__"

### `backend/app/schemas/__init__.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted

### `backend/app/schemas/analytics.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L16:24 `UP006` Use `list` instead of `List` for type annotation
- L22:11 `UP045` Use `X | None` for type annotations
- L28:18 `UP045` Use `X | None` for type annotations
- L34:25 `UP006` Use `list` instead of `List` for type annotation
- L43:25 `UP006` Use `dict` instead of `Dict` for type annotation
- L44:27 `UP006` Use `list` instead of `List` for type annotation
- L45:26 `UP006` Use `list` instead of `List` for type annotation
- L46:14 `UP006` Use `list` instead of `List` for type annotation
- L47:30 `UP045` Use `X | None` for type annotations
- L49:26 `UP045` Use `X | None` for type annotations
- L67:30 `UP045` Use `X | None` for type annotations
- L75:38 `UP045` Use `X | None` for type annotations
- L76:25 `UP006` Use `dict` instead of `Dict` for type annotation
- L77:25 `UP006` Use `list` instead of `List` for type annotation
- L78:40 `UP006` Use `list` instead of `List` for type annotation
- L79:33 `UP006` Use `list` instead of `List` for type annotation
- L80:45 `UP006` Use `list` instead of `List` for type annotation
- L94:24 `UP006` Use `list` instead of `List` for type annotation
- L101:26 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/schemas/auth.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L26:32 `UP045` Use `X | None` for type annotations

### `backend/app/schemas/classes.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L12:14 `UP006` Use `list` instead of `List` for type annotation
- L18:18 `UP045` Use `X | None` for type annotations
- L25:15 `UP006` Use `list` instead of `List` for type annotation
- L36:15 `UP006` Use `list` instead of `List` for type annotation
- L41:15 `UP045` Use `X | None` for type annotations
- L51:18 `UP045` Use `X | None` for type annotations
- L52:15 `UP045` Use `X | None` for type annotations
- L63:18 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/schemas/submission.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L22:23 `UP045` Use `X | None` for type annotations
- L41:12 `UP006` Use `list` instead of `List` for type annotation
- L45:29 `UP045` Use `X | None` for type annotations
- L49:17 `UP045` Use `X | None` for type annotations
- L54:24 `UP006` Use `list` instead of `List` for type annotation
- L65:16 `UP045` Use `X | None` for type annotations
- L66:18 `UP006` Use `list` instead of `List` for type annotation
- L96:11 `UP006` Use `list` instead of `List` for type annotation
- L97:11 `UP006` Use `list` instead of `List` for type annotation
- L104:13 `UP045` Use `X | None` for type annotations
- L105:16 `UP045` Use `X | None` for type annotations
- L106:22 `UP045` Use `X | None` for type annotations
- L107:17 `UP045` Use `X | None` for type annotations
- L108:20 `UP045` Use `X | None` for type annotations
- L109:12 `UP006` Use `list` instead of `List` for type annotation
- L122:20 `UP045` Use `X | None` for type annotations
- L123:14 `UP045` Use `X | None` for type annotations
- L124:11 `UP045` Use `X | None` for type annotations
- L125:18 `UP045` Use `X | None` for type annotations
- L126:22 `UP045` Use `X | None` for type annotations
- L127:17 `UP045` Use `X | None` for type annotations
- L133:20 `UP045` Use `X | None` for type annotations
- L134:14 `UP045` Use `X | None` for type annotations
- L135:17 `UP045` Use `X | None` for type annotations
- L136:15 `UP045` Use `X | None` for type annotations
- L137:27 `UP045` Use `X | None` for type annotations
- L149:18 `UP045` Use `X | None` for type annotations
- L150:20 `UP045` Use `X | None` for type annotations
- L152:17 `UP045` Use `X | None` for type annotations
- L153:15 `UP045` Use `X | None` for type annotations
- L155:25 `UP006` Use `list` instead of `List` for type annotation
- L156:16 `UP006` Use `list` instead of `List` for type annotation
- L160:27 `UP045` Use `X | None` for type annotations
- L161:20 `UP045` Use `X | None` for type annotations
- L162:16 `UP045` Use `X | None` for type annotations
- L163:23 `UP045` Use `X | None` for type annotations
- L164:18 `UP045` Use `X | None` for type annotations
- L166:24 `UP006` Use `list` instead of `List` for type annotation
- L167:23 `UP045` Use `X | None` for type annotations
- L168:26 `UP045` Use `X | None` for type annotations

### `backend/app/schemas/task.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L11:16 `UP045` Use `X | None` for type annotations
- L30:16 `UP045` Use `X | None` for type annotations
- L46:15 `UP045` Use `X | None` for type annotations
- L48:11 `UP045` Use `X | None` for type annotations
- L49:18 `UP045` Use `X | None` for type annotations
- L50:19 `UP045` Use `X | None` for type annotations
- L50:28 `UP006` Use `list` instead of `List` for type annotation
- L51:16 `UP045` Use `X | None` for type annotations
- L57:11 `UP045` Use `X | None` for type annotations
- L59:12 `UP006` Use `list` instead of `List` for type annotation
- L78:12 `UP006` Use `list` instead of `List` for type annotation
- L85:18 `UP045` Use `X | None` for type annotations
- L91:25 `UP045` Use `X | None` for type annotations
- L93:16 `UP045` Use `X | None` for type annotations
- L94:11 `UP045` Use `X | None` for type annotations
- L95:12 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/schemas/test.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L1:36 `F401` `typing.Dict` imported but unused
- L1:42 `F401` `typing.Any` imported but unused
- L13:17 `UP045` Use `X | None` for type annotations
- L13:26 `UP006` Use `list` instead of `List` for type annotation
- L15:11 `UP045` Use `X | None` for type annotations
- L31:23 `UP006` Use `list` instead of `List` for type annotation
- L48:21 `UP006` Use `list` instead of `List` for type annotation
- L54:16 `UP006` Use `list` instead of `List` for type annotation
- L62:15 `UP006` Use `list` instead of `List` for type annotation

## Task 2: backend-generators
- **Ruff lint findings:** 386 across 23 files
- **Pyright diagnostics:** 4 across 1 files

### `backend/app/generators/antonyms.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L23:15 `UP045` Use `X | None` for type annotations
- L24:16 `UP045` Use `X | None` for type annotations
- L24:25 `UP006` Use `list` instead of `List` for type annotation
- L24:30 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L31:1 `W293` Blank line contains whitespace
- L35:1 `W293` Blank line contains whitespace
- L58:24 `UP045` Use `X | None` for type annotations
- L63:1 `W293` Blank line contains whitespace
- L66:1 `W293` Blank line contains whitespace

### `backend/app/generators/base.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L3:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L3:1 `UP035` `typing.List` is deprecated, use `list` instead
- L16:15 `UP006` Use `dict` instead of `Dict` for type annotation
- L17:21 `UP006` Use `list` instead of `List` for type annotation
- L17:26 `UP006` Use `dict` instead of `Dict` for type annotation
- L58:30 `UP045` Use `X | None` for type annotations
- L62:48 `UP045` Use `X | None` for type annotations
- L62:88 `UP006` Use `list` instead of `List` for type annotation
- L65:17 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/case_inflection.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L8:5 `F401` `app.generators.phonetics.PhoneticsError` imported but unused
- L28:15 `UP045` Use `X | None` for type annotations
- L29:20 `UP045` Use `X | None` for type annotations
- L30:16 `UP045` Use `X | None` for type annotations
- L30:25 `UP006` Use `list` instead of `List` for type annotation
- L36:1 `W293` Blank line contains whitespace
- L45:1 `W293` Blank line contains whitespace
- L49:1 `W293` Blank line contains whitespace
- L72:15 `UP045` Use `X | None` for type annotations
- L73:20 `UP045` Use `X | None` for type annotations
- L74:16 `UP045` Use `X | None` for type annotations
- L74:25 `UP006` Use `list` instead of `List` for type annotation
- L77:10 `UP006` Use `list` instead of `List` for type annotation
- L88:1 `W293` Blank line contains whitespace
- L89:17 `UP006` Use `list` instead of `List` for type annotation
- L101:1 `W293` Blank line contains whitespace
- L109:24 `UP045` Use `X | None` for type annotations
- L115:1 `W293` Blank line contains whitespace
- L119:1 `W293` Blank line contains whitespace

### `backend/app/generators/checker.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L3:33 `F401` `pydantic.Field` imported but unused
- L29:26 `UP045` Use `X | None` for type annotations
- L49:23 `UP045` Use `X | None` for type annotations
- L58:12 `UP006` Use `list` instead of `List` for type annotation
- L71:24 `UP006` Use `list` instead of `List` for type annotation
- L79:20 `UP006` Use `list` instead of `List` for type annotation
- L79:25 `UP006` Use `dict` instead of `Dict` for type annotation
- L97:19 `UP006` Use `list` instead of `List` for type annotation
- L99:18 `UP006` Use `dict` instead of `Dict` for type annotation
- L99:28 `UP006` Use `dict` instead of `Dict` for type annotation
- L109:20 `UP006` Use `list` instead of `List` for type annotation
- L192:16 `UP006` Use `list` instead of `List` for type annotation
- L192:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L193:18 `UP006` Use `list` instead of `List` for type annotation
- L193:23 `UP006` Use `dict` instead of `Dict` for type annotation
- L194:20 `UP045` Use `X | None` for type annotations
- L204:16 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/lexicon.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L1:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L6:13 `UP006` Use `list` instead of `List` for type annotation
- L12:1 `W293` Blank line contains whitespace
- L18:1 `W293` Blank line contains whitespace
- L22:1 `W293` Blank line contains whitespace
- L28:1 `W293` Blank line contains whitespace
- L32:1 `W293` Blank line contains whitespace
- L35:1 `W293` Blank line contains whitespace
- L40:15 `UP006` Use `list` instead of `List` for type annotation
- L47:1 `W293` Blank line contains whitespace
- L54:16 `UP006` Use `list` instead of `List` for type annotation
- L54:21 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L87:20 `UP006` Use `list` instead of `List` for type annotation
- L87:25 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L144:13 `UP006` Use `list` instead of `List` for type annotation
- L150:18 `UP006` Use `list` instead of `List` for type annotation
- L156:16 `UP006` Use `list` instead of `List` for type annotation
- L161:16 `UP006` Use `list` instead of `List` for type annotation
- L166:19 `UP006` Use `list` instead of `List` for type annotation
- L171:22 `UP006` Use `list` instead of `List` for type annotation
- L176:16 `UP006` Use `list` instead of `List` for type annotation
- L176:21 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L199:17 `UP006` Use `list` instead of `List` for type annotation
- L199:22 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L214:19 `UP006` Use `list` instead of `List` for type annotation
- L214:24 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L214:30 `UP006` Use `list` instead of `List` for type annotation
- L229:21 `UP006` Use `list` instead of `List` for type annotation
- L229:26 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L248:21 `UP006` Use `list` instead of `List` for type annotation
- L248:26 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L267:22 `UP006` Use `list` instead of `List` for type annotation
- L267:27 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L267:38 `UP006` Use `list` instead of `List` for type annotation
- L278:18 `UP006` Use `list` instead of `List` for type annotation
- L278:23 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L291:18 `UP006` Use `list` instead of `List` for type annotation
- L291:23 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L291:29 `UP006` Use `list` instead of `List` for type annotation
- L318:18 `UP006` Use `list` instead of `List` for type annotation
- L318:23 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L318:29 `UP006` Use `list` instead of `List` for type annotation
- L325:26 `UP006` Use `list` instead of `List` for type annotation
- L325:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L346:18 `UP006` Use `list` instead of `List` for type annotation
- L346:23 `UP006` Use `dict` instead of `Dict` for type annotation

### `backend/app/generators/lexicon_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L26:15 `UP045` Use `X | None` for type annotations
- L79:15 `UP045` Use `X | None` for type annotations
- L132:15 `UP045` Use `X | None` for type annotations
- L155:36 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/morphology.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L27:32 `UP006` Use `list` instead of `List` for type annotation
- L27:37 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L31:9 `SIM118` Use `key in dict` instead of `key in dict.keys()`
- L51:15 `UP045` Use `X | None` for type annotations
- L52:17 `UP045` Use `X | None` for type annotations
- L53:16 `UP045` Use `X | None` for type annotations
- L53:25 `UP006` Use `list` instead of `List` for type annotation
- L87:15 `UP045` Use `X | None` for type annotations
- L88:17 `UP045` Use `X | None` for type annotations
- L89:16 `UP045` Use `X | None` for type annotations
- L89:25 `UP006` Use `list` instead of `List` for type annotation
- L92:10 `UP006` Use `list` instead of `List` for type annotation
- L98:17 `UP006` Use `list` instead of `List` for type annotation
- L140:15 `UP045` Use `X | None` for type annotations
- L141:17 `UP045` Use `X | None` for type annotations
- L142:20 `UP045` Use `X | None` for type annotations
- L143:16 `UP045` Use `X | None` for type annotations
- L143:25 `UP006` Use `list` instead of `List` for type annotation
- L191:15 `UP045` Use `X | None` for type annotations
- L192:17 `UP045` Use `X | None` for type annotations
- L193:20 `UP045` Use `X | None` for type annotations
- L194:16 `UP045` Use `X | None` for type annotations
- L194:25 `UP006` Use `list` instead of `List` for type annotation
- L197:10 `UP006` Use `list` instead of `List` for type annotation
- L210:21 `UP006` Use `list` instead of `List` for type annotation
- L272:15 `UP045` Use `X | None` for type annotations
- L273:16 `UP045` Use `X | None` for type annotations
- L273:25 `UP006` Use `list` instead of `List` for type annotation
- L328:15 `UP045` Use `X | None` for type annotations
- L329:16 `UP045` Use `X | None` for type annotations
- L329:25 `UP006` Use `list` instead of `List` for type annotation
- L384:15 `UP045` Use `X | None` for type annotations
- L385:16 `UP045` Use `X | None` for type annotations
- L385:25 `UP006` Use `list` instead of `List` for type annotation
- L440:15 `UP045` Use `X | None` for type annotations
- L441:16 `UP045` Use `X | None` for type annotations
- L441:25 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/pdf_blank.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L7:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L7:1 `UP035` `typing.List` is deprecated, use `list` instead
- L16:1 `E402` Module level import not at top of file
- L16:1 `I001` Import block is un-sorted or un-formatted
- L18:1 `E402` Module level import not at top of file
- L18:1 `I001` Import block is un-sorted or un-formatted
- L19:1 `E402` Module level import not at top of file
- L20:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L22:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L54:20 `UP006` Use `dict` instead of `Dict` for type annotation
- L58:30 `UP006` Use `dict` instead of `Dict` for type annotation
- L60:26 `UP015` Unnecessary mode argument
- L90:16 `UP006` Use `list` instead of `List` for type annotation
- L90:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L91:19 `UP045` Use `X | None` for type annotations
- L92:17 `UP045` Use `X | None` for type annotations
- L133:14 `UP006` Use `dict` instead of `Dict` for type annotation
- L230:55 `UP006` Use `list` instead of `List` for type annotation
- L231:22 `UP006` Use `list` instead of `List` for type annotation
- L256:9 `SIM108` Use ternary operator `q_full_text = q_prefix + lines[0] + "\n   " + "\n   ".join(lines[1:]) if len(lines) > 1 else q_prefix + lines[0]` instead of `if`-`else`-block
- L305:16 `UP006` Use `list` instead of `List` for type annotation
- L305:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L306:19 `UP045` Use `X | None` for type annotations
- L307:17 `UP045` Use `X | None` for type annotations
- L340:16 `UP006` Use `list` instead of `List` for type annotation
- L340:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L341:19 `UP045` Use `X | None` for type annotations
- L342:17 `UP045` Use `X | None` for type annotations
- L374:16 `UP006` Use `list` instead of `List` for type annotation
- L374:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L375:19 `UP045` Use `X | None` for type annotations
- L376:17 `UP045` Use `X | None` for type annotations
- L403:15 `UP006` Use `list` instead of `List` for type annotation
- L403:20 `UP006` Use `dict` instead of `Dict` for type annotation
- L404:15 `UP006` Use `list` instead of `List` for type annotation
- L404:20 `UP006` Use `dict` instead of `Dict` for type annotation
**Pyright:**
- L75:33 [error] `reportAttributeAccessIssue` "constants" is not a known attribute of module "qrcode"
- L82:25 [error] `reportAttributeAccessIssue` Cannot access attribute "convert" for class "PyPNGImage"
- L317:10 [error] `reportCallIssue` No overloads for "add_axes" match the provided arguments
- L317:23 [error] `reportArgumentType` Argument of type "list[int]" cannot be assigned to parameter "rect" of type "tuple[float, float, float, float]" in function "add_axes"

### `backend/app/generators/phonetics.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L5:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L5:1 `UP035` `typing.List` is deprecated, use `list` instead
- L5:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L9:27 `UP015` Unnecessary mode argument
- L114:9 `SIM103` Return the condition directly
- L120:9 `SIM103` Return the negated condition directly
- L126:9 `SIM103` Return the condition `not any(c in BACK_VOWELS for c in earlier_vowels)` directly
- L137:1 `W293` Blank line contains whitespace
- L158:1 `W293` Blank line contains whitespace
- L163:1 `W293` Blank line contains whitespace
- L166:1 `W293` Blank line contains whitespace
- L171:1 `W293` Blank line contains whitespace
- L178:1 `W293` Blank line contains whitespace
- L214:49 `UP045` Use `X | None` for type annotations
- L214:74 `UP006` Use `list` instead of `List` for type annotation
- L214:79 `UP006` Use `dict` instead of `Dict` for type annotation
- L222:1 `W293` Blank line contains whitespace
- L257:78 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L272:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L280:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L290:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L300:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L322:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L330:9 `SIM116` Use a dictionary instead of consecutive `if` statements
- L338:9 `SIM116` Use a dictionary instead of consecutive `if` statements

### `backend/app/generators/phonetics_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:30 `F401` `typing.List` imported but unused
- L2:36 `F401` `typing.Dict` imported but unused
- L25:15 `UP045` Use `X | None` for type annotations
- L75:15 `UP045` Use `X | None` for type annotations

### `backend/app/generators/plural_affixes.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L28:15 `UP045` Use `X | None` for type annotations
- L29:16 `UP045` Use `X | None` for type annotations
- L29:25 `UP006` Use `list` instead of `List` for type annotation
- L36:1 `W293` Blank line contains whitespace
- L40:1 `W293` Blank line contains whitespace
- L64:24 `UP045` Use `X | None` for type annotations
- L71:1 `W293` Blank line contains whitespace

### `backend/app/generators/reading_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L3:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L3:1 `UP035` `typing.List` is deprecated, use `list` instead
- L3:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L3:36 `F401` `typing.Dict` imported but unused
- L13:31 `UP006` Use `list` instead of `List` for type annotation
- L13:85 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L13:91 `UP006` Use `list` instead of `List` for type annotation
- L39:15 `UP045` Use `X | None` for type annotations
- L63:64 `UP006` Use `list` instead of `List` for type annotation
- L92:15 `UP045` Use `X | None` for type annotations
- L116:64 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/registry.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L3:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L3:1 `UP035` `typing.List` is deprecated, use `list` instead
- L61:27 `UP006` Use `dict` instead of `Dict` for type annotation
- L115:55 `UP045` Use `X | None` for type annotations
- L125:46 `UP045` Use `X | None` for type annotations
- L125:71 `UP006` Use `list` instead of `List` for type annotation
- L125:76 `UP006` Use `dict` instead of `Dict` for type annotation
- L142:15 `UP045` Use `X | None` for type annotations
- L143:19 `UP045` Use `X | None` for type annotations
- L155:15 `UP045` Use `X | None` for type annotations
- L156:21 `UP045` Use `X | None` for type annotations
- L156:30 `UP006` Use `list` instead of `List` for type annotation
- L160:10 `UP006` Use `dict` instead of `Dict` for type annotation
- L181:1 `W293` Blank line contains whitespace
- L182:24 `UP006` Use `list` instead of `List` for type annotation
- L182:29 `UP006` Use `dict` instead of `Dict` for type annotation
- L202:24 `UP006` Use `list` instead of `List` for type annotation
- L202:29 `UP006` Use `dict` instead of `Dict` for type annotation
- L218:1 `W293` Blank line contains whitespace
- L229:1 `W293` Blank line contains whitespace

### `backend/app/generators/russian/__init__.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted

### `backend/app/generators/russian/lexicon.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L1:1 `UP035` `typing.List` is deprecated, use `list` instead
- L1:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L10:30 `UP006` Use `list` instead of `List` for type annotation
- L20:25 `UP006` Use `list` instead of `List` for type annotation
- L20:30 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L56:25 `UP006` Use `list` instead of `List` for type annotation
- L56:30 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L92:34 `UP006` Use `list` instead of `List` for type annotation
- L92:39 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L116:23 `UP006` Use `list` instead of `List` for type annotation
- L116:28 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L150:25 `UP006` Use `list` instead of `List` for type annotation
- L150:30 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L202:20 `UP006` Use `list` instead of `List` for type annotation
- L202:25 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L212:20 `UP006` Use `list` instead of `List` for type annotation
- L212:25 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L246:24 `UP006` Use `list` instead of `List` for type annotation
- L246:29 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L256:17 `UP006` Use `dict` instead of `Dict` for type annotation
- L265:18 `UP006` Use `list` instead of `List` for type annotation
- L265:23 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L299:19 `UP006` Use `list` instead of `List` for type annotation
- L299:24 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L335:18 `UP006` Use `list` instead of `List` for type annotation
- L335:23 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L335:39 `UP006` Use `list` instead of `List` for type annotation
- L359:22 `UP006` Use `list` instead of `List` for type annotation
- L367:21 `UP006` Use `dict` instead of `Dict` for type annotation
- L367:31 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/russian/lexicon_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L31:15 `UP045` Use `X | None` for type annotations
- L95:15 `UP045` Use `X | None` for type annotations
- L123:18 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/russian/morphology_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L37:15 `UP045` Use `X | None` for type annotations
- L96:15 `UP045` Use `X | None` for type annotations
- L160:15 `UP045` Use `X | None` for type annotations
- L219:15 `UP045` Use `X | None` for type annotations
- L221:20 `UP045` Use `X | None` for type annotations

### `backend/app/generators/russian/orthography_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L38:15 `UP045` Use `X | None` for type annotations
- L40:16 `UP045` Use `X | None` for type annotations
- L40:25 `UP006` Use `list` instead of `List` for type annotation
- L106:15 `UP045` Use `X | None` for type annotations
- L173:15 `UP045` Use `X | None` for type annotations
- L240:15 `UP045` Use `X | None` for type annotations
- L306:15 `UP045` Use `X | None` for type annotations
- L365:15 `UP045` Use `X | None` for type annotations

### `backend/app/generators/russian/phonetics.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L32:46 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L54:45 `UP006` Use `dict` instead of `Dict` for type annotation

### `backend/app/generators/russian/phonetics_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L31:15 `UP045` Use `X | None` for type annotations
- L93:18 `UP006` Use `list` instead of `List` for type annotation
- L138:15 `UP045` Use `X | None` for type annotations
- L171:38 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/syntax_tasks.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L29:15 `UP045` Use `X | None` for type annotations
- L57:53 `UP006` Use `list` instead of `List` for type annotation
- L86:15 `UP045` Use `X | None` for type annotations
- L137:15 `UP045` Use `X | None` for type annotations
- L166:20 `UP006` Use `list` instead of `List` for type annotation
- L167:23 `UP007` Use `X | Y` for type annotations
- L212:15 `UP045` Use `X | None` for type annotations
- L234:36 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/generators/translation.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L23:15 `UP045` Use `X | None` for type annotations
- L24:16 `UP045` Use `X | None` for type annotations
- L24:25 `UP006` Use `list` instead of `List` for type annotation
- L24:30 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L31:1 `W293` Blank line contains whitespace
- L35:1 `W293` Blank line contains whitespace
- L58:24 `UP045` Use `X | None` for type annotations
- L63:1 `W293` Blank line contains whitespace
- L66:1 `W293` Blank line contains whitespace

### `backend/app/generators/word_formation.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:36 `F401` `typing.Dict` imported but unused
- L32:15 `UP045` Use `X | None` for type annotations
- L33:16 `UP045` Use `X | None` for type annotations
- L33:25 `UP006` Use `list` instead of `List` for type annotation
- L88:15 `UP045` Use `X | None` for type annotations
- L89:16 `UP045` Use `X | None` for type annotations
- L89:25 `UP006` Use `list` instead of `List` for type annotation
- L144:15 `UP045` Use `X | None` for type annotations
- L145:16 `UP045` Use `X | None` for type annotations
- L145:25 `UP006` Use `list` instead of `List` for type annotation

## Task 3: backend-services
- **Ruff lint findings:** 106 across 8 files
- **Pyright diagnostics:** 13 across 2 files

### `backend/app/services/blank_recognition_service.py`
**Ruff:**
- L58:32 `UP045` Use `X | None` for type annotations
- L62:61 `UP045` Use `X | None` for type annotations
- L80:25 `UP045` Use `X | None` for type annotations
- L81:33 `UP045` Use `X | None` for type annotations
- L108:21 `UP045` Use `X | None` for type annotations
- L109:10 `UP045` Use `X | None` for type annotations
- L119:24 `UP045` Use `X | None` for type annotations
- L123:16 `UP045` Use `X | None` for type annotations
- L123:46 `UP045` Use `X | None` for type annotations
- L123:72 `UP045` Use `X | None` for type annotations
- L142:17 `B904` Within an `except` clause, raise exceptions with `raise ... from err` or `raise ... from None` to distinguish them from errors in exception handling
- L206:20 `UP045` Use `X | None` for type annotations
- L207:24 `UP045` Use `X | None` for type annotations
- L208:18 `UP045` Use `X | None` for type annotations
- L209:21 `UP045` Use `X | None` for type annotations
- L210:19 `UP045` Use `X | None` for type annotations
- L211:31 `UP045` Use `X | None` for type annotations
- L213:25 `UP045` Use `X | None` for type annotations
- L304:24 `UP045` Use `X | None` for type annotations
- L305:20 `UP045` Use `X | None` for type annotations
- L306:27 `UP045` Use `X | None` for type annotations
- L307:22 `UP045` Use `X | None` for type annotations
- L309:27 `UP045` Use `X | None` for type annotations
- L310:30 `UP045` Use `X | None` for type annotations
- L350:45 `UP017` Use `datetime.UTC` alias
- L378:72 `UP017` Use `datetime.UTC` alias
**Pyright:**
- L92:37 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_5_min_pct" of type "int" in function "__init__"
- L93:37 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_4_min_pct" of type "int" in function "__init__"
- L94:37 [error] `reportArgumentType` Argument of type "Column[int]" cannot be assigned to parameter "grade_3_min_pct" of type "int" in function "__init__"
- L97:36 [error] `reportArgumentType` Argument of type "Column[Unknown]" cannot be assigned to parameter "x" of type "ConvertibleToFloat" in function "__new__"
- L138:33 [error] `reportArgumentType` Argument of type "Column[str]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L195:28 [error] `reportArgumentType` Argument of type "str" cannot be assigned to parameter "status" of type "CellStatus" in function "__init__"
- L196:38 [error] `reportArgumentType` Argument of type "str | None" cannot be assigned to parameter "teacher_override" of type "TeacherOverride | None" in function "__init__"
- L238:27 [error] `reportOptionalMemberAccess` "strip" is not a known attribute of "None"
- L348:34 [error] `reportArgumentType` Argument of type "str | Column[str]" cannot be assigned to parameter "student_name" of type "str" in function "__init__"
- L365:20 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "str | Column[str] | None"
- L407:22 [error] `reportArgumentType` Argument of type "str | Column[str] | None" cannot be assigned to parameter "class_id" of type "str | None" in function "__init__"
- L408:26 [error] `reportArgumentType` Argument of type "str | Column[str]" cannot be assigned to parameter "student_name" of type "str" in function "__init__"

### `backend/app/services/blank_scanner_bridge.py`
**Ruff:**
- L66:20 `UP045` Use `X | None` for type annotations
- L67:14 `UP045` Use `X | None` for type annotations
- L68:11 `UP045` Use `X | None` for type annotations
- L69:18 `UP045` Use `X | None` for type annotations
- L70:22 `UP045` Use `X | None` for type annotations
- L71:17 `UP045` Use `X | None` for type annotations
- L82:17 `UP045` Use `X | None` for type annotations
- L101:43 `UP045` Use `X | None` for type annotations
- L148:30 `UP045` Use `X | None` for type annotations
- L157:38 `UP045` Use `X | None` for type annotations
- L162:20 `UP045` Use `X | None` for type annotations
- L163:14 `UP045` Use `X | None` for type annotations
- L164:11 `UP045` Use `X | None` for type annotations
- L165:18 `UP045` Use `X | None` for type annotations
- L166:22 `UP045` Use `X | None` for type annotations
- L167:17 `UP045` Use `X | None` for type annotations
- L196:60 `UP045` Use `X | None` for type annotations
- L196:85 `UP045` Use `X | None` for type annotations
- L244:21 `UP045` Use `X | None` for type annotations
- L245:20 `UP045` Use `X | None` for type annotations
- L246:27 `UP045` Use `X | None` for type annotations
- L312:18 `UP045` Use `X | None` for type annotations
**Pyright:**
- L136:20 [warning] `reportMissingImports` Import "tatar_ocr_native" could not be resolved

### `backend/app/services/task_extractor/__init__.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted

### `backend/app/services/task_extractor/base.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L2:42 `F401` `typing.Any` imported but unused
- L6:16 `UP045` Use `X | None` for type annotations
- L9:17 `UP045` Use `X | None` for type annotations
- L10:18 `UP045` Use `X | None` for type annotations
- L11:16 `UP045` Use `X | None` for type annotations
- L12:20 `UP045` Use `X | None` for type annotations
- L16:25 `UP045` Use `X | None` for type annotations
- L17:16 `UP045` Use `X | None` for type annotations
- L18:16 `UP045` Use `X | None` for type annotations
- L19:22 `UP045` Use `X | None` for type annotations
- L20:17 `UP045` Use `X | None` for type annotations
- L21:18 `UP045` Use `X | None` for type annotations
- L22:16 `UP045` Use `X | None` for type annotations
- L23:20 `UP045` Use `X | None` for type annotations
- L24:12 `UP006` Use `list` instead of `List` for type annotation
- L44:26 `UP006` Use `list` instead of `List` for type annotation
- L44:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L45:21 `UP045` Use `X | None` for type annotations

### `backend/app/services/task_extractor/mock_extractor.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L2:1 `UP035` `typing.List` is deprecated, use `list` instead
- L8:38 `UP045` Use `X | None` for type annotations
- L30:26 `UP006` Use `list` instead of `List` for type annotation
- L30:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L31:21 `UP045` Use `X | None` for type annotations

### `backend/app/services/task_extractor/service.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L4:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L4:1 `UP035` `typing.List` is deprecated, use `list` instead
- L4:36 `F401` `typing.Dict` imported but unused
- L39:21 `UP045` Use `X | None` for type annotations
- L41:13 `UP045` Use `X | None` for type annotations
- L118:22 `UP006` Use `list` instead of `List` for type annotation
- L119:28 `UP006` Use `list` instead of `List` for type annotation
- L222:42 `UP045` Use `X | None` for type annotations

### `backend/app/services/task_extractor/yandex_gpt.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L4:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L4:1 `UP035` `typing.List` is deprecated, use `list` instead
- L142:18 `UP045` Use `X | None` for type annotations
- L143:20 `UP045` Use `X | None` for type annotations
- L144:20 `UP045` Use `X | None` for type annotations
- L145:18 `UP045` Use `X | None` for type annotations
- L152:1 `W293` Blank line contains whitespace
- L163:60 `UP006` Use `list` instead of `List` for type annotation
- L163:65 `UP006` Use `dict` instead of `Dict` for type annotation
- L172:53 `UP006` Use `dict` instead of `Dict` for type annotation
- L214:26 `UP006` Use `list` instead of `List` for type annotation
- L214:31 `UP006` Use `dict` instead of `Dict` for type annotation
- L215:21 `UP045` Use `X | None` for type annotations
- L278:36 `UP045` Use `X | None` for type annotations
- L297:20 `UP006` Use `list` instead of `List` for type annotation

### `backend/app/services/task_extractor/yandex_ocr.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L13:18 `UP045` Use `X | None` for type annotations
- L14:20 `UP045` Use `X | None` for type annotations
- L15:18 `UP045` Use `X | None` for type annotations

## Task 4: backend-tests
- **Ruff lint findings:** 66 across 14 files
- **Pyright diagnostics:** 12 across 4 files

### `backend/tests/test_api.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L7:27 `F401` `app.main.lifespan` imported but unused
- L9:39 `F401` `app.models.AssembledTestModel` imported but unused
- L9:59 `F401` `app.models.TeacherModel` imported but unused
- L9:73 `F401` `app.models.ClassModel` imported but unused
- L9:85 `F401` `app.models.StudentModel` imported but unused
- L9:99 `F401` `app.models.SubmissionModel` imported but unused
- L34:1 `W293` Blank line contains whitespace
- L123:39 `F541` f-string without any placeholders
- L154:1 `W293` Blank line contains whitespace
- L157:1 `W293` Blank line contains whitespace
- L160:1 `W293` Blank line contains whitespace
- L189:1 `W293` Blank line contains whitespace

### `backend/tests/test_blank_recognition.py`
**Ruff:**
- L61:69 `UP045` Use `X | None` for type annotations
- L96:32 `UP045` Use `X | None` for type annotations
- L96:76 `UP045` Use `X | None` for type annotations
- L110:13 `UP045` Use `X | None` for type annotations
- L111:13 `UP045` Use `X | None` for type annotations
- L112:16 `UP045` Use `X | None` for type annotations
- L114:23 `UP045` Use `X | None` for type annotations
**Pyright:**
- L404:20 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L405:20 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"

### `backend/tests/test_checker.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L168:1 `W293` Blank line contains whitespace

### `backend/tests/test_generators.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L58:1 `W293` Blank line contains whitespace
- L63:1 `W293` Blank line contains whitespace
- L95:1 `W293` Blank line contains whitespace
- L117:1 `W293` Blank line contains whitespace

### `backend/tests/test_ground_truth_lexicon.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L1:8 `F401` `pytest` imported but unused
- L2:68 `F401` `app.generators.phonetics.CASE_NAMES` imported but unused
- L21:1 `W293` Blank line contains whitespace

### `backend/tests/test_new_generators.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L13:5 `F401` `app.generators.phonetics.build_expected_cells` imported but unused

### `backend/tests/test_ocr_russian_mask.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L48:16 `SIM300` Yoda condition detected

### `backend/tests/test_phonetics.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L8:5 `F401` `app.generators.phonetics.get_plural_suffix` imported but unused
- L47:1 `W293` Blank line contains whitespace
- L84:1 `W293` Blank line contains whitespace
- L100:1 `W293` Blank line contains whitespace
- L116:1 `W293` Blank line contains whitespace
- L119:1 `W293` Blank line contains whitespace
- L122:1 `W293` Blank line contains whitespace
- L125:1 `W293` Blank line contains whitespace
- L128:1 `W293` Blank line contains whitespace

### `backend/tests/test_russian_api_and_isolation.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L12:29 `F401` `app.models.test.AssembledTestModel` imported but unused
- L191:9 `F841` Local variable `b64_img` is assigned to but never used
- L191:36 `UP012` Unnecessary UTF-8 `encoding` argument to `encode`
- L193:48 `UP012` Unnecessary UTF-8 `encoding` argument to `encode`
- L212:46 `UP012` Unnecessary UTF-8 `encoding` argument to `encode`

### `backend/tests/test_russian_generators.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L6:75 `F401` `app.generators.checker.verify_test_submission` imported but unused
- L6:99 `F401` `app.generators.checker.GradingScale` imported but unused
- L10:5 `F401` `app.generators.russian.RUSSIAN_UPPERCASE_33` imported but unused

### `backend/tests/test_school_and_analytics_api.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L13:32 `F401` `app.models.teacher.TeacherModel` imported but unused
- L14:35 `F401` `app.models.submission.SubmissionModel` imported but unused
- L40:1 `W293` Blank line contains whitespace
- L441:1 `W293` Blank line contains whitespace

### `backend/tests/test_stage1_critical_fixes.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L7:24 `F401` `sqlalchemy.text` imported but unused
- L135:9 `I001` Import block is un-sorted or un-formatted
**Pyright:**
- L141:27 [error] `reportArgumentType` Argument of type "bytes | memoryview[int]" cannot be assigned to parameter "s" of type "str | bytes | bytearray" in function "loads"
- L174:20 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"
- L509:19 [error] `reportOptionalMemberAccess` "cell" is not a known attribute of "None"

### `backend/tests/test_stage2_ocr_pdf_generators.py`
**Ruff:**
- L4:19 `F401` `types.SimpleNamespace` imported but unused
**Pyright:**
- L456:25 [error] `reportOptionalMemberAccess` "grade_level" is not a known attribute of "None"
- L457:29 [error] `reportOptionalMemberAccess` "prompt_tt" is not a known attribute of "None"

### `backend/tests/test_task_extractor.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L15:5 `F401` `app.services.task_extractor.get_task_extractor_service` imported but unused
**Pyright:**
- L115:16 [error] `reportOperatorIssue` Operator "in" not supported for types "Literal['несколько слов']" and "str | None"
- L115:62 [error] `reportOperatorIssue` Operator "in" not supported for types "Literal['знаки препинания']" and "str | None"
- L142:25 [error] `reportOptionalMemberAccess` "expected_answer" is not a known attribute of "None"
- L195:25 [error] `reportOptionalMemberAccess` "expected_answer" is not a known attribute of "None"
- L246:20 [error] `reportGeneralTypeIssues` Invalid conditional operand of type "ColumnElement[bool]"

## Task 5: ml-pipeline-and-scripts
- **Ruff lint findings:** 362 across 22 files
- **Pyright diagnostics:** 118 across 19 files

### `blank_pipeline.py`
**Ruff:**
- L20:35 `UP045` Use `X | None` for type annotations
- L31:35 `UP045` Use `X | None` for type annotations
- L33:46 `UP015` Unnecessary mode argument
- L160:21 `UP045` Use `X | None` for type annotations
- L162:20 `UP045` Use `X | None` for type annotations
- L211:9 `I001` Import block is un-sorted or un-formatted
- L218:36 `SIM118` Use `key in dict` instead of `key in dict.keys()`
- L235:63 `UP045` Use `X | None` for type annotations
- L245:48 `UP045` Use `X | None` for type annotations
- L280:19 `UP045` Use `X | None` for type annotations
- L305:27 `B905` `zip()` without an explicit `strict=` parameter
- L316:31 `B905` `zip()` without an explicit `strict=` parameter
- L323:34 `B905` `zip()` without an explicit `strict=` parameter
- L334:26 `UP045` Use `X | None` for type annotations
- L340:19 `UP045` Use `X | None` for type annotations
- L353:84 `UP045` Use `X | None` for type annotations
- L366:68 `UP045` Use `X | None` for type annotations
- L390:25 `B905` `zip()` without an explicit `strict=` parameter
- L428:75 `UP045` Use `X | None` for type annotations
**Pyright:**
- L64:16 [warning] `reportMissingImports` Import "tatar_ocr_native" could not be resolved

### `export_final_dataset.py`
**Ruff:**
- L11:1 `I001` Import block is un-sorted or un-formatted
- L17:17 `F401` `PIL.Image` imported but unused
- L73:15 `UP024` Replace aliased errors with `OSError`
- L81:1 `W293` Blank line contains whitespace
- L82:29 `UP015` Unnecessary mode argument
- L84:1 `W293` Blank line contains whitespace
- L90:1 `W293` Blank line contains whitespace
- L92:1 `W293` Blank line contains whitespace
- L96:1 `W293` Blank line contains whitespace
- L100:1 `W293` Blank line contains whitespace
- L107:1 `W293` Blank line contains whitespace
- L110:1 `W293` Blank line contains whitespace
- L116:1 `W293` Blank line contains whitespace
- L119:1 `W293` Blank line contains whitespace
- L124:1 `W293` Blank line contains whitespace
- L127:1 `W293` Blank line contains whitespace
- L129:1 `W293` Blank line contains whitespace
- L134:1 `W293` Blank line contains whitespace
- L137:1 `W293` Blank line contains whitespace
- L141:1 `W293` Blank line contains whitespace
- L147:1 `W293` Blank line contains whitespace
- L150:1 `W293` Blank line contains whitespace
- L153:1 `W293` Blank line contains whitespace
- L162:1 `W293` Blank line contains whitespace
- L174:1 `W293` Blank line contains whitespace
- L176:1 `W293` Blank line contains whitespace
- L183:1 `W293` Blank line contains whitespace
- L195:1 `W293` Blank line contains whitespace
**Pyright:**
- L19:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `finetune_advanced_pipeline.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L2:8 `F401` `os` imported but unused
- L3:8 `F401` `time` imported but unused
- L4:8 `F401` `json` imported but unused
- L10:1 `E402` Module level import not at top of file
- L10:1 `I001` Import block is un-sorted or un-formatted
- L11:1 `E402` Module level import not at top of file
- L12:1 `E402` Module level import not at top of file
- L13:1 `E402` Module level import not at top of file
- L14:1 `E402` Module level import not at top of file
- L14:20 `F401` `torch.nn` imported but unused
- L15:1 `E402` Module level import not at top of file
- L15:39 `F401` `torch.utils.data.DataLoader` imported but unused
- L17:1 `E402` Module level import not at top of file
- L19:5 `F401` `tatar_ocr_augmentation.get_available_fonts` imported but unused
- L20:5 `F401` `tatar_ocr_augmentation.render_base_char` imported but unused
- L21:5 `F401` `tatar_ocr_augmentation.generate_augmented_cell_image` imported but unused
- L24:1 `E402` Module level import not at top of file
- L24:31 `F401` `tatar_ocr_dataset.TatarOCRNet` imported but unused
- L133:29 `UP015` Unnecessary mode argument
- L135:5 `F841` Local variable `header` is assigned to but never used
**Pyright:**
- L8:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `generate_collection_pdf.py`
**Ruff:**
- L7:1 `I001` Import block is un-sorted or un-formatted
- L11:1 `E402` Module level import not at top of file
- L11:1 `I001` Import block is un-sorted or un-formatted
- L13:1 `E402` Module level import not at top of file
- L13:1 `I001` Import block is un-sorted or un-formatted
- L14:1 `E402` Module level import not at top of file
- L15:1 `E402` Module level import not at top of file
- L16:1 `E402` Module level import not at top of file
- L109:5 `F841` Local variable `margin_right_mm` is assigned to but never used
- L111:1 `W293` Blank line contains whitespace
- L114:1 `W293` Blank line contains whitespace
- L118:1 `W293` Blank line contains whitespace
- L144:1 `W293` Blank line contains whitespace
- L159:1 `W293` Blank line contains whitespace
- L165:1 `W293` Blank line contains whitespace
**Pyright:**
- L9:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `generate_modular_blank.py`
**Ruff:**
- L13:1 `I001` Import block is un-sorted or un-formatted
- L20:1 `I001` Import block is un-sorted or un-formatted
- L55:1 `W293` Blank line contains whitespace
- L63:1 `W293` Blank line contains whitespace
- L69:1 `W293` Blank line contains whitespace
- L76:1 `W293` Blank line contains whitespace
- L80:1 `W293` Blank line contains whitespace
- L86:1 `W293` Blank line contains whitespace
- L95:1 `W293` Blank line contains whitespace
- L101:1 `W293` Blank line contains whitespace
- L114:1 `W293` Blank line contains whitespace
- L120:1 `W293` Blank line contains whitespace
- L126:1 `W293` Blank line contains whitespace
- L130:1 `W293` Blank line contains whitespace
- L144:1 `W293` Blank line contains whitespace
- L148:1 `W293` Blank line contains whitespace
- L151:1 `W293` Blank line contains whitespace
- L154:1 `W293` Blank line contains whitespace
- L162:1 `W293` Blank line contains whitespace
- L166:1 `W293` Blank line contains whitespace
- L171:1 `W293` Blank line contains whitespace
- L180:1 `W293` Blank line contains whitespace
- L185:1 `W293` Blank line contains whitespace
- L191:1 `W293` Blank line contains whitespace
- L203:1 `W293` Blank line contains whitespace
**Pyright:**
- L43:33 [error] `reportAttributeAccessIssue` "constants" is not a known attribute of module "qrcode"
- L50:25 [error] `reportAttributeAccessIssue` Cannot access attribute "convert" for class "PyPNGImage"
- L58:10 [error] `reportCallIssue` No overloads for "add_axes" match the provided arguments
- L58:23 [error] `reportArgumentType` Argument of type "list[int]" cannot be assigned to parameter "rect" of type "tuple[float, float, float, float]" in function "add_axes"

### `main.py`
**Ruff:**
- L5:1 `I001` Import block is un-sorted or un-formatted
- L5:8 `F401` `sys` imported but unused

### `pipeline_debug.py`
**Pyright:**
- L270:20 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `process_realdataset.py`
**Ruff:**
- L10:1 `I001` Import block is un-sorted or un-formatted
- L10:8 `F401` `os` imported but unused
- L76:15 `UP024` Replace aliased errors with `OSError`
- L83:1 `W293` Blank line contains whitespace
- L89:1 `W293` Blank line contains whitespace
- L94:1 `W293` Blank line contains whitespace
- L101:1 `W293` Blank line contains whitespace
- L104:1 `W293` Blank line contains whitespace
- L111:1 `W293` Blank line contains whitespace
- L116:1 `W293` Blank line contains whitespace
- L119:1 `W293` Blank line contains whitespace
- L121:1 `W293` Blank line contains whitespace
- L126:1 `W293` Blank line contains whitespace
- L130:1 `W293` Blank line contains whitespace
- L133:1 `W293` Blank line contains whitespace
- L137:1 `W293` Blank line contains whitespace
- L140:1 `W293` Blank line contains whitespace
- L142:1 `W293` Blank line contains whitespace
- L146:1 `W293` Blank line contains whitespace
- L149:1 `W293` Blank line contains whitespace
- L154:1 `W293` Blank line contains whitespace
- L166:1 `W293` Blank line contains whitespace
- L168:1 `W293` Blank line contains whitespace
- L175:1 `W293` Blank line contains whitespace
- L187:1 `W293` Blank line contains whitespace
**Pyright:**
- L18:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `run_finetuning_uppercase.py`
**Ruff:**
- L1:1 `I001` Import block is un-sorted or un-formatted
- L5:8 `F401` `random` imported but unused
- L10:1 `E402` Module level import not at top of file
- L10:1 `I001` Import block is un-sorted or un-formatted
- L11:1 `E402` Module level import not at top of file
- L12:1 `E402` Module level import not at top of file
- L12:17 `F401` `PIL.Image` imported but unused
- L13:1 `E402` Module level import not at top of file
- L14:1 `E402` Module level import not at top of file
- L15:1 `E402` Module level import not at top of file
- L17:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L22:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L47:11 `F541` f-string without any placeholders
**Pyright:**
- L8:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"
- L87:29 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L88:93 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"
- L230:22 [error] `reportCallIssue` No overloads for "resize" match the provided arguments
- L230:33 [error] `reportArgumentType` Argument of type "MatLike | None" cannot be assigned to parameter "src" of type "UMat" in function "resize"
- L235:24 [error] `reportArgumentType` Argument of type "Number" cannot be assigned to parameter "s" of type "slice[SupportsIndex | None, SupportsIndex | None, SupportsIndex | None]" in function "__getitem__"
- L235:24 [error] `reportCallIssue` No overloads for "__getitem__" match the provided arguments

### `tatar_ocr_augmentation.py`
**Ruff:**
- L11:1 `I001` Import block is un-sorted or un-formatted
- L201:5 `SIM108` Use ternary operator `thick = random.uniform(2.3, 4.3) * (s / 128.0) if char in dense_chars else random.uniform(2.6, 5.0) * (s / 128.0)` instead of `if`-`else`-block
- L737:5 `SIM108` Use ternary operator `nib_offset = random.uniform(-1.45, 0.25) if random.random() < 0.7 else random.uniform(0.25, 1.15)` instead of `if`-`else`-block
- L1067:9 `SIM108` Use ternary operator `sensor_px = random.randint(16, 23) if random.random() < 0.25 else random.randint(23, 38)` instead of `if`-`else`-block
**Pyright:**
- L225:67 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L238:70 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L241:54 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L248:67 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L249:67 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L254:52 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L264:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L280:45 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L283:50 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L301:70 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L302:54 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L305:53 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L314:67 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L315:67 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L319:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L331:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L332:50 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L335:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L350:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L351:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L362:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L370:64 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L374:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L384:70 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L396:80 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L421:82 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L435:70 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L439:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L448:68 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L450:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L462:71 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L463:66 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L465:107 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L477:44 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L480:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L488:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L492:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L513:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L514:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L521:63 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L530:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L548:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L549:48 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L550:50 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L556:107 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L565:66 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L575:124 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L580:47 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L581:47 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L584:96 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L585:96 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L594:49 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L603:43 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L604:43 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L610:99 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L611:99 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L613:110 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L614:123 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L621:44 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L622:113 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L629:99 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L632:45 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L634:44 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L639:99 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L642:45 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L646:105 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L659:71 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L663:123 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L670:99 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L672:156 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L679:145 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L682:82 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "thickness" of type "int" in function "_draw_smooth_polyline"
- L817:24 [error] `reportArgumentType` Argument of type "list[list[int]]" cannot be assigned to parameter "value" of type "_ConvertibleToFloat | None" in function "__new__"
- L818:19 [error] `reportCallIssue` No overloads for "warpAffine" match the provided arguments
- L818:43 [error] `reportArgumentType` Argument of type "float32" cannot be assigned to parameter "M" of type "MatLike" in function "warpAffine"

### `tatar_ocr_dataset.py`
**Ruff:**
- L8:1 `I001` Import block is un-sorted or un-formatted
- L8:8 `F401` `os` imported but unused
- L9:8 `F401` `sys` imported but unused
- L18:8 `F401` `cv2` imported but unused
- L19:24 `F401` `PIL.ImageDraw` imported but unused
- L19:35 `F401` `PIL.ImageFont` imported but unused
- L22:39 `F401` `torch.utils.data.DataLoader` imported but unused
- L30:5 `F401` `tatar_ocr_augmentation.CHAR_TO_ID` imported but unused
- L31:5 `F401` `tatar_ocr_augmentation.ID_TO_CHAR` imported but unused
- L130:34 `UP015` Unnecessary mode argument

### `test_pipeline.py`
**Ruff:**
- L5:1 `I001` Import block is un-sorted or un-formatted
- L15:1 `E402` Module level import not at top of file
- L15:1 `I001` Import block is un-sorted or un-formatted
- L16:5 `F401` `tatar_ocr_augmentation.TATAR_UPPERCASE` imported but unused
- L17:5 `F401` `tatar_ocr_augmentation.TATAR_LOWERCASE` imported but unused
- L18:5 `F401` `tatar_ocr_augmentation.PUNCTUATION_CHARS` imported but unused
- L19:5 `F401` `tatar_ocr_augmentation.DIGIT_CHARS` imported but unused
- L29:5 `F401` `tatar_ocr_augmentation.apply_elastic_wobble` imported but unused
- L32:1 `E402` Module level import not at top of file
**Pyright:**
- L13:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"

### `train_tatar_ocr.py`
**Ruff:**
- L3:65 `W291` Trailing whitespace
- L7:1 `I001` Import block is un-sorted or un-formatted
- L8:8 `F401` `os` imported but unused
- L17:1 `E402` Module level import not at top of file
- L17:1 `I001` Import block is un-sorted or un-formatted
- L18:1 `E402` Module level import not at top of file
- L19:1 `E402` Module level import not at top of file
- L20:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L21:17 `F401` `PIL.Image` imported but unused
- L23:1 `E402` Module level import not at top of file
- L33:1 `E402` Module level import not at top of file
- L54:1 `W293` Blank line contains whitespace
- L63:1 `W293` Blank line contains whitespace
- L84:1 `W293` Blank line contains whitespace
- L103:1 `W293` Blank line contains whitespace
- L139:1 `W293` Blank line contains whitespace
- L144:1 `W293` Blank line contains whitespace
- L151:1 `W293` Blank line contains whitespace
- L193:1 `W293` Blank line contains whitespace
- L204:1 `W293` Blank line contains whitespace
- L257:1 `W293` Blank line contains whitespace
- L264:1 `W293` Blank line contains whitespace
- L276:1 `W293` Blank line contains whitespace
- L385:1 `W293` Blank line contains whitespace
**Pyright:**
- L15:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"
- L179:29 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L180:93 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `train_tatar_ocr_v2.py`
**Ruff:**
- L11:1 `I001` Import block is un-sorted or un-formatted
- L15:8 `F401` `json` imported but unused
- L21:1 `E402` Module level import not at top of file
- L21:1 `I001` Import block is un-sorted or un-formatted
- L22:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L24:1 `E402` Module level import not at top of file
- L25:1 `E402` Module level import not at top of file
- L26:1 `E402` Module level import not at top of file
- L27:1 `E402` Module level import not at top of file
- L29:1 `E402` Module level import not at top of file
- L37:1 `E402` Module level import not at top of file
- L38:1 `E402` Module level import not at top of file
- L180:29 `UP015` Unnecessary mode argument
- L364:5 `I001` Import block is un-sorted or un-formatted
- L364:12 `F401` `onnx` imported but unused
- L446:11 `F541` f-string without any placeholders
- L460:11 `F541` f-string without any placeholders
- L542:13 `SIM118` Use `key in dict` instead of `key in dict.keys()`
**Pyright:**
- L19:12 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"
- L469:29 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L476:93 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `v3/architecture.py`
**Ruff:**
- L13:31 `F401` `torch.nn.functional` imported but unused

### `v3/compare_v2_v3.py`
**Ruff:**
- L8:1 `I001` Import block is un-sorted or un-formatted
- L13:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L19:1 `E402` Module level import not at top of file
- L19:1 `I001` Import block is un-sorted or un-formatted
- L20:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L43:58 `SIM118` Use `key in dict` instead of `key in dict.keys()`
- L69:6 `UP006` Use `dict` instead of `Dict` for type annotation
- L169:13 `B007` Loop control variable `m_key` not used within loop body
- L203:45 `F821` Undefined name `output_p`
**Pyright:**
- L203:45 [error] `reportUndefinedVariable` "output_p" is not defined

### `v3/dataset.py`
**Ruff:**
- L7:1 `I001` Import block is un-sorted or un-formatted
- L7:8 `F401` `os` imported but unused
- L9:8 `F401` `copy` imported but unused
- L12:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L12:1 `UP035` `typing.List` is deprecated, use `list` instead
- L12:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L12:33 `F401` `typing.Dict` imported but unused
- L18:1 `E402` Module level import not at top of file
- L18:1 `I001` Import block is un-sorted or un-formatted
- L19:1 `E402` Module level import not at top of file
- L20:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L22:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L24:1 `E402` Module level import not at top of file
- L24:39 `F401` `torch.utils.data.DataLoader` imported but unused
- L26:1 `E402` Module level import not at top of file
- L34:1 `E402` Module level import not at top of file
- L35:1 `E402` Module level import not at top of file
- L116:33 `UP006` Use `list` instead of `List` for type annotation
- L116:38 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L223:29 `UP015` Unnecessary mode argument

### `v3/evaluate_blanks.py`
**Ruff:**
- L7:1 `I001` Import block is un-sorted or un-formatted
- L7:8 `F401` `os` imported but unused
- L12:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L12:1 `UP035` `typing.List` is deprecated, use `list` instead
- L12:38 `F401` `typing.List` imported but unused
- L18:1 `E402` Module level import not at top of file
- L18:1 `I001` Import block is un-sorted or un-formatted
- L18:17 `F401` `numpy` imported but unused
- L19:1 `E402` Module level import not at top of file
- L19:8 `F401` `cv2` imported but unused
- L20:1 `E402` Module level import not at top of file
- L21:1 `E402` Module level import not at top of file
- L23:1 `E402` Module level import not at top of file
- L24:1 `E402` Module level import not at top of file
- L24:36 `F401` `tatar_ocr_augmentation.TATAR_UPPERCASE` imported but unused
- L46:41 `UP007` Use `X | Y` for type annotations
- L46:69 `UP006` Use `dict` instead of `Dict` for type annotation
- L52:32 `UP015` Unnecessary mode argument
- L57:23 `UP015` Unnecessary mode argument
- L64:20 `UP007` Use `X | Y` for type annotations
- L65:17 `UP007` Use `X | Y` for type annotations
- L68:6 `UP006` Use `dict` instead of `Dict` for type annotation
**Pyright:**
- L46:60 [error] `reportArgumentType` Expression of type "None" cannot be assigned to parameter of type "str | Path"
- L65:36 [error] `reportArgumentType` Expression of type "None" cannot be assigned to parameter of type "str | Path"
- L84:17 [error] `reportAttributeAccessIssue` Cannot assign to attribute "model" for class "BlankOCRScanner"
- L85:23 [error] `reportOptionalMemberAccess` "eval" is not a known attribute of "None"

### `v3/finetune_v3_stage2.py`
**Ruff:**
- L19:1 `I001` Import block is un-sorted or un-formatted
- L23:8 `F401` `json` imported but unused
- L31:1 `E402` Module level import not at top of file
- L31:1 `I001` Import block is un-sorted or un-formatted
- L32:1 `E402` Module level import not at top of file
- L32:8 `F401` `cv2` imported but unused
- L33:1 `E402` Module level import not at top of file
- L34:1 `E402` Module level import not at top of file
- L35:1 `E402` Module level import not at top of file
- L36:1 `E402` Module level import not at top of file
- L37:1 `E402` Module level import not at top of file
- L37:42 `F401` `torch.utils.data.Dataset` imported but unused
- L39:1 `E402` Module level import not at top of file
- L43:1 `E402` Module level import not at top of file
- L48:1 `E402` Module level import not at top of file
- L48:32 `F401` `v3.evaluate_blanks.evaluate_model_on_blanks` imported but unused
- L49:1 `E402` Module level import not at top of file
- L50:1 `E402` Module level import not at top of file
- L115:29 `UP015` Unnecessary mode argument
- L159:5 `I001` Import block is un-sorted or un-formatted
- L159:12 `F401` `onnx` imported but unused
- L226:11 `F541` f-string without any placeholders
**Pyright:**
- L287:29 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L293:93 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `v3/screen_architectures.py`
**Ruff:**
- L8:1 `I001` Import block is un-sorted or un-formatted
- L8:8 `F401` `os` imported but unused
- L18:1 `E402` Module level import not at top of file
- L18:1 `I001` Import block is un-sorted or un-formatted
- L19:1 `E402` Module level import not at top of file
- L19:20 `F401` `torch.nn` imported but unused
- L20:1 `E402` Module level import not at top of file
- L22:1 `E402` Module level import not at top of file
- L28:1 `E402` Module level import not at top of file
- L34:1 `E402` Module level import not at top of file
- L35:1 `E402` Module level import not at top of file
- L52:5 `F841` Local variable `synth_val_ds` is assigned to but never used
**Pyright:**
- L73:33 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L74:97 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `v3/train_v3.py`
**Ruff:**
- L15:1 `I001` Import block is un-sorted or un-formatted
- L20:8 `F401` `random` imported but unused
- L27:1 `E402` Module level import not at top of file
- L27:1 `I001` Import block is un-sorted or un-formatted
- L27:17 `F401` `numpy` imported but unused
- L28:1 `E402` Module level import not at top of file
- L28:8 `F401` `cv2` imported but unused
- L29:1 `E402` Module level import not at top of file
- L29:17 `F401` `PIL.Image` imported but unused
- L30:1 `E402` Module level import not at top of file
- L31:1 `E402` Module level import not at top of file
- L32:1 `E402` Module level import not at top of file
- L34:1 `E402` Module level import not at top of file
- L40:1 `E402` Module level import not at top of file
- L46:1 `E402` Module level import not at top of file
- L47:1 `E402` Module level import not at top of file
- L70:5 `I001` Import block is un-sorted or un-formatted
- L70:12 `F401` `onnx` imported but unused
- L287:9 `SIM118` Use `key in dict` instead of `key in dict.keys()`
**Pyright:**
- L163:26 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L164:95 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"
- L227:26 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L228:94 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `v3/train_v4.py`
**Ruff:**
- L16:1 `I001` Import block is un-sorted or un-formatted
- L23:1 `UP035` `typing.Dict` is deprecated, use `dict` instead
- L23:1 `UP035` `typing.List` is deprecated, use `list` instead
- L23:1 `UP035` `typing.Tuple` is deprecated, use `tuple` instead
- L23:20 `F401` `typing.Dict` imported but unused
- L23:26 `F401` `typing.Any` imported but unused
- L29:1 `E402` Module level import not at top of file
- L29:1 `I001` Import block is un-sorted or un-formatted
- L30:1 `E402` Module level import not at top of file
- L31:1 `E402` Module level import not at top of file
- L32:1 `E402` Module level import not at top of file
- L33:1 `E402` Module level import not at top of file
- L34:1 `E402` Module level import not at top of file
- L35:1 `E402` Module level import not at top of file
- L37:1 `E402` Module level import not at top of file
- L41:1 `E402` Module level import not at top of file
- L42:5 `F401` `v3.dataset.RealDatasetV3` imported but unused
- L47:1 `E402` Module level import not at top of file
- L48:1 `E402` Module level import not at top of file
- L173:33 `UP006` Use `list` instead of `List` for type annotation
- L173:38 `UP006` Use `tuple` instead of `Tuple` for type annotation
- L182:9 `SIM108` Use ternary operator `img = augment_v4_cell(scanner_64, ch=ch, is_train=True) if self.is_train else scanner_64.copy()` instead of `if`-`else`-block
- L194:29 `UP015` Unnecessary mode argument
- L236:5 `I001` Import block is un-sorted or un-formatted
**Pyright:**
- L362:29 [error] `reportPrivateImportUsage` "AdamW" is not exported from module "torch.optim"
- L368:93 [error] `reportArgumentType` Argument of type "float" cannot be assigned to parameter "eta_min" of type "int" in function "__init__"

### `visualize_pipeline.py`
**Ruff:**
- L10:1 `I001` Import block is un-sorted or un-formatted
- L23:1 `E402` Module level import not at top of file
- L24:1 `E402` Module level import not at top of file
- L26:1 `E402` Module level import not at top of file
- L82:1 `W293` Blank line contains whitespace
- L88:1 `W293` Blank line contains whitespace
- L92:1 `W293` Blank line contains whitespace
- L100:1 `W293` Blank line contains whitespace
- L163:1 `W293` Blank line contains whitespace
- L202:1 `W293` Blank line contains whitespace
- L226:1 `W293` Blank line contains whitespace
- L470:5 `SIM105` Use `contextlib.suppress(Exception)` instead of `try`-`except`-`pass`
**Pyright:**
- L111:89 [error] `reportArgumentType` Expression of type "None" cannot be assigned to parameter of type "Path"
- L418:32 [error] `reportAttributeAccessIssue` Cannot access attribute "process_blank" for class "None"
- L447:23 [error] `reportAttributeAccessIssue` Cannot assign to attribute "scanner" for class "type[OCRRequestHandler]"
- L485:20 [error] `reportAttributeAccessIssue` Cannot access attribute "reconfigure" for class "TextIO"
