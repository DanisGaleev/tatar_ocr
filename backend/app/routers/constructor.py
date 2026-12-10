import base64
import inspect
import json
import logging
import random
import unicodedata
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.generators.checker import verify_question_cells
from app.generators.phonetics import PhoneticsError, build_expected_cells, validate_ocr_answer
from app.generators.registry import registry
from app.models.task import TaskBankModel
from app.models.test import AssembledTestModel
from app.schemas.task import (
    CellStatusItem,
    CreateTaskRequest,
    GenerateTasksRequest,
    GenerateTasksResponse,
    ScanTaskRequestBase64,
    ScanTaskResponse,
    TaskBankItem,
    VerifyAnswerRequest,
    VerifyAnswerResponse,
)
from app.schemas.test import (
    AssembleTestRequest,
    OfflineBundleResponse,
    ReadyTestItem,
)
from app.services.task_extractor import get_task_extractor_service
from app.services.task_extractor.service import MAX_IMAGE_SIZE_BYTES

logger = logging.getLogger("tatar_ocr.constructor")


router = APIRouter(prefix="/constructor", tags=["Assignment Constructor"])


@router.get("/task-types", summary="List supported task generator types")
async def list_task_types(
    language: Literal["tt", "ru"] | None = Query(None, description="Optional language filter ('tt' or 'ru')"),
):
    return {"task_types": registry.list_supported_types(language=language)}


@router.get("/tasks", response_model=list[TaskBankItem], summary="Search Task Bank")
async def search_task_bank(
    query: str | None = Query(None, description="Search term in prompt or answer"),
    language: Literal["tt", "ru"] | None = Query(None, description="Filter by language ('tt' or 'ru')"),
    topic_tag: str | None = Query(None),
    grade_level: int | None = Query(None, ge=1, le=9),
    max_cells: int | None = Query(None, ge=1, le=12),
    scope: str | None = Query("all", pattern="^(all|my_tasks)$"),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(TaskBankModel)
    if language:
        stmt = stmt.where(TaskBankModel.language == language)
    if scope == "my_tasks":
        stmt = stmt.where(TaskBankModel.task_type == "custom")
    if topic_tag:
        stmt = stmt.where(TaskBankModel.topic_tag == topic_tag)
    if grade_level:
        stmt = stmt.where(TaskBankModel.grade_level == grade_level)
    if max_cells:
        stmt = stmt.where(TaskBankModel.cell_count <= max_cells)
    if query:
        search_pattern = f"%{query}%"
        stmt = stmt.where(
            or_(
                TaskBankModel.prompt_tt.ilike(search_pattern),
                TaskBankModel.expected_answer.ilike(search_pattern),
            )
        )
    result = await db.execute(stmt)
    tasks = result.scalars().all()
    return tasks


@router.post(
    "/tasks", response_model=TaskBankItem, status_code=status.HTTP_201_CREATED, summary="Create Custom Single Task"
)
async def create_custom_task(
    payload: CreateTaskRequest,
    db: AsyncSession = Depends(get_db),
):
    raw_ans = payload.expected_answer.strip()
    try:
        clean_ans = validate_ocr_answer(raw_ans, language=payload.language)
    except PhoneticsError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if len(clean_ans) > payload.cell_count:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Expected answer '{clean_ans}' ({len(clean_ans)} chars) exceeds specified cell count ({payload.cell_count}).",
        )

    task_obj = TaskBankModel(
        task_id=f"tsk_{uuid.uuid4().hex[:8]}",
        language=payload.language,
        prompt_tt=payload.prompt_tt.strip(),
        expected_answer=clean_ans,
        cell_count=payload.cell_count,
        grade_level=payload.grade_level,
        topic_tag=payload.topic_tag,
        topic_name_tt=payload.topic_name_tt,
        task_type=payload.task_type or "custom",
        is_public_in_bank=payload.is_public_in_bank,
    )
    db.add(task_obj)
    await db.commit()
    await db.refresh(task_obj)
    return task_obj


@router.post(
    "/generate",
    response_model=GenerateTasksResponse,
    summary="Generate tasks deterministically using linguistic generator",
)
async def generate_tasks(
    payload: GenerateTasksRequest,
    db: AsyncSession = Depends(get_db),
):
    try:
        gen = registry.get_generator(payload.task_type, language=payload.language)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err

    gen_params = inspect.signature(gen.generate).parameters
    if payload.case_code is not None and "case_code" not in gen_params:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Parameter 'case_code' is not supported for task_type '{payload.task_type}'.",
        )
    if payload.custom_stems is not None and "stems" not in gen_params:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Parameter 'custom_stems' is not supported for task_type '{payload.task_type}'.",
        )
    effective_grade = payload.grade_level if payload.grade_level is not None else (3 if gen.language == "ru" else 7)

    try:
        drafts = gen.generate_batch(
            count=payload.count,
            seed=payload.seed,
            grade_level=effective_grade,
            stems=payload.custom_stems,
            case_code=payload.case_code,
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"Generation error: {err}"
        ) from err

    tasks_out: list[TaskBankItem] = []
    for draft in drafts:
        task_id = f"tsk_{uuid.uuid4().hex[:8]}"
        task_item = TaskBankItem(
            task_id=task_id,
            language=gen.language,
            prompt_tt=draft.prompt_tt,
            expected_answer=draft.expected_answer,
            cell_count=draft.cell_count,
            grade_level=draft.grade_level,
            topic_tag=draft.topic_tag,
            topic_name_tt=draft.topic_name_tt,
            task_type=draft.task_type,
            is_public_in_bank=payload.save_to_bank,
        )
        tasks_out.append(task_item)

        if payload.save_to_bank:
            db_task = TaskBankModel(
                task_id=task_id,
                language=gen.language,
                prompt_tt=draft.prompt_tt,
                expected_answer=draft.expected_answer,
                cell_count=draft.cell_count,
                grade_level=draft.grade_level,
                topic_tag=draft.topic_tag,
                topic_name_tt=draft.topic_name_tt,
                task_type=draft.task_type,
                is_public_in_bank=True,
            )
            db.add(db_task)

    if payload.save_to_bank:
        await db.commit()

    return GenerateTasksResponse(
        language=gen.language,
        task_type=payload.task_type,
        seed=payload.seed,
        count=len(tasks_out),
        tasks=tasks_out,
    )


@router.post(
    "/tests", response_model=OfflineBundleResponse, status_code=status.HTTP_201_CREATED, summary="Assemble Modular Test"
)
async def assemble_modular_test(
    payload: AssembleTestRequest,
    db: AsyncSession = Depends(get_db),
):
    prefix = "RUS" if payload.language == "ru" else "TAT"
    assignment_id = f"{prefix}-2026-Q{uuid.uuid4().hex[:4].upper()}"

    if payload.task_items:
        if len(payload.task_items) > settings.MAX_QUESTIONS_PER_PAGE:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Selected {len(payload.task_items)} questions exceeds maximum A4 physical blank limit ({settings.MAX_QUESTIONS_PER_PAGE}).",
            )

        task_ids = [t.task_id for t in payload.task_items]
        stmt = select(TaskBankModel).where(TaskBankModel.task_id.in_(task_ids))
        res = await db.execute(stmt)
        found_tasks = {t.task_id: t for t in res.scalars().all()}

        missing_ids = [t_id for t_id in task_ids if t_id not in found_tasks]
        if missing_ids:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tasks not found in bank: {missing_ids}",
            )

        mismatched_lang_ids = [t_id for t_id in task_ids if (found_tasks[t_id].language or "tt") != payload.language]
        if mismatched_lang_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Tasks {mismatched_lang_ids} do not match requested test language '{payload.language}'.",
            )

        # Build variants from selected tasks sorted by explicit order
        ordered_items = sorted(payload.task_items, key=lambda t: t.order)
        variants_data = []
        for v_idx in range(1, payload.generate_variants_count + 1):
            q_list = list(ordered_items)
            if payload.shuffle_questions_in_variants and v_idx > 1 and len(q_list) > 1:
                if payload.seed is not None:
                    rng = random.Random(payload.seed + v_idx * 1337)
                    rng.shuffle(q_list)
                    if q_list == ordered_items:
                        shift = (v_idx - 1) % len(q_list) or 1
                        q_list = ordered_items[shift:] + ordered_items[:shift]
                else:
                    shift = (v_idx - 1) % len(q_list)
                    if shift == 0:
                        shift = 1
                    q_list = q_list[shift:] + q_list[:shift]

            questions = []
            for order_idx, ref in enumerate(q_list, start=1):
                t_obj = found_tasks[ref.task_id]
                questions.append(
                    {
                        "question_number": order_idx,
                        "marker_id": 10 + order_idx,
                        "prompt": t_obj.prompt_tt,
                        "topic_tag": t_obj.topic_tag,
                        "topic_name_tt": t_obj.topic_name_tt,
                        "cell_count": t_obj.cell_count,
                        "expected_answer": t_obj.expected_answer,
                        "expected_cells": build_expected_cells(t_obj.expected_answer, t_obj.cell_count),
                    }
                )

            qr_payload = {
                "tid": assignment_id,
                "var": v_idx,
                "page": 1,
                "tot": 1,
                "n_q": len(questions),
            }
            if payload.language != "tt":
                qr_payload["lang"] = payload.language
            qr_signature = json.dumps(qr_payload, separators=(",", ":"))

            variants_data.append(
                {
                    "variant_id": v_idx,
                    "qr_signature": qr_signature,
                    "template_geometry": {
                        "format": "A4",
                        "corner_aruco_dict": settings.ARUCO_DICT,
                        "corner_aruco_ids": settings.CORNER_ARUCO_IDS,
                        "cell_dimensions_mm": {
                            "width": settings.CELL_WIDTH_MM,
                            "height": settings.CELL_HEIGHT_MM,
                        },
                    },
                    "questions": questions,
                }
            )

        bundle_data = {
            "assignment_id": assignment_id,
            "title": payload.title,
            "language": payload.language,
            "alphabet_mask": "russian_33" if payload.language == "ru" else "tatar_39",
            "total_variants": payload.generate_variants_count,
            "variants": variants_data,
        }
    else:
        # Generate automatically using linguistic generators for the requested language
        bundle_data = registry.assemble_variants(
            assignment_id=assignment_id,
            title=payload.title,
            grade_level=payload.grade_level,
            variants_count=payload.generate_variants_count,
            seed=payload.seed,
            questions_per_variant=8,
            shuffle=payload.shuffle_questions_in_variants,
            language=payload.language,
        )

    bundle_data["test_id"] = assignment_id
    bundle_data["variants_count"] = payload.generate_variants_count

    test_record = AssembledTestModel(
        test_id=assignment_id,
        language=payload.language,
        title=payload.title,
        grade_level=payload.grade_level,
        total_variants=payload.generate_variants_count,
        bundle_json=json.dumps(bundle_data, ensure_ascii=False),
    )
    db.add(test_record)
    await db.commit()

    return bundle_data


@router.get("/ready-tests", response_model=list[ReadyTestItem], summary="Browse Ready-Made Complete Tests")
async def get_ready_tests(
    language: Literal["tt", "ru"] | None = Query(None, description="Filter ready tests by language"),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(AssembledTestModel)
    if language:
        stmt = stmt.where(AssembledTestModel.language == language)
    stmt = stmt.order_by(AssembledTestModel.created_at.desc()).limit(20)
    res = await db.execute(stmt)
    records = res.scalars().all()

    result = []
    for rec in records:
        q_count = 0
        if rec.bundle_json:
            try:
                b = json.loads(rec.bundle_json)
                variants = b.get("variants", [])
                if variants and "questions" in variants[0]:
                    q_count = len(variants[0]["questions"])
            except Exception as exc:
                logger.warning("Corrupted bundle_json for ready test '%s': %s", rec.test_id, exc)
                q_count = 0
        result.append(
            ReadyTestItem(
                test_id=rec.test_id,
                language=rec.language or "tt",
                title=rec.title,
                grade_level=rec.grade_level,
                questions_count=q_count,
            )
        )
    return result


@router.post(
    "/verify-answer", response_model=VerifyAnswerResponse, summary="Verify student answer against expected answer"
)
async def verify_student_answer(payload: VerifyAnswerRequest):
    st_clean = unicodedata.normalize("NFC", payload.student_answer).strip().upper()
    total_student_slots = max(payload.cell_count, len(st_clean))
    student_cells = [
        {"cell_index": i, "predicted_char": st_clean[i] if i < len(st_clean) else " "}
        for i in range(total_student_slots)
    ]
    try:
        res = verify_question_cells(
            question_number=1,
            marker_id=11,
            topic_tag=payload.topic_tag,
            expected_answer=payload.expected_answer,
            cell_count=payload.cell_count,
            student_cells=student_cells,
            language=payload.language,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return VerifyAnswerResponse(
        is_correct=res.is_correct,
        points_earned=res.points_earned,
        written_word=res.written_word,
        cells=[
            CellStatusItem(
                cell_index=c.cell_index,
                expected_char=c.expected_char,
                predicted_char=c.predicted_char,
                status=c.status,
            )
            for c in res.cells
        ],
    )


@router.post(
    "/scan-task",
    response_model=ScanTaskResponse,
    summary="Scan exercise image via OCR and classify/structure via YandexGPT",
)
async def scan_task_from_image(
    file: UploadFile = File(..., description="Image file (photo or screenshot) of textbook/workbook exercise"),
    save_to_bank: bool = Query(False, description="Persist directly into task bank if valid"),
    language: Literal["tt", "ru"] = Query("tt", description="Subject language ('tt' or 'ru')"),
    grade_level: int | None = Query(None, ge=1, le=9, description="Optional grade level hint (1..9)"),
    db: AsyncSession = Depends(get_db),
):
    """
    Analyzes an uploaded photo or screenshot using OCR & YandexGPT:
    1. Extracts text from image via OCR.
    2. Classifies task type against supported taxonomy (or flags unsupported tasks).
    3. Formats prompt, expected answer (<=12 chars), and physical cell count.
    4. Optionally saves to task bank if save_to_bank=True.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file content type '{file.content_type}'. Must be an image (JPEG, PNG, WEBP).",
        )

    image_bytes = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image size exceeds {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        service = get_task_extractor_service()
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(err)) from err
    try:
        result = await service.extract_from_image(
            image_bytes=image_bytes,
            mime_type=file.content_type,
            language=language,
            grade_hint=grade_level,
            save_to_bank=save_to_bank,
            db=db,
        )
        return result
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing image with AI task extractor: {err}",
        ) from err


@router.post(
    "/scan-task-base64", response_model=ScanTaskResponse, summary="Scan exercise from base64 image via OCR & YandexGPT"
)
async def scan_task_from_base64(
    payload: ScanTaskRequestBase64,
    db: AsyncSession = Depends(get_db),
):
    """
    Base64 variant for mobile apps or JSON-only clients.
    """
    if not payload.mime_type or not payload.mime_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid mime_type '{payload.mime_type}'. Must be an image (JPEG, PNG, WEBP).",
        )

    b64_data = payload.image_base64.strip()
    if b64_data.startswith("data:") and ";base64," in b64_data:
        b64_data = b64_data.split(";base64,", 1)[1]

    try:
        image_bytes = base64.b64decode(b64_data, validate=True)
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 payload: {err}",
        ) from err
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image size exceeds {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        service = get_task_extractor_service()
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(err)) from err
    try:
        result = await service.extract_from_image(
            image_bytes=image_bytes,
            mime_type=payload.mime_type,
            language=payload.language,
            grade_hint=payload.grade_level,
            save_to_bank=payload.save_to_bank,
            db=db,
        )
        return result
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing image with AI task extractor: {err}",
        ) from err
