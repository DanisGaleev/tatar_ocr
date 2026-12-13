from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LanguageCode = Literal["tt", "ru"]


class TaskBankItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task_id: str
    language: str = "tt"
    task_type: str | None = "custom"
    prompt_tt: str
    expected_answer: str
    cell_count: int = Field(..., ge=1, le=12)
    grade_level: int = Field(..., ge=1, le=9)
    topic_tag: str
    topic_name_tt: str
    is_public_in_bank: bool = False


class CreateTaskRequest(BaseModel):
    language: LanguageCode = "tt"
    prompt_tt: str = Field(..., min_length=3, max_length=512)
    expected_answer: str = Field(..., min_length=1, max_length=12)
    cell_count: int = Field(..., ge=1, le=12)
    grade_level: int = Field(..., ge=1, le=9)
    topic_tag: str = Field(..., min_length=2, max_length=64)
    topic_name_tt: str = Field(..., min_length=2, max_length=128)
    is_public_in_bank: bool = False
    task_type: str | None = "custom"

    @model_validator(mode="before")
    @classmethod
    def accept_neutral_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            updated = dict(data)
            if "prompt_tt" not in updated and "prompt" in updated:
                updated["prompt_tt"] = updated["prompt"]
            if "topic_name_tt" not in updated and "topic_name" in updated:
                updated["topic_name_tt"] = updated["topic_name"]
            return updated
        return data


class GenerateTasksRequest(BaseModel):
    task_type: str = Field(
        ..., description="Supported generator task type (Tatar or Russian; see GET /api/v1/constructor/task-types)"
    )
    language: LanguageCode | None = Field(default=None, description="Target language ('tt' or 'ru')")
    count: int = Field(default=1, ge=1, le=10)
    seed: int | None = Field(default=None, description="Optional seed for deterministic reproducibility")
    grade_level: int | None = Field(default=None, ge=1, le=9)
    custom_stems: list[str] | None = Field(
        default=None, description="Optional list of custom words/stems for the generator"
    )
    case_code: str | None = Field(default=None, description="Specific case code for case_inflection or ru_noun_case")
    save_to_bank: bool = Field(default=False, description="Whether to persist generated tasks into task bank")


class GenerateTasksResponse(BaseModel):
    language: str = "tt"
    task_type: str
    seed: int | None
    count: int
    tasks: list[TaskBankItem]


class VerifyAnswerRequest(BaseModel):
    expected_answer: str
    student_answer: str
    cell_count: int = Field(default=8, ge=1, le=12)
    topic_tag: str = "general"
    language: LanguageCode = "tt"


class CellStatusItem(BaseModel):
    cell_index: int
    expected_char: str
    predicted_char: str
    status: str


class VerifyAnswerResponse(BaseModel):
    is_correct: bool
    points_earned: float
    written_word: str
    cells: list[CellStatusItem]


class ScanTaskRequestBase64(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image string (JPEG/PNG/WEBP)")
    mime_type: str = Field(default="image/jpeg", description="MIME type of the image")
    language: LanguageCode = Field(default="tt", description="Subject language ('tt' or 'ru')")
    grade_level: int | None = Field(default=None, ge=1, le=9, description="Optional grade level hint (1..9)")
    save_to_bank: bool = Field(default=False, description="Persist directly into task bank if valid")


class ScanTaskResponse(BaseModel):
    is_supported: bool = Field(
        ..., description="True if task matches a supported type and fits 12-cell physical blanks"
    )
    unsupported_reason: str | None = Field(default=None, description="Explanation why the task is not supported")
    language: str = Field(default="tt", description="Subject language ('tt' or 'ru')")
    task_type: str | None = Field(default=None, description="Identified task generator type or 'custom'")
    task: TaskBankItem | None = Field(
        default=None, description="Primary formatted task ready for task bank and test blanks"
    )
    tasks: list[TaskBankItem] = Field(
        default_factory=list, description="All extracted sub-tasks if exercise contains multiple items"
    )
    raw_ocr_text: str = Field(default="", description="Recognized text from image OCR")
    confidence: float = Field(default=1.0, description="Overall confidence score of OCR and classification")
    saved_to_bank: bool = Field(default=False, description="Whether the task was persisted in DB")
