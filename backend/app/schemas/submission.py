from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

CellStatus = Literal[
    "MATCH",
    "MISMATCH",
    "EMPTY_MATCH",
    "EMPTY_MISMATCH",
    "FLAGGED",
    "FLAG_OVERRIDDEN_BY_TEACHER",
]
TeacherOverride = Literal["CORRECT", "WRONG"]


class SubmissionCellResult(BaseModel):
    cell_index: int = Field(..., ge=0, le=11)
    expected_char: str
    predicted_char: str
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    status: CellStatus
    teacher_override: TeacherOverride | None = None

    @field_validator("teacher_override", mode="before")
    @classmethod
    def _normalize_override(cls, v):
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip().upper()
            return cleaned or None
        return v


class SubmissionQuestionResult(BaseModel):
    question_number: int = Field(..., ge=1)
    marker_id: int
    topic_tag: str
    is_correct: bool
    points_earned: float = Field(..., ge=0.0, allow_inf_nan=False)
    cells: list[SubmissionCellResult]


class SubmissionItem(BaseModel):
    client_submission_uuid: str | None = None
    student_id: str
    student_name: str
    variant: int = Field(default=1, ge=1)
    checked_at: datetime | None = None
    overall_score: float = Field(..., ge=0.0, allow_inf_nan=False)
    max_score: float = Field(default=8.0, gt=0.0, allow_inf_nan=False)
    final_grade: int = Field(default=2, ge=2, le=5)
    teacher_reviewed_flags: int = Field(default=0, ge=0)
    questions_results: list[SubmissionQuestionResult]

    @model_validator(mode="after")
    def _check_score_bounds(self):
        if self.overall_score > self.max_score:
            raise ValueError("overall_score cannot exceed max_score")
        return self


class BatchSyncSubmissionsRequest(BaseModel):
    assignment_id: str
    class_id: str
    synced_at: datetime | None = None
    submissions: list[SubmissionItem]


class BatchSyncSubmissionsResponse(BaseModel):
    status: str = "synced"
    received_count: int
    inserted_count: int
    updated_count: int
    analytics_recalculated: bool = True


class SingleSubmissionSaveRequest(BaseModel):
    assignment_id: str
    class_id: str
    submission: SubmissionItem


class SingleSubmissionSaveResponse(BaseModel):
    status: str = "saved"
    submission_id: str


class TopPredictionItem(BaseModel):
    char: str
    confidence: float


class RecognizedCellItem(BaseModel):
    cell_idx: int
    char: str
    confidence: float
    is_empty: bool
    review_required: bool = False
    top3: list[TopPredictionItem] = Field(default_factory=list)
    bbox: list[int] = Field(default_factory=list)


class RecognizedQuestionItem(BaseModel):
    q_num: int
    marker_id: int
    text: str
    prompt: str | None = None
    topic_tag: str | None = None
    expected_answer: str | None = None
    is_correct: bool | None = None
    points_earned: float | None = None
    cells: list[RecognizedCellItem] = Field(default_factory=list)


class RecognizedBlankStats(BaseModel):
    total_letters: int
    avg_confidence: float
    questions_count: int
    uncertain_cells_count: int = 0
    zero_touch: bool = False


class QRMetadataItem(BaseModel):
    raw: str
    assignment_id: str | None = None
    variant: int | None = None
    page: int | None = None
    total_pages: int | None = None
    questions_count: int | None = None
    student_id: str | None = None


class RecognizeBlankRequestBase64(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded blank photo (JPEG/PNG/WEBP)")
    mime_type: str = Field(default="image/jpeg", description="MIME type of the image")
    assignment_id: str | None = Field(default=None, description="Optional assignment ID overriding QR code")
    variant: int | None = Field(default=None, ge=1, le=10, description="Optional variant number overriding QR code")
    student_id: str | None = Field(default=None, description="Optional student ID")
    class_id: str | None = Field(default=None, description="Optional class ID (required when auto_save=True)")
    confidence_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional cell review threshold in percent (0-100); defaults to teacher setting or 85.0",
    )
    auto_save: bool = Field(default=False, description="Persist verified submission immediately into DB")


class RecognizeBlankResponse(BaseModel):
    status: str = "success"
    rectification_method: str
    qr_metadata: QRMetadataItem | None = None
    assignment_id: str | None = None
    variant: int = 1
    student_id: str | None = None
    class_id: str | None = None
    student_name: str = ""
    student_name_cells: list[RecognizedCellItem] = Field(default_factory=list)
    questions: list[RecognizedQuestionItem] = Field(default_factory=list)
    stats: RecognizedBlankStats
    confidence_threshold_pct: float = 85.0
    is_verified: bool = False
    verification_warning: str | None = None
    overall_score: float | None = None
    max_score: float | None = None
    score_percentage: float | None = None
    final_grade: int | None = None
    teacher_reviewed_flags: int = 0
    questions_results: list[SubmissionQuestionResult] = Field(default_factory=list)
    submission_draft: SubmissionItem | None = None
    saved_submission_id: str | None = None
