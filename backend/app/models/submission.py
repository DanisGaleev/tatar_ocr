import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class SubmissionModel(Base):
    __tablename__ = "submissions"
    __table_args__ = (
        UniqueConstraint("assignment_id", "class_id", "student_id", name="uq_submission_assignment_class_student"),
    )

    submission_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True, default=lambda: f"sub_{uuid.uuid4().hex[:8]}"
    )
    client_submission_uuid: Mapped[str | None] = mapped_column(String(64), unique=True, index=True, nullable=True)
    assignment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("assembled_tests.test_id", ondelete="CASCADE"), index=True, nullable=False
    )
    class_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("classes.class_id", ondelete="CASCADE"), index=True, nullable=False
    )
    student_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("students.student_id", ondelete="CASCADE"), index=True, nullable=False
    )
    student_name: Mapped[str] = mapped_column(String(192), nullable=False)
    variant: Mapped[int] = mapped_column(Integer, default=1, nullable=True)
    checked_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
    overall_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=True)
    max_score: Mapped[float] = mapped_column(Float, default=8.0, nullable=True)
    final_grade: Mapped[int] = mapped_column(Integer, default=2, nullable=True)
    teacher_reviewed_flags: Mapped[int] = mapped_column(Integer, default=0, nullable=True)
    questions_results_json: Mapped[str] = mapped_column(Text, nullable=False)  # Serialized questions_results array
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
