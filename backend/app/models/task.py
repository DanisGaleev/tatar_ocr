import uuid
from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class TaskBankModel(Base):
    __tablename__ = "task_bank"

    task_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True, default=lambda: f"tsk_{uuid.uuid4().hex[:8]}"
    )
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="tt", index=True)
    prompt_tt: Mapped[str] = mapped_column(String(512), nullable=False)
    expected_answer: Mapped[str] = mapped_column(String(32), nullable=False)
    cell_count: Mapped[int] = mapped_column(Integer, nullable=False, default=8)
    grade_level: Mapped[int] = mapped_column(Integer, nullable=False, default=7)
    topic_tag: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    topic_name_tt: Mapped[str] = mapped_column(String(128), nullable=False)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False, default="custom")
    is_public_in_bank: Mapped[bool] = mapped_column(Boolean, default=False, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
