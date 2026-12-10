import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class AssembledTestModel(Base):
    __tablename__ = "assembled_tests"

    test_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True, default=lambda: f"TAT-{uuid.uuid4().hex[:6].upper()}"
    )
    language: Mapped[str] = mapped_column(String(8), nullable=False, default="tt", index=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    grade_level: Mapped[int] = mapped_column(Integer, nullable=False, default=7)
    total_variants: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    bundle_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
