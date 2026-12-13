from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class TeacherModel(Base):
    __tablename__ = "teachers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    teacher_uuid: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    device_os: Mapped[str] = mapped_column(String(32), default="android", nullable=True)
    app_version: Mapped[str] = mapped_column(String(32), default="1.0.4", nullable=True)
    teacher_name: Mapped[str] = mapped_column(String(256), nullable=False)
    school_name: Mapped[str] = mapped_column(String(256), nullable=False)
    grade_5_min_pct: Mapped[int] = mapped_column(Integer, default=85, nullable=True)
    grade_4_min_pct: Mapped[int] = mapped_column(Integer, default=70, nullable=True)
    grade_3_min_pct: Mapped[int] = mapped_column(Integer, default=50, nullable=True)
    confidence_flag_threshold: Mapped[float] = mapped_column(Float, default=0.65, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC), nullable=True
    )
