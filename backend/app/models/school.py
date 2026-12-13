from datetime import UTC, datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class ClassModel(Base):
    __tablename__ = "classes"

    class_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    teacher_uuid: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    subject: Mapped[str] = mapped_column(String(64), default="tatar_language", nullable=True)
    academic_year: Mapped[str] = mapped_column(String(32), default="2026-2027", nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)

    students: Mapped[list["StudentModel"]] = relationship(
        "StudentModel", back_populates="school_class", cascade="all, delete-orphan"
    )
    assignments: Mapped[list["ClassAssignmentModel"]] = relationship(
        "ClassAssignmentModel", backref="school_class", cascade="all, delete-orphan"
    )


class StudentModel(Base):
    __tablename__ = "students"

    student_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    class_id: Mapped[str] = mapped_column(String(64), ForeignKey("classes.class_id"), index=True, nullable=False)
    last_name: Mapped[str] = mapped_column(String(64), nullable=False)
    first_name: Mapped[str] = mapped_column(String(64), nullable=False)
    middle_name: Mapped[str | None] = mapped_column(String(64), nullable=True, default="")
    full_name: Mapped[str] = mapped_column(String(192), nullable=False)
    short_name: Mapped[str] = mapped_column(String(96), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)

    school_class: Mapped["ClassModel"] = relationship("ClassModel", back_populates="students")


class ClassAssignmentModel(Base):
    __tablename__ = "class_assignments"
    __table_args__ = (UniqueConstraint("class_id", "assignment_id", name="uq_class_assignment"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    class_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("classes.class_id", ondelete="CASCADE"), index=True, nullable=False
    )
    assignment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("assembled_tests.test_id", ondelete="CASCADE"), index=True, nullable=False
    )
    assigned_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC), nullable=True)
    due_date: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=True)  # active, completed, archived
