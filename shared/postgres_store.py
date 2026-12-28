from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    func,
    select,
    text,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class RequestAuditLog(Base):
    """Durable audit log for routing decisions, latency, and estimated cost (no raw prompts)."""

    __tablename__ = "request_audit_logs"

    id: Mapped[int] = mapped_column(
        Integer().with_variant(BigInteger, "postgresql"),
        primary_key=True,
        autoincrement=True,
    )
    request_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    complexity: Mapped[str] = mapped_column(String(32), nullable=False)
    selected_tier: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    routing_preference: Mapped[str] = mapped_column(String(32), nullable=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    prompt_length: Mapped[int] = mapped_column(Integer, nullable=False)
    max_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    routing_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize ORM row to a JSON-safe dictionary."""
        return {
            "request_id": self.request_id,
            "complexity": self.complexity,
            "selected_tier": self.selected_tier,
            "model_name": self.model_name,
            "routing_preference": self.routing_preference,
            "fallback_used": self.fallback_used,
            "status": self.status,
            "prompt_length": self.prompt_length,
            "max_tokens": self.max_tokens,
            "latency_ms": self.latency_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "routing_score": self.routing_score,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class PostgresStore:
    """Async PostgreSQL repository for durable audit logging and platform analytics."""

    def __init__(self, database_url: str, pool_size: int = 5) -> None:
        engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if not database_url.startswith("sqlite"):
            engine_kwargs["pool_size"] = pool_size
        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
        )

    async def init_schema(self) -> None:
        """Create tables if they do not already exist."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def ping(self) -> bool:
        """Verify database connectivity."""
        async with self.engine.connect() as conn:
            result = await conn.execute(text("SELECT 1"))
            return result.scalar() == 1

    async def log_request(
        self,
        *,
        request_id: str,
        complexity: str,
        selected_tier: str,
        model_name: str,
        routing_preference: str,
        fallback_used: bool,
        status: str,
        prompt_length: int,
        max_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float,
        routing_score: float = 0.0,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        """Insert a durable audit log record for an inference request."""
        record = RequestAuditLog(
            request_id=request_id,
            complexity=complexity,
            selected_tier=selected_tier,
            model_name=model_name,
            routing_preference=routing_preference,
            fallback_used=fallback_used,
            status=status,
            prompt_length=prompt_length,
            max_tokens=max_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            routing_score=routing_score,
            error_message=error_message,
        )
        async with self.session_factory() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return record.to_dict()

    async def get_request_log(self, request_id: str) -> dict[str, Any] | None:
        """Retrieve a single audit log record by request_id."""
        async with self.session_factory() as session:
            stmt = select(RequestAuditLog).where(RequestAuditLog.request_id == request_id)
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            return row.to_dict() if row is not None else None

    async def get_analytics_summary(self) -> dict[str, Any]:
        """Compute aggregate request counts, latency, fallback rate, and estimated cost."""
        async with self.session_factory() as session:
            totals_stmt = select(
                func.count(RequestAuditLog.id),
                func.coalesce(func.avg(RequestAuditLog.latency_ms), 0.0),
                func.coalesce(func.sum(RequestAuditLog.estimated_cost_usd), 0.0),
            )
            total_count, avg_latency, total_cost = (await session.execute(totals_stmt)).one()

            fallback_stmt = select(func.count(RequestAuditLog.id)).where(
                RequestAuditLog.fallback_used.is_(True)
            )
            fallback_count = (await session.execute(fallback_stmt)).scalar_one()

            tier_stmt = select(
                RequestAuditLog.selected_tier,
                func.count(RequestAuditLog.id),
                func.coalesce(func.avg(RequestAuditLog.latency_ms), 0.0),
                func.coalesce(func.sum(RequestAuditLog.estimated_cost_usd), 0.0),
            ).group_by(RequestAuditLog.selected_tier)
            tier_rows = (await session.execute(tier_stmt)).all()

        by_tier: dict[str, dict[str, Any]] = {}
        for tier, count, tier_avg_lat, tier_cost in tier_rows:
            by_tier[str(tier)] = {
                "requests": int(count),
                "avg_latency_ms": round(float(tier_avg_lat), 2),
                "estimated_cost_usd": round(float(tier_cost), 6),
            }

        total_int = int(total_count)
        fallback_rate = round((int(fallback_count) / total_int), 4) if total_int > 0 else 0.0
        return {
            "total_requests": total_int,
            "fallback_count": int(fallback_count),
            "fallback_rate": fallback_rate,
            "avg_latency_ms": round(float(avg_latency), 2),
            "total_estimated_cost_usd": round(float(total_cost), 6),
            "by_tier": by_tier,
        }

    async def close(self) -> None:
        """Dispose the underlying async engine and connection pool."""
        await self.engine.dispose()
