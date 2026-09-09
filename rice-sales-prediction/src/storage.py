from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Optional, List

from loguru import logger
from sqlalchemy import (
    create_engine,
    Integer,
    Float,
    String,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker, Session
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    status: Mapped[Optional[str]] = mapped_column(String(32), default="success")
    forecast_days: Mapped[Optional[int]] = mapped_column(Integer)
    sales_data_path: Mapped[Optional[str]] = mapped_column(String(512))
    inventory_data_path: Mapped[Optional[str]] = mapped_column(String(512))
    total_forecast: Mapped[Optional[float]] = mapped_column(Float)
    total_cost: Mapped[Optional[float]] = mapped_column(Float)

    predictions: Mapped[List["Prediction"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    plans: Mapped[List["OptimizationPlan"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    city: Mapped[str] = mapped_column(String(128), index=True)
    total_forecast: Mapped[float] = mapped_column(Float)
    daily_average: Mapped[float] = mapped_column(Float)
    forecast_data: Mapped[Dict[str, Any]] = mapped_column(JSON)

    run: Mapped[Run] = relationship(back_populates="predictions")


class OptimizationPlan(Base):
    __tablename__ = "optimization_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(32))
    allocation_plan: Mapped[Dict[str, Any]] = mapped_column(JSON)
    cost_breakdown: Mapped[Dict[str, Any]] = mapped_column(JSON)

    run: Mapped[Run] = relationship(back_populates="plans")


_engine = None
_SessionLocal: Optional[sessionmaker[Session]] = None


def _db_url_from_cfg(cfg: Dict[str, Any]) -> Optional[str]:
    db_cfg = (cfg or {}).get("database") or {}
    url = db_cfg.get("url")
    if url:
        return url
    # 允许环境变量覆盖（更易于部署）
    env_url = os.getenv("APP_DB_URL") or os.getenv("DATABASE_URL")
    return env_url


def init_db(cfg: Dict[str, Any]) -> None:
    global _engine, _SessionLocal
    if _engine is not None:
        return
    db_cfg = (cfg or {}).get("database") or {}
    enabled = bool(db_cfg.get("enabled", False))
    if not enabled:
        logger.info("数据库未启用，跳过初始化")
        return
    url = _db_url_from_cfg(cfg)
    if not url:
        logger.warning("未找到数据库连接串（database.url 或 APP_DB_URL），跳过初始化")
        return
    pool_size = int(db_cfg.get("pool_size", 5))
    echo = bool(db_cfg.get("echo", False))
    logger.info(f"初始化数据库连接：{url} (pool_size={pool_size}, echo={echo})")
    _engine = create_engine(url, pool_size=pool_size, echo=echo, future=True)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    Base.metadata.create_all(bind=_engine)
    logger.info("数据库表已创建/更新")


def get_session() -> Session:
    if _SessionLocal is None:
        raise RuntimeError("数据库未初始化，请先调用 init_db(cfg)")
    return _SessionLocal()


def save_full_result(
    cfg: Dict[str, Any],
    predictions: Optional[Dict[str, Any]],
    optimization_result: Dict[str, Any],
    forecast_days: Optional[int] = None,
    sales_data_path: Optional[str] = None,
    inventory_data_path: Optional[str] = None,
) -> Optional[int]:
    """保存一次完整流程的结果到数据库。

    返回 run_id；如果数据库未启用或配置不完整，返回 None。
    """
    session = None  # 初始化session变量，避免未绑定错误
    try:
        init_db(cfg)
        if _SessionLocal is None:
            return None
        session = get_session()
        # 汇总预测总量与成本
        total_forecast = 0.0
        for city, pred in (predictions or {}).items():
            try:
                total_forecast += float(pred.get("total_forecast", 0.0) or 0.0)
            except Exception:
                pass

        total_cost = None
        try:
            cb = optimization_result.get("cost_breakdown", {})
            total_cost = float(cb.get("total_cost")) if cb and cb.get("total_cost") is not None else None
        except Exception:
            total_cost = None

        run = Run(
            status=str(optimization_result.get("status", "success")),
            forecast_days=int(forecast_days or 0),
            sales_data_path=sales_data_path or None,
            inventory_data_path=inventory_data_path or None,
            total_forecast=total_forecast or None,
            total_cost=total_cost,
        )
        session.add(run)
        session.flush()  # 获取 run.id

        # 保存预测
        for city, pred in (predictions or {}).items():
            try:
                fd = pred.get("forecast")
                if fd is not None and hasattr(fd, "to_dict"):
                    # pandas.DataFrame - 确保fd不为None再进行下标访问
                    forecast_records = fd[["ds", "yhat"]].to_dict("records")
                elif isinstance(fd, list):
                    forecast_records = fd
                else:
                    forecast_records = []
                session.add(
                    Prediction(
                        run_id=run.id,
                        city=str(city),
                        total_forecast=float(pred.get("total_forecast", 0.0) or 0.0),
                        daily_average=float(pred.get("daily_average", 0.0) or 0.0),
                        forecast_data=forecast_records,
                    )
                )
            except Exception as e:
                logger.warning(f"保存预测失败 {city}: {e}")

        # 保存调配方案
        try:
            session.add(
                OptimizationPlan(
                    run_id=run.id,
                    status=str(optimization_result.get("status", "unknown")),
                    allocation_plan=optimization_result.get("allocation_plan", {}) or {},
                    cost_breakdown=optimization_result.get("cost_breakdown", {}) or {},
                )
            )
        except Exception as e:
            logger.warning(f"保存调配方案失败: {e}")

        session.commit()
        logger.info(f"结果已写入数据库，run_id={run.id}")
        return run.id
    except Exception as e:
        logger.error(f"写入数据库失败: {e}")
        if session is not None:  # 确保session已绑定再进行回滚
            try:
                session.rollback()
            except Exception:
                pass
        return None