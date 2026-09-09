from loguru import logger
import os
from typing import Dict, Any


def setup_logging(json_enabled: bool = False, log_level: str = 'INFO') -> None:
    # 清理默认 handler
    logger.remove()
    # 控制台输出
    _ = logger.add(
        sink=lambda msg: print(msg, end=''),
        level=log_level,
        serialize=json_enabled,
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )
    # 文件轮转输出
    log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    _ = logger.add(
        os.path.join(log_dir, 'app.log'),
        level=log_level,
        rotation='10 MB',
        retention='7 days',
        serialize=json_enabled,
        enqueue=True,
    )


def apply_from_config(cfg: Dict[str, Any]) -> None:
    lg = (cfg.get('logging') or {})
    json_enabled = bool(lg.get('json', False))
    level = str(lg.get('level', 'INFO')).upper()
    setup_logging(json_enabled=json_enabled, log_level=level)