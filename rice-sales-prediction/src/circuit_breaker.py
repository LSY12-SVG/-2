import time
from dataclasses import dataclass
from typing import Deque, Optional, Dict, Any
from collections import deque
from loguru import logger

try:
    from .monitoring import record_breaker_state, inc_breaker_open
except Exception:
    # 允许在无监控时正常工作
    def record_breaker_state(state: int) -> None:
        pass

    def inc_breaker_open() -> None:
        pass


STATE_CLOSED = 0
STATE_OPEN = 1
STATE_HALF_OPEN = 2


@dataclass
class BreakerConfig:
    failure_rate_threshold: float = 0.5  # 50%
    window_size: int = 20                # 统计窗口大小
    min_requests: int = 10               # 达到最小请求数后才触发判定
    sleep_window_seconds: int = 30       # 打开熔断后持续时间
    half_open_max_calls: int = 1         # 半开探测允许的请求数
    retry_max_retries: int = 2           # 最大重试次数
    retry_backoff_base: float = 0.5      # 指数退避基准秒


class CircuitBreaker:
    def __init__(self, name: str, cfg: Optional[BreakerConfig] = None):
        self.name = name
        self.cfg = cfg or BreakerConfig()
        self.state: int = STATE_CLOSED
        self._history: Deque[bool] = deque(maxlen=self.cfg.window_size)
        self._open_until: float = 0.0
        self._half_open_calls: int = 0
        self._last_change_ts: float = time.time()
        record_breaker_state(self.state)

    def allow_request(self) -> bool:
        now = time.time()
        if self.state == STATE_OPEN:
            if now >= self._open_until:
                # 切换到半开，允许探测请求
                self.state = STATE_HALF_OPEN
                self._half_open_calls = 0
                self._last_change_ts = now
                record_breaker_state(self.state)
                logger.warning(f"熔断器[{self.name}]进入半开状态，允许探测请求")
                return True
            # 快速失败
            return False
        if self.state == STATE_HALF_OPEN:
            # 允许限定数量的探测请求
            if self._half_open_calls < self.cfg.half_open_max_calls:
                self._half_open_calls += 1
                return True
            return False
        # CLOSED 状态允许请求
        return True

    def on_success(self) -> None:
        self._history.append(True)
        if self.state == STATE_HALF_OPEN:
            # 半开成功，关闭熔断
            self.state = STATE_CLOSED
            self._last_change_ts = time.time()
            record_breaker_state(self.state)
            logger.info(f"熔断器[{self.name}]半开探测成功，切换为关闭状态")
        else:
            # 正常成功，维持关闭
            self._evaluate()

    def on_failure(self) -> None:
        now = time.time()
        self._history.append(False)
        if self.state == STATE_HALF_OPEN:
            # 半开失败，重新打开熔断
            self.state = STATE_OPEN
            self._open_until = now + self.cfg.sleep_window_seconds
            self._last_change_ts = now
            record_breaker_state(self.state)
            inc_breaker_open()
            logger.warning(f"熔断器[{self.name}]半开探测失败，再次打开，持续{self.cfg.sleep_window_seconds}s")
            return
        # CLOSED 状态下根据失败率评估是否打开
        self._evaluate()

    def _evaluate(self) -> None:
        # 在关闭状态下，如果达到请求量且失败率超过阈值，则打开熔断
        if self.state != STATE_CLOSED:
            return
        total = len(self._history)
        if total < self.cfg.min_requests:
            return
        failures = sum(1 for x in self._history if not x)
        failure_rate = failures / float(total)
        if failure_rate >= self.cfg.failure_rate_threshold:
            now = time.time()
            self.state = STATE_OPEN
            self._open_until = now + self.cfg.sleep_window_seconds
            self._last_change_ts = now
            record_breaker_state(self.state)
            inc_breaker_open()
            logger.warning(
                f"熔断器[{self.name}]打开: 失败率={failure_rate:.2f}, 窗口={total}, 持续={self.cfg.sleep_window_seconds}s")

    def get_status(self) -> Dict[str, Any]:
        total = len(self._history)
        failures = sum(1 for x in self._history if not x)
        failure_rate = (failures / float(total)) if total > 0 else 0.0
        remaining_open = max(0.0, self._open_until - time.time()) if self.state == STATE_OPEN else 0.0
        mapping = {STATE_CLOSED: 'closed', STATE_OPEN: 'open', STATE_HALF_OPEN: 'half_open'}
        return {
            'name': self.name,
            'state': mapping.get(self.state, 'unknown'),
            'window_size': self.cfg.window_size,
            'min_requests': self.cfg.min_requests,
            'failure_rate_threshold': self.cfg.failure_rate_threshold,
            'history_count': total,
            'failure_rate': round(failure_rate, 3),
            'open_until': self._open_until if self.state == STATE_OPEN else None,
            'remaining_open_seconds': round(remaining_open, 3),
            'last_change_ts': self._last_change_ts,
            'retry': {
                'max_retries': self.cfg.retry_max_retries,
                'backoff_base': self.cfg.retry_backoff_base,
            },
        }


# 建立一个项目级的熔断器单例，用于和风天气API
hefeng_breaker = CircuitBreaker(name='hefeng_weather_api')