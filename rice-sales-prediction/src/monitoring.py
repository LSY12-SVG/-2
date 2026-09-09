from typing import Optional
from prometheus_client import Counter, Histogram, Gauge, start_http_server
from loguru import logger

_server_started = False

# 指标定义
pipeline_runs_total = Counter(
    'pipeline_runs_total', 'Full prediction + optimization pipeline runs', ['status']
)

prediction_duration_seconds = Histogram(
    'prediction_duration_seconds', 'Prediction duration per city (seconds)', ['city']
)

optimization_duration_seconds = Histogram(
    'optimization_duration_seconds', 'Allocation optimization duration (seconds)'
)

weather_api_requests_total = Counter(
    'weather_api_requests_total', 'Weather API requests', ['city', 'status']
)

weather_api_request_duration_seconds = Histogram(
    'weather_api_request_duration_seconds', 'Weather API request duration (seconds)', ['city']
)

shortage_alerts_total = Counter(
    'shortage_alerts_total', 'Shortage alerts counted from optimization result', ['city', 'severity']
)

system_health = Gauge(
    'system_health', 'System health status (1=ok, 0=error)'
)

# 熔断器相关指标
weather_breaker_open_total = Counter(
    'weather_breaker_open_total', 'Times weather circuit breaker was opened'
)

weather_breaker_state = Gauge(
    'weather_breaker_state', 'Weather circuit breaker state (0=closed, 1=open, 2=half_open)'
)


def start_metrics_server(port: int = 8001) -> None:
    """启动Prometheus指标HTTP服务（仅启动一次）"""
    global _server_started
    if _server_started:
        return
    try:
        start_http_server(port)
        _server_started = True
        logger.info(f"Prometheus指标服务已启动: http://localhost:{port}/metrics")
    except Exception as e:
        logger.warning(f"启动Prometheus指标服务失败: {e}")


def inc_pipeline_run(status: str) -> None:
    pipeline_runs_total.labels(status=status).inc()


def observe_prediction(city: str, seconds: float) -> None:
    prediction_duration_seconds.labels(city=city).observe(seconds)


def observe_optimization(seconds: float) -> None:
    optimization_duration_seconds.observe(seconds)


def inc_shortage(city: str, severity: str = 'critical') -> None:
    shortage_alerts_total.labels(city=city, severity=severity).inc()


def record_weather_api(city: str, status: str, duration_seconds: Optional[float] = None) -> None:
    weather_api_requests_total.labels(city=city, status=status).inc()
    if duration_seconds is not None:
        weather_api_request_duration_seconds.labels(city=city).observe(duration_seconds)


def record_breaker_state(state: int) -> None:
    """记录熔断器状态到Gauge"""
    try:
        weather_breaker_state.set(state)
    except Exception:
        pass


def inc_breaker_open() -> None:
    """累计熔断打开次数"""
    try:
        weather_breaker_open_total.inc()
    except Exception:
        pass