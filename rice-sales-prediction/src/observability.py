from loguru import logger
from typing import Any, Dict

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.requests import RequestsInstrumentor
except Exception:
    trace = None
    Resource = None
    TracerProvider = None
    BatchSpanProcessor = None
    OTLPSpanExporter = None
    ConsoleSpanExporter = None
    FastAPIInstrumentor = None
    RequestsInstrumentor = None

try:
    import sentry_sdk
    from sentry_sdk.integrations.asgi import SentryAsgiMiddleware
except Exception:
    sentry_sdk = None
    SentryAsgiMiddleware = None


def setup_tracing(app: Any, cfg: Dict[str, Any]) -> None:
    otel_cfg = (cfg.get('otel') or {})
    enabled = bool(otel_cfg.get('enabled', False))
    if not enabled:
        logger.info('OpenTelemetry 未启用')
        return
    if TracerProvider is None or trace is None or Resource is None or BatchSpanProcessor is None:
        logger.warning('未安装或导入 OpenTelemetry 依赖，无法启用追踪')
        return

    service_name = str(otel_cfg.get('service_name', 'fastapi-app'))
    endpoint = str(otel_cfg.get('endpoint', '')).strip()

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    trace.set_tracer_provider(provider)

    exporter = None
    if endpoint and OTLPSpanExporter is not None:
        exporter = OTLPSpanExporter(endpoint=endpoint)
        logger.info(f'OTLP 导出启用: {endpoint}')
    elif ConsoleSpanExporter is not None:
        exporter = ConsoleSpanExporter()
        logger.info('使用控制台导出 Span（演示用途）')
    else:
        logger.warning('没有可用的 Span 导出器，跳过追踪初始化')
        return

    span_processor = BatchSpanProcessor(exporter)
    provider.add_span_processor(span_processor)

    try:
        if FastAPIInstrumentor is not None:
            FastAPIInstrumentor().instrument_app(app)
        if RequestsInstrumentor is not None:
            RequestsInstrumentor().instrument()
        logger.info('FastAPI 与 requests 已注入追踪')
    except Exception as e:
        logger.warning(f"OpenTelemetry 注入失败: {e}")


def setup_sentry(app: Any, cfg: Dict[str, Any]) -> None:
    s_cfg = (cfg.get('sentry') or {})
    if not s_cfg.get('enabled', False):
        logger.info('Sentry 未启用')
        return
    if sentry_sdk is None:
        logger.warning('未安装 sentry-sdk，无法启用错误聚合')
        return
    dsn = s_cfg.get('dsn')
    environment = s_cfg.get('environment', 'dev')
    traces_sample_rate = float(s_cfg.get('traces_sample_rate', 0.1))
    sentry_sdk.init(dsn=dsn, environment=environment, traces_sample_rate=traces_sample_rate)
    logger.info('Sentry 已初始化')
    if SentryAsgiMiddleware:
        app.add_middleware(SentryAsgiMiddleware)
        logger.info('Sentry ASGI 中间件已启用')