from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, REGISTRY
from loguru import logger
import time
import os
import yaml
try:
    from .circuit_breaker import hefeng_breaker
except ImportError:
    from circuit_breaker import hefeng_breaker

# 配置与治理扩展（相对导入优先，失败时采用顶层导入）
try:
    from .config_manager import config_manager
except ImportError:
    from config_manager import config_manager

try:
    from .logging_setup import apply_from_config as apply_logging_from_config
except ImportError:
    from logging_setup import apply_from_config as apply_logging_from_config

try:
    from .observability import setup_tracing, setup_sentry
except ImportError:
    from observability import setup_tracing, setup_sentry

try:
    from .rate_limit import apply_rate_limit
except ImportError:
    from rate_limit import apply_rate_limit

try:
    from .service_registry import ConsulRegistrar
except ImportError:
    from service_registry import ConsulRegistrar


APP_START_TIME = time.time()
app = FastAPI(title="Rice Sales System Health & Metrics")

# 应用启动前配置日志（允许JSON结构化输出）
apply_logging_from_config(config_manager.get())

# 追踪与错误聚合（OpenTelemetry & Sentry）
setup_tracing(app, config_manager.get())
setup_sentry(app, config_manager.get())

# 速率限制中间件（单实例内存实现）
apply_rate_limit(app, config_manager.get())

# 启动Consul配置轮询（若启用）
try:
    config_manager.start_consul_polling()
except Exception as e:
    logger.warning(f"启动Consul配置轮询失败: {e}")

# 可选：注册到Consul服务注册中心
_registrar = None
try:
    cfg = config_manager.get()
    consul_cfg = (cfg.get('consul') or {})
    if consul_cfg.get('enabled', False) and consul_cfg.get('registry', {}).get('enabled', True):
        host = consul_cfg.get('host', '127.0.0.1')
        port = int(consul_cfg.get('port', 8500))
        name = consul_cfg.get('service_name', 'rice-sales-api')
        service_id = consul_cfg.get('service_id', f"{name}-local")
        bind_addr = consul_cfg.get('service_address', '127.0.0.1')
        bind_port = int(consul_cfg.get('service_port', 8000))
        tags = consul_cfg.get('tags', ['fastapi', 'health'])
        health_url = consul_cfg.get('health_url', f"http://{bind_addr}:{bind_port}/health")
        _registrar = ConsulRegistrar(host=host, port=port)
        _registrar.register_http(
            name=name,
            service_id=service_id,
            address=bind_addr,
            port=bind_port,
            health_url=health_url,
            tags=tags,
        )
except Exception as e:
    logger.warning(f"Consul服务注册失败: {e}")


def _load_config():
    try:
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_path = os.path.join(root_dir, "config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.warning(f"加载配置失败: {e}")
        return {}


@app.get("/health")
def health():
    cfg = _load_config()
    hefeng_cfg = cfg.get("hefeng", {}) if isinstance(cfg, dict) else {}
    api_key_present = bool(hefeng_cfg.get("api_key"))
    status = "ok" if api_key_present else "degraded"
    cb_status = hefeng_breaker.get_status()
    payload = {
        "status": status,
        "uptime_seconds": round(time.time() - APP_START_TIME, 3),
        "components": {
            "hefeng_api_key": api_key_present,
            "metrics_registry": True,
            "weather_circuit_breaker": cb_status,
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }
    return JSONResponse(payload)


@app.get("/metrics")
def metrics():
    data = generate_latest(REGISTRY)
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


logger.info("API服务已就绪，提供 /health 与 /metrics 端点")

# 应用关闭时注销服务注册
@app.on_event("shutdown")
async def _on_shutdown():
    try:
        if _registrar:
            _registrar.deregister()
    except Exception as e:
        logger.warning(f"关闭时注销失败: {e}")