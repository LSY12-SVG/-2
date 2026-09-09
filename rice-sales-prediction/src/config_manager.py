import os
import threading
import time
from typing import Any, Dict, Optional, Callable
from loguru import logger
import yaml

try:
    import consul


except Exception:
    consul = None  # 可选依赖


class ConfigManager:
    """统一配置中心管理

    1) 加载本地 config.yaml
    2) 环境变量覆盖（前缀 APP_）
    3) 可选从 Consul KV 拉取并轮询更新
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self._config: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._callbacks: list[Callable[[Dict[str, Any]], None]] = []
        self._poll_thread: Optional[threading.Thread] = None

    def load(self) -> Dict[str, Any]:
        cfg_path = os.path.join(self.root_dir, 'config.yaml')
        try:
            with open(cfg_path, 'r', encoding='utf-8') as f:
                base = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"读取本地配置失败: {e}")
            base = {}

        merged = self._apply_env_overrides(base)
        with self._lock:
            self._config = merged
        return merged

    def start_consul_polling(self) -> None:
        cfg = self.get()
        consul_cfg = (cfg.get('consul') or {})
        if not consul_cfg.get('enabled', False):
            logger.info('Consul 未启用，跳过配置轮询')
            return
        if consul is None:
            logger.warning('未安装 python-consul，无法启用Consul配置轮询')
            return
        key = consul_cfg.get('config_key', 'app/config.yaml')
        host = consul_cfg.get('host', '127.0.0.1')
        port = int(consul_cfg.get('port', 8500))
        interval = float(consul_cfg.get('poll_interval_seconds', 15))

        client = consul.Consul(host=host, port=port)
        logger.info(f"启动Consul配置轮询: {host}:{port} key={key} interval={interval}s")

        def _poll():
            last_index = None
            while not self._stop_event.is_set():
                try:
                    idx, data = client.kv.get(key)
                    if data and (last_index is None or idx != last_index):
                        last_index = idx
                        raw = data.get('Value') or b''
                        try:
                            remote_cfg = yaml.safe_load(raw.decode('utf-8')) or {}
                        except Exception:
                            remote_cfg = {}
                        with self._lock:
                            # 合并远程配置为优先级更高的覆盖
                            merged = {**self._config, **remote_cfg}
                            self._config = merged
                        for cb in self._callbacks:
                            try:
                                cb(self._config)
                            except Exception as e:
                                logger.warning(f"配置回调执行失败: {e}")
                        logger.info('Consul配置已刷新并生效')
                except Exception as e:
                    logger.warning(f"拉取Consul配置失败: {e}")
                time.sleep(interval)

        self._poll_thread = threading.Thread(target=_poll, daemon=True)
        self._poll_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._poll_thread:
            self._poll_thread.join(timeout=3)

    def on_change(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        self._callbacks.append(cb)

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._config)

    def _apply_env_overrides(self, base: Dict[str, Any]) -> Dict[str, Any]:
        overrides = {}
        for k, v in os.environ.items():
            if not k.startswith('APP_'):
                continue
            # 例如 APP_HEFENG_API_KEY → {'hefeng': {'api_key': '...'}} 简化为顶层键覆盖
            key = k[4:].lower()
            overrides[key] = v
        merged = {**base, **overrides}
        return merged


# 全局单例
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_manager = ConfigManager(root_dir=_ROOT)
config_manager.load()