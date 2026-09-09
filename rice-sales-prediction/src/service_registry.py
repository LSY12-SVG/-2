from typing import Optional, List
from loguru import logger

try:
    import consul
except Exception:
    consul = None


class ConsulRegistrar:
    def __init__(self, host: str, port: int):
        if consul is None:
            raise RuntimeError('python-consul 未安装，无法进行服务注册')
        self.client = consul.Consul(host=host, port=port)
        self.service_id: Optional[str] = None

    def register_http(self, *, name: str, service_id: str, address: str, port: int,
                       health_url: str, tags: Optional[List[str]] = None) -> None:
        self.service_id = service_id
        logger.info(f"注册服务到Consul: name={name} id={service_id} {address}:{port}")
        # 避免直接依赖 consul.Check，使用字典形式以兼容类型检查
        check = {
            'http': health_url,
            'interval': '10s',
            'timeout': '3s',
        }
        self.client.agent.service.register(
            name=name,
            service_id=service_id,
            address=address,
            port=port,
            tags=tags or [],
            check=check,
        )
        logger.info('Consul注册成功，健康检查已启用')

    def deregister(self) -> None:
        if not self.service_id:
            return
        try:
            self.client.agent.service.deregister(self.service_id)
            logger.info(f"已从Consul注销服务: {self.service_id}")
        except Exception as e:
            logger.warning(f"注销服务失败: {e}")