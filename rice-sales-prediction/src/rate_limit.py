import time
from typing import Dict, Tuple, Any, Callable, Awaitable
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.requests import Request
from starlette.responses import Response


class SimpleRateLimiter(BaseHTTPMiddleware):
    """简单速率限制中间件（内存级，适合单实例）

    - 限制每 IP 每窗口请求数
    - 窗口滑动：按固定窗口，简单实现
    """

    def __init__(self, app: Any, max_requests: int = 60, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests: int = int(max_requests)
        self.window_seconds: int = int(window_seconds)
        self._store: Dict[str, Tuple[int, int]] = {}

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        client_ip = request.client.host if request.client else 'unknown'
        now = int(time.time())
        window_start = now - (now % self.window_seconds)
        count, w_start = self._store.get(client_ip, (0, window_start))
        if w_start != window_start:
            count = 0
            w_start = window_start
        count += 1
        self._store[client_ip] = (count, w_start)

        if count > self.max_requests:
            logger.debug(f"速率限制: ip={client_ip} 超过 {self.max_requests}/{self.window_seconds}s")
            return JSONResponse(
                status_code=429,
                content={
                    'code': 429,
                    'message': 'Too Many Requests',
                    'limit': self.max_requests,
                    'window_seconds': self.window_seconds,
                },
            )
        return await call_next(request)


def apply_rate_limit(app: Any, cfg: Dict[str, Any]) -> None:
    rl = (cfg.get('rate_limit') or {})
    if not rl.get('enabled', False):
        return
    max_requests = int(rl.get('max_requests', 60))
    window_seconds = int(rl.get('window_seconds', 60))
    app.add_middleware(SimpleRateLimiter, max_requests=max_requests, window_seconds=window_seconds)