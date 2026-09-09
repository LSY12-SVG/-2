# 服务治理与可观测性指南（Python 生态）

## 注册中心：Consul

- 安装并启动 Consul（开发环境可用 `consul agent -dev`）。
- 配置 `config.yaml` 中的 `consul` 段：
  - `enabled: true`
  - `host`, `port` 指向 Consul。
  - `registry.enabled: true` 开启服务注册。
- API 服务启动后会注册自身，并使用 `/health` 提供健康检查。

## 配置中心：Consul KV

- 在 Consul KV 新建键 `app/config.yaml`，填入 YAML 内容。
- 设定 `config.yaml` 中 `consul.enabled: true` 与 `config_key: app/config.yaml`。
- 运行时将每隔 `poll_interval_seconds` 自动拉取并生效（本地配置为默认，远程覆盖）。

## 网关与治理：Envoy / NGINX

- Envoy：使用 `ops/envoy.yaml` 启动，监听 `8080`，转发到本地 FastAPI `8000`，已启用健康检查与重试、简单熔断阈值。
- NGINX：使用 `ops/nginx.conf` 反向代理，提供限流（60 req/min/IP）与超时设置。

## 链路追踪与错误聚合

- OpenTelemetry：在 `config.yaml` 设置 `otel.enabled: true` 与 `endpoint`（例如 `http://localhost:4318/v1/traces`）。
- Sentry：设置 `sentry.enabled: true` 与 `dsn` 等参数。服务会自动注入 ASGI 中间件。

## 日志聚合

- 将 `config.yaml` 的 `logging.json: true` 启用 JSON 结构化日志；再接入 ELK/EFK 或 Loki+Grafana 收集。
- 日志位置：`logs/app.log`（轮转与保留策略已配置）。

## 运行路径建议

1) `pip install -r requirements.txt`
2) 启动 Prometheus metrics：应用内部自动启动或通过 `/metrics` 暴露。
3) 启动 FastAPI：`uvicorn src.api_server:app --host 0.0.0.0 --port 8000`
4) 可选：通过 Envoy/NGINX 暴露入口：监听 `8080` 转发到 `8000`。
5) Consul 启用后将自动注册服务并轮询 KV 配置。

## 注意事项

- 速率限制中间件为内存实现，适合单实例；生产建议使用网关层限流或 Redis/分布式方案。
- Consul/OTLP/Sentry 未启用时，代码会安全降级，依赖缺失也不会阻塞启动（记录日志并跳过功能）。