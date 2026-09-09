# 和风天气API Host配置说明

## 问题原因

根据测试结果，当前出现403错误的原因是：**和风天气现在使用专用的API Host，每个开发者账户都有独立的API域名**。

传统的共享域名（如 `devapi.qweather.com`、`api.qweather.com`）将在2026年逐步停用，现在需要使用专用的API Host。

## 如何获取您的专用API Host

### 步骤1：登录和风天气控制台
1. 访问：https://console.qweather.com/
2. 使用您的账号登录

### 步骤2：查看API Host
1. 登录后，进入 **控制台 - 设置**
2. 在设置页面中找到 **API Host** 部分
3. 您的专用API Host格式类似：`abc1234xyz.def.qweatherapi.com`

## 配置方法

### 方法1：更新config.yaml文件
```yaml
weather:
  api_key: "48255428ef26478d8e1cfcebd391ed79"
  base_url: "https://您的专用API_Host"  # 替换为您的专用域名
  timeout: 10
```

### 方法2：更新weather_service.py文件
在 `WeatherService` 类的构造函数中，将 `base_url` 参数更新为您的专用API Host。

## API调用示例

使用专用API Host后，API调用格式如下：

```python
# 实时天气
url = "https://您的专用API_Host/v7/weather/now"
params = {
    "location": "101250101",  # 长沙LocationID
    "key": "48255428ef26478d8e1cfcebd391ed79"
}

# 天气预报
url = "https://您的专用API_Host/v7/weather/3d"
params = {
    "location": "101250101",
    "key": "48255428ef26478d8e1cfcebd391ed79"
}
```

## 认证方式

和风天气支持两种认证方式：

### 1. API KEY（URL参数方式）
```python
params = {"key": "您的API_KEY"}
```

### 2. API KEY（Header方式）
```python
headers = {"X-QW-Api-Key": "您的API_KEY"}
```

## 重要提醒

1. **每个开发者的API Host都是独一无二的**
2. **API Host是认证过程的一部分**，即使API密钥泄露，攻击者也无法在不知道API Host的情况下请求数据
3. **请尽快从传统共享域名切换到专用API Host**，以确保更高的安全性

## 下一步操作

1. 请登录和风天气控制台获取您的专用API Host
2. 更新配置文件中的 `base_url`
3. 重新运行测试脚本验证配置

获取到专用API Host后，请告知我，我将帮您更新配置文件。