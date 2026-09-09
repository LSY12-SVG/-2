#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
和风天气API调试脚本
用于测试API调用并查看详细错误信息
"""

import requests
import json

# API配置
API_KEY = "48255428ef26478d8e1cfcebd391ed79"
BASE_URL = "https://devapi.qweather.com"
LOCATION_ID = "101250101"  # 长沙市

def test_api_call():
    """测试API调用"""
    print("🔍 测试和风天气API调用")
    print(f"API密钥: {API_KEY}")
    print(f"基础URL: {BASE_URL}")
    print(f"城市ID: {LOCATION_ID}")
    
    # 构建请求URL
    url = f"{BASE_URL}/v7/weather/3d"
    params = {
        'location': LOCATION_ID,
        'key': API_KEY,
        'lang': 'zh',
        'unit': 'm'
    }
    
    print(f"\n📡 请求URL: {url}")
    print(f"📋 请求参数: {params}")
    
    try:
        # 发送请求
        response = requests.get(url, params=params, timeout=10)
        
        print(f"\n📊 响应状态码: {response.status_code}")
        print(f"📋 响应头: {dict(response.headers)}")
        
        # 打印响应内容
        try:
            response_data = response.json()
            print(f"\n📄 响应内容:")
            print(json.dumps(response_data, indent=2, ensure_ascii=False))
            
            # 检查API响应状态
            if response_data.get('code') == '200':
                print("\n✅ API调用成功！")
                return True
            else:
                print(f"\n❌ API返回错误码: {response_data.get('code')}")
                print(f"错误信息: {response_data}")
                return False
                
        except json.JSONDecodeError:
            print(f"\n❌ 响应不是有效的JSON格式")
            print(f"原始响应: {response.text}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"\n❌ 请求失败: {e}")
        return False

def test_geo_api():
    """测试地理位置API"""
    print("\n\n🌍 测试地理位置API")
    
    url = "https://geoapi.qweather.com/v2/city/lookup"
    params = {
        'location': '长沙',
        'key': API_KEY
    }
    
    print(f"📡 请求URL: {url}")
    print(f"📋 请求参数: {params}")
    
    try:
        response = requests.get(url, params=params, timeout=10)
        print(f"\n📊 响应状态码: {response.status_code}")
        
        try:
            response_data = response.json()
            print(f"\n📄 响应内容:")
            print(json.dumps(response_data, indent=2, ensure_ascii=False))
            
            if response_data.get('code') == '200':
                print("\n✅ 地理位置API调用成功！")
                return True
            else:
                print(f"\n❌ 地理位置API返回错误码: {response_data.get('code')}")
                return False
                
        except json.JSONDecodeError:
            print(f"\n❌ 响应不是有效的JSON格式")
            print(f"原始响应: {response.text}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"\n❌ 请求失败: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("🔧 和风天气API调试工具")
    print("="*60)
    
    # 测试天气API
    weather_success = test_api_call()
    
    # 测试地理位置API
    geo_success = test_geo_api()
    
    print("\n" + "="*60)
    print("📋 测试结果总结:")
    print(f"天气API: {'✅ 成功' if weather_success else '❌ 失败'}")
    print(f"地理位置API: {'✅ 成功' if geo_success else '❌ 失败'}")
    print("="*60)