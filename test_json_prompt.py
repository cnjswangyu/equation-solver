import json
import time
import requests

def test_json_prompt(prompt):
    print(f"[测试] prompt: {prompt[:50]}...")
    t0 = time.time()
    
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "gemma4:26b-a4b-it-q4_K_M",
            "prompt": prompt,
            "format": "json",
            "stream": False
        },
        timeout=300
    )
    
    elapsed = time.time() - t0
    content = r.json().get("response", "")
    print(f"[响应] {elapsed:.1f}秒: {content}")
    
    try:
        data = json.loads(content)
        print(f"[解析成功] x = {data.get('x')}")
        return data.get("x")
    except Exception as e:
        print(f"[解析失败] {e}")
        return None


# 测试不同的 prompt
print("=== 测试1: 简单直接 ===")
test_json_prompt('{"x": 5}')

print("\n=== 测试2: 解释方程 ===")
test_json_prompt('解方程 x*sin(x)-ln(x+1)=2，输出 {"x": 你猜的数字}')

print("\n=== 测试3: 英文 ===")
test_json_prompt('Solve x*sin(x)-ln(x+1)=2. Output JSON: {"x": your_guess}')

print("\n=== 测试4: 强调只输出JSON ===")
test_json_prompt('直接输出 {"x": 5}')

print("\n=== 测试5: 用英语数字 ===")
test_json_prompt('Output only {"x": 7}')