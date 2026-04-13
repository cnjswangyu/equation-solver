import requests
import time

print("快速测试...")
t0 = time.time()

r = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "gemma4:26b-a4b-it-q4_K_M", "prompt": "解方程 x*sin(x)-ln(x+1)=2，直接输出数字7", "stream": False},
    timeout=300
)

print(f"耗时: {time.time()-t0:.1f}秒")
print("响应:", r.json().get("response", "")[:100])