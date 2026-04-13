import requests
import json

url = "http://localhost:11434/api/generate"
data = {
    "model": "gemma4:26b-a4b-it-q4_K_M",
    "prompt": "说一个字",
    "stream": False
}

print("非流式测试...")
r = requests.post(url, json=data, timeout=120)
print(r.json())