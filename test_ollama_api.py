import requests
import json

url = "http://localhost:11434/api/generate"
data = {
    "model": "gemma4:26b-a4b-it-q4_K_M",
    "prompt": "解方程 x*sin(x)-ln(x+1)=2，给出一个猜测值",
    "stream": True
}

print("开始流式调用 Ollama API...")
response = requests.post(url, json=data, stream=True, timeout=120)

full_content = ""
for i, line in enumerate(response.iter_lines()):
    if line:
        try:
            chunk = json.loads(line)
            content = chunk.get("response", "")
            print(f"[{i}] {content}", end="", flush=True)
            full_content += content
        except:
            pass

print(f"\n\n完整内容: {full_content}")