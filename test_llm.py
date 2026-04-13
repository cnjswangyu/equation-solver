import time
from langchain_ollama import ChatOllama

llm = ChatOllama(model="gemma4:26b-a4b-it-q4_K_M", base_url="http://localhost:11434")

print("开始流式调用...")
t0 = time.time()
full_content = ""
for i, chunk in enumerate(llm.stream("解方程 x*sin(x)-ln(x+1)=2，请直接给出一个猜测值")):
    print(f"Chunk {i}: {chunk}")
    if hasattr(chunk, 'content'):
        full_content += chunk.content or ""
    elif isinstance(chunk, str):
        full_content += chunk
print(f"总耗时: {time.time() - t0:.1f}秒")
print(f"完整内容: {full_content}")