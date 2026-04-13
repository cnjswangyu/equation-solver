import json
import time
import requests

def get_llm_guess(history: list, iteration: int) -> float:
    if not history:
        prompt = "方程 x*sin(x)-ln(x+1)=2，求解x。只输出JSON格式：{\"x\": 数字}"
    else:
        history_str = "\n".join(f"x={x_val:.4f}, err={err:.4f}" for x_val, err in history)
        prompt = f"方程 x*sin(x)-ln(x+1)=2\n历史: {history_str}\n求x。只输出JSON: {{\"x\": 数字}}"
    
    print(f"[测试] 调用 LLM (结构化输出)...")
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
    print(f"[响应] {elapsed:.1f}秒")
    
    result = r.json()
    content = result.get("response", "")
    print(f"[原始] {repr(content)}")
    
    try:
        data = json.loads(content)
        new_x = float(data.get("x", 2.5))
        print(f"[解析] x = {new_x:.6f}")
        return max(0.01, min(new_x, 15))
    except:
        print("[解析] JSON解析失败，使用fallback")
        return 2.5


if __name__ == "__main__":
    print("测试 get_llm_guess with JSON output...")
    result = get_llm_guess([(2.0, -1.28)], 1)
    print(f"\n最终结果: {result}")
