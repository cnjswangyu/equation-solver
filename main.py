from typing import TypedDict, Optional
import math
import json
import time
import requests
from pydantic import BaseModel, Field, ValidationError


class LLMGuessResponse(BaseModel):
    """LLM返回的结构化猜测结果"""
    x: float = Field(description="猜测的x值")

class SolverResult(BaseModel):
    """求解器的最终结构化输出"""
    solution: float = Field(description="方程的解x")
    error: float = Field(description="最终误差")
    iterations: int = Field(description="迭代次数")
    converged: bool = Field(description="是否收敛")
    total_time: float = Field(description="总耗时秒数")
    history: list[list[float]] = Field(description="迭代历史[(x, error)]")

class SolverState(TypedDict):
    x: float
    error: float
    history: list
    iteration: int
    converged: bool
    start_time: float


def evaluate_error(x: float) -> float:
    # 定义域检查：x > -1 确保ln有意义
    if x <= -1:
        print(f"  [警告] x值 {x:.6f} 超出定义域，返回极大误差")
        return 1e10
    try:
        return x * math.sin(x) - math.log(x + 1) - 2
    except (ValueError, OverflowError) as e:
        print(f"  [错误] 计算误差失败: {str(e)}")
        return 1e10


def get_llm_guess(history: list, iteration: int) -> float:
    if not history:
        prompt = '''解方程 x*sin(x)-ln(x+1)=2。请输出JSON格式的结果，只返回JSON，不要其他内容，例如: {"x": 3.14}
要求x必须大于0，小于15。'''
    else:
        history_str = ", ".join(f"(x={x_val:.4f},误差={err:.4f})" for x_val, err in history)
        prompt = f'''解方程 x*sin(x)-ln(x+1)=2。历史尝试: {history_str}。你是顶尖聪明的数学家，擅长总结数字规律，请根据历史教训输出更好的猜测x值，解的有效位数可以很长，如果老是误差降不下去，可以比上一次猜测大一下偏移量，初始的猜测要尽量均匀的覆盖取值范围，只返回JSON格式，不要其他内容，例如: {{"x": 3.14}}
要求x必须大于0，小于15。'''
    
    print(f"  [LLM] 调用中... (迭代 {iteration})")
    t0 = time.time()
    
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "gemma4:26b-a4b-it-q4_K_M",
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=120
        )
        r.raise_for_status()
        
        content = r.json().get("response", "")
        elapsed = time.time() - t0
        print(f"  [LLM] 响应 {elapsed:.1f}秒: {content[:80]}...")
        
        # 尝试解析JSON
        try:
            llm_response = LLMGuessResponse.model_validate_json(content)
            new_x = llm_response.x
            print(f"  [LLM] 解析成功: x = {new_x:.6f}")
            # 范围限制，确保在有效范围
            bounded_x = max(0.01, min(new_x, 15.0))
            if bounded_x != new_x:
                print(f"  [LLM] 数值超出范围，已限制为: {bounded_x:.6f}")
            return bounded_x
        except ValidationError as e:
            print(f"  [LLM] JSON验证失败: {str(e)[:50]}")
            # 回退到正则解析
            import re
            nums = re.findall(r'-?\d+\.?\d*', content)
            if nums:
                new_x = float(nums[0])
                print(f"  [LLM] 正则解析成功: x = {new_x:.6f}")
                return max(0.01, min(new_x, 15.0))
    except requests.exceptions.RequestException as e:
        print(f"  [LLM] 请求失败: {str(e)[:50]}")
    
    print(f"  [LLM] 所有解析方式失败，使用fallback值")
    return 2.5


def solve_iteration(state: SolverState) -> SolverState:
    x = state["x"]
    error = evaluate_error(x)
    new_history = state["history"] + [[x, error]]
    new_iteration = state["iteration"] + 1
    
    elapsed = time.time() - state["start_time"]
    print(f"[{elapsed:.1f}s] 迭代 {new_iteration}: x={x:.6f}, error={error:.6f}")
    
    if abs(error) < 0.0001:
        print(f"  [完成] 收敛! x = {x:.6f}")
        return {
            "x": x,
            "error": error,
            "history": new_history,
            "iteration": new_iteration,
            "converged": True,
            "start_time": state["start_time"]
        }
    
    if new_iteration >= 100:
        print(f"  [停止] 达到最大迭代")
        return {
            "x": x,
            "error": error,
            "history": new_history,
            "iteration": new_iteration,
            "converged": False,
            "start_time": state["start_time"]
        }
    
    print(f"  [下一步] 请求 LLM...")
    new_x = get_llm_guess(history=new_history, iteration=new_iteration)
    print(f"  [结果] x = {new_x:.6f}")
    
    return {
        "x": new_x,
        "error": error,
        "history": new_history,
        "iteration": new_iteration,
        "converged": False,
        "start_time": state["start_time"]
    }


def main(output_json: bool = False):
    start_time = time.time()
    print("=" * 50)
    print("方程求解器 - 函数式 LangGraph + Ollama")
    print("方程: x*sin(x) - ln(x+1) = 2")
    print("=" * 50)
    
    initial_state: SolverState = {
        "x": 2.0,
        "error": 0.0,
        "history": [],
        "iteration": 0,
        "converged": False,
        "start_time": start_time
    }
    
    try:
        state = initial_state
        while not state["converged"] and state["iteration"] < 100:
            state = solve_iteration(state)
        
        result = state
        total_time = time.time() - start_time
        
        # 构造结构化结果
        solver_result = SolverResult(
            solution=result["x"],
            error=result["error"],
            iterations=result["iteration"],
            converged=result["converged"],
            total_time=total_time,
            history=result["history"]
        )
        
        print("\n" + "=" * 50)
        print(f"最终解: x = {solver_result.solution:.6f}")
        print(f"最终误差: {solver_result.error:.8f}")
        print(f"迭代次数: {solver_result.iterations}")
        print(f"总耗时: {solver_result.total_time:.1f}秒")
        print(f"收敛状态: {'成功' if solver_result.converged else '失败'}")
        print("=" * 50)
        
        # 输出结构化JSON
        if output_json:
            print("\n[结构化输出]")
            print(solver_result.model_dump_json(indent=2, ensure_ascii=False))
            
        return solver_result
        
    except Exception as e:
        print(f"\n[错误] 求解过程失败: {str(e)}")
        # 返回错误结果
        return SolverResult(
            solution=0.0,
            error=1e10,
            iterations=0,
            converged=False,
            total_time=time.time() - start_time,
            history=[]
        )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="方程求解器")
    parser.add_argument("--json", action="store_true", help="输出结构化JSON结果")
    args = parser.parse_args()
    main(output_json=args.json)