"""
E2HQA批量生成主脚本
从输入JSONL文件读取QA对，生成E2HQA样本并保存
"""
import os
import json
import random
import argparse
import threading
import time
from typing import List, Set, Optional, Dict, Any
from tqdm import tqdm
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from llm_utils import build_llm_client, _detect_model_type

load_dotenv()


def process_sample(
    seed_path: str,
    llm_client: Optional[Any],
    model: str,
    max_retries: int,
    max_search_iterations: int,
    proxies: Optional[Dict] = None,
    visited_file: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    处理单个样本
    
    Args:
        seed_path: 特定子领域的文件路径
        llm_client: LLM客户端
        model: 用于生成的模型
        max_retries: 最大重试次数
        max_search_iterations: 最大搜索迭代次数
        proxies: 代理配置
    
    Returns:
        处理后的样本字典，如果失败则返回None
    """
    with open(seed_path, "r", encoding="utf-8") as f:
        seed_dict = json.load(f)

    #原文件是计数器格式，按value的频数作为概率随机抽取一个key作为seed
    seed = random.choices(list(seed_dict.keys()), weights=list(seed_dict.values()))[0]

    # 导入生成器模块
    if _detect_model_type(model) == 'anthropic':
        from e2hqa_generator_v2_claude import generate_e2hqa_sample
    elif _detect_model_type(model) == 'openai':
        from e2hqa_generator_gemini_image import generate_e2hqa_sample
    else:
        # 默认使用 gemini 版本
        from e2hqa_generator_gemini_image import generate_e2hqa_sample
    
    # 生成E2HQA样本
    sample = None
    for attempt in range(max_retries):
        try:
            sample = generate_e2hqa_sample(
                seed=seed,
                llm_client=llm_client,
                model=model,
                proxies=proxies,
                max_search_iterations=max_search_iterations,
                visited_file=visited_file,
            )
            break
        except Exception as e:
            print(f"[ERROR] Generation failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
            else:
                return None
    
    if not sample:
        return None
        
    sample["seed"] = seed
    return sample


def build_argparser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    p = argparse.ArgumentParser(
        prog="generate_e2hqa",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Generate E2HQA samples from seed file, designing professional visual questions"
    )
    p.add_argument("--seed", required=True, type=str, help="Seed file path (JSON format with domain counters)")
    p.add_argument("--output-data", required=True, type=str, help="Output JSONL file for data (image_url, question, answer) - append mode")
    p.add_argument("--output-trace", required=True, type=str, help="Output JSONL file for trace (conversation history, tool calls, etc.) - append mode")
    p.add_argument("--openai-api-key", default=os.getenv("OPENAI_API_KEY"), type=str, help="API key (will auto-detect ANTHROPIC_API_KEY for Claude models)")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "claude-3-5-sonnet-20241022"), type=str)
    p.add_argument("--max-workers", default=10, type=int, help="Number of parallel workers")
    p.add_argument("--future-timeout-sec", default=600, type=float, help="Timeout for each sample")
    p.add_argument("--max-retries", default=5, type=int, help="Max retries per sample")
    p.add_argument("--num-samples", default=1, type=int, help="Number of samples to generate")
    p.add_argument("--max-search-iterations", default=10, type=int, help="Max search iterations per sample")
    p.add_argument("--google-api-key", default=os.getenv("GOOGLE_API_KEY"), type=str)
    p.add_argument("--google-cse-cx", default=os.getenv("GOOGLE_CSE_CX"), type=str)
    p.add_argument("--visited", default=None, type=str, help="Visited URLs file path (one URL per line)")
    return p


def main():
    """主函数"""
    args = build_argparser().parse_args()
    
    # 检查必要的环境变量
    if not args.openai_api_key:
        print("[ERROR] API key is required (set OPENAI_API_KEY or ANTHROPIC_API_KEY)")
        return
    
    if not args.google_api_key or not args.google_cse_cx:
        print("[WARN] GOOGLE_API_KEY and GOOGLE_CSE_CX are required for web search")
        print("[WARN] Continuing without search functionality...")
    
    # 设置环境变量（如果通过命令行提供）
    if args.google_api_key:
        os.environ["GOOGLE_API_KEY"] = args.google_api_key
    if args.google_cse_cx:
        os.environ["GOOGLE_CSE_CX"] = args.google_cse_cx
    
    # 构建LLM客户端（base_url 会根据模型类型自动选择）
    llm_client = build_llm_client(
        api_key=args.openai_api_key,
        model=args.model
    )
    
    if not llm_client:
        print("[ERROR] Failed to build LLM client")
        return
    
    # 检查seed文件是否存在
    if not os.path.exists(args.seed):
        print(f"[ERROR] Seed file not found: {args.seed}")
        return
    
    print(f"[START] Processing {args.num_samples} samples from seed file: {args.seed}")
    
    # 代理配置（如果需要）
    proxies = {'http':os.getenv("TEMP_PROXY"),'https':os.getenv("TEMP_PROXY")}
    #proxies = None
    
    # 创建处理函数
    write_lock = threading.Lock()
    fn = partial(
        process_sample,
        seed_path=args.seed,
        llm_client=llm_client,
        model=args.model,
        max_retries=args.max_retries,
        max_search_iterations=args.max_search_iterations,
        proxies=proxies,
        visited_file=args.visited,
    )
    
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_data) if os.path.dirname(args.output_data) else ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_trace) if os.path.dirname(args.output_trace) else ".", exist_ok=True)
    
    with open(args.output_data, "a", encoding="utf-8") as fout_data, \
            open(args.output_trace, "a", encoding="utf-8") as fout_trace, \
            ThreadPoolExecutor(max_workers=args.max_workers) as ex, \
            tqdm(total=args.num_samples, desc="Processing", ncols=80) as pbar:
        
        futures = [ex.submit(fn) for _ in range(args.num_samples)]
        for fut in as_completed(futures):
            res = None
            try:
                res = fut.result(timeout=args.future_timeout_sec)
            except Exception as e:
                print(f"[FUTURE] error/timeout: {e}")
            
            if res:
                with write_lock:
                    # 提取数据部分（图片url、问题、答案）
                    stats = res.get("stats", {})
                    data_record = {
                        "image_url": res.get("image_url"),
                        "question": res.get("question"),
                        "answer": res.get("answer"),
                        "seed": res.get("seed"),
                        "status": res.get("status"),
                        "main_input_tokens": stats.get("main_input_tokens", 0),
                        "main_output_tokens": stats.get("main_output_tokens", 0),
                        "check_input_tokens": stats.get("check_input_tokens", 0),
                        "check_output_tokens": stats.get("check_output_tokens", 0),
                    }
                    fout_data.write(json.dumps(data_record, ensure_ascii=False) + "\n")
                    fout_data.flush()
                    
                    # 提取trace部分（完整的对话历史、工具调用等）
                    trace_record = {
                        "seed": res.get("seed"),
                        "status": res.get("status"),
                        "error_message": res.get("error_message"),
                        "specific_noun": res.get("specific_noun"),
                        "paper_info": res.get("paper_info"),
                        "search_iterations": res.get("search_iterations", []),
                        "check_results": res.get("check_results", []),
                        "scholar_search_results": res.get("scholar_search_results", []),
                        "conversation_history": res.get("conversation_history", []),
                        "stats": res.get("stats", {}),
                        "thinking_content": res.get("thinking_content", ""),
                    }
                    fout_trace.write(json.dumps(trace_record, ensure_ascii=False) + "\n")
                    fout_trace.flush()
                                
            pbar.update(1)
    
    print(f"\n[DONE] Processed {args.num_samples} samples")


if __name__ == "__main__":
    main()

