"""
E2HQA Wiki 版本主入口脚本
从 seed 文件读取领域分布，并发生成基于 Wikipedia 的视觉问答对。

用法示例：
  python generate_e2hqa_wiki.py \
    --seed /path/to/seed.json \
    --output-data ./output/wiki_data.jsonl \
    --output-trace ./output/wiki_trace.jsonl \
    --model doubao-seed-1-8-251228 \
    --num-samples 200 \
    --max-workers 10
"""
import os
import json
import argparse
import threading
import time
from typing import Optional, Dict, Any
from tqdm import tqdm
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

from e2hqa_generator_wiki import generate_e2hqa_sample

import random

load_dotenv()


def process_sample(
    seed_path: str,
    model: str,
    max_retries: int,
    max_search_iterations: int,
    proxies: Optional[Dict] = None,
) -> Optional[Dict[str, Any]]:
    """处理单个样本（带重试）"""
    with open(seed_path, "r", encoding="utf-8") as f:
        seed_dict = json.load(f)

    seed = random.choices(list(seed_dict.keys()), weights=list(seed_dict.values()))[0]

    sample = None
    for attempt in range(max_retries):
        try:
            sample = generate_e2hqa_sample(
                seed=seed,
                model=model,
                proxies=proxies,
                max_search_iterations=max_search_iterations,
            )
            break
        except Exception as e:
            print(f"[ERROR] attempt {attempt+1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None

    if not sample:
        return None
    sample["seed"] = seed
    return sample


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="generate_e2hqa_wiki",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Generate E2HQA samples from Wikipedia (KILT) visual elements",
    )
    p.add_argument("--seed", required=True, type=str, help="Seed file (JSON domain->count dict)")
    p.add_argument("--output-data", required=True, type=str, help="Output JSONL for data (image_url, question, answer)")
    p.add_argument("--output-trace", required=True, type=str, help="Output JSONL for full trace")
    p.add_argument("--model", default=os.getenv("OPENAI_MODEL", "doubao-seed-1-8-251228"), type=str)
    p.add_argument("--max-workers", default=10, type=int)
    p.add_argument("--future-timeout-sec", default=600, type=float)
    p.add_argument("--max-retries", default=3, type=int)
    p.add_argument("--num-samples", default=100, type=int)
    p.add_argument("--max-search-iterations", default=15, type=int)
    p.add_argument("--mongo-uri", default=os.getenv("MONGO_URI", "mongodb://localhost:27017"),
                   type=str, help="MongoDB URI for KILT")
    return p


def main():
    args = build_argparser().parse_args()

    # 将 mongo-uri 写入环境变量，供 e2hqa_generator_wiki 使用
    os.environ["MONGO_URI"] = args.mongo_uri

    if not os.path.exists(args.seed):
        print(f"[ERROR] Seed file not found: {args.seed}")
        return

    proxies = {
        "http": os.getenv("TEMP_PROXY"),
        "https": os.getenv("TEMP_PROXY"),
    }

    fn = partial(
        process_sample,
        seed_path=args.seed,
        model=args.model,
        max_retries=args.max_retries,
        max_search_iterations=args.max_search_iterations,
        proxies=proxies,
    )

    os.makedirs(os.path.dirname(args.output_data) if os.path.dirname(args.output_data) else ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_trace) if os.path.dirname(args.output_trace) else ".", exist_ok=True)

    write_lock = threading.Lock()
    print(f"[START] Generating {args.num_samples} samples with {args.max_workers} workers")

    with open(args.output_data, "a", encoding="utf-8") as fout_data, \
         open(args.output_trace, "a", encoding="utf-8") as fout_trace, \
         ThreadPoolExecutor(max_workers=args.max_workers) as ex, \
         tqdm(total=args.num_samples, desc="Wiki VQA", ncols=80) as pbar:

        futures = [ex.submit(fn) for _ in range(args.num_samples)]
        for fut in as_completed(futures):
            res = None
            try:
                res = fut.result(timeout=args.future_timeout_sec)
            except Exception as e:
                print(f"[FUTURE] error/timeout: {e}")

            if res:
                with write_lock:
                    stats = res.get("stats", {})
                    data_record = {
                        "image_url": res.get("image_url"),
                        "question": res.get("question"),
                        "answer": res.get("answer"),
                        "seed": res.get("seed"),
                        "status": res.get("status"),
                        "main_input_tokens": stats.get("main_input_tokens", 0),
                        "main_output_tokens": stats.get("main_output_tokens", 0),
                        "check_input_tokens": 0,
                        "check_output_tokens": 0,
                    }
                    fout_data.write(json.dumps(data_record, ensure_ascii=False) + "\n")
                    fout_data.flush()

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

    print(f"\n[DONE] Generated {args.num_samples} samples")


if __name__ == "__main__":
    main()
