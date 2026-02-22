"""
E2HQA Wiki 版本核心生成器
基于 KILT Wikipedia 知识库，让 Agent 在 Wikipedia 中游走，
找到包含高价值视觉元素的词条，围绕词条图片生成高难度视觉问答对。

依赖：
  - kilt_query.py (KiltClient)       - Wikipedia MongoDB 查询
  - test_visitImg.py (visit_img_tool) - 图片分析

KILT 环境配置（首次使用）：
  1. 下载快照（~35GB）:
     wget http://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json
  2. 启动 MongoDB:
     docker run -d --name mongo -p 27017:27017 -v mongodata:/data/db mongo:6
  3. 导入数据（10-20分钟）:
     mongoimport --uri "mongodb://127.0.0.1:27017" \
       --db kilt --collection knowledgesource \
       --file kilt_knowledgesource.json
  4. 建索引:
     docker exec -it mongo mongosh --eval \
       'db.getSiblingDB("kilt").knowledgesource.createIndex(
          { wikipedia_title: "text", text: "text" })'
  5. 设置环境变量:
     export MONGO_URI=mongodb://localhost:27017
"""

import os
import json
import time
import re
import requests
from typing import Any, Dict, Optional, List, Set

from kilt_query import KiltClient
from test_visitImg import visit_img_tool

# ===========================
# API 配置（从环境变量读取）
# ===========================
BASE_URL = os.getenv("GEMINI_BASE_URL", "https://api-gateway.glm.ai/v1")
API_KEY = os.getenv("GEMINI_API_KEY", os.getenv("OPENAI_API_KEY", "sk-Bi1LTfq4y0Z5DPUT70AyHraNiByHx3H0"))
MODEL_NAME = os.getenv("GEMINI_MODEL", "doubao-seed-1-8-251228")
PROVIDER_SLUG = os.getenv("PROVIDER_SLUG", None)

# ===========================
# KILT 客户端（模块加载时初始化）
# ===========================
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")

_kilt_client: Optional[KiltClient] = None


def get_kilt_client() -> KiltClient:
    global _kilt_client
    if _kilt_client is None:
        _kilt_client = KiltClient(
            mongo_uri=MONGO_URI,
            db_name="kilt",
            coll_name="knowledgesource",
            use_text_index=True,
        )
    return _kilt_client


# ===========================
# HTTP 调用工具
# ===========================

def _openai_chat_completions(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    provider_slug: str = None,
    timeout: int = 3600,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if provider_slug:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "provider": {"only": [provider_slug], "allow_fallbacks": False},
        }
    else:
        body = {"model": model, "messages": messages}
    if extra_body:
        body.update(extra_body)
    r = requests.post(endpoint, headers=headers, data=json.dumps(body), timeout=timeout)
    r.raise_for_status()
    return r.json()


def _json_sanitize(obj):
    if isinstance(obj, (bytes, bytearray)):
        import base64
        return {"__type__": "bytes_base64", "data": base64.b64encode(bytes(obj)).decode()}
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    return obj


# ===========================
# 工具定义
# ===========================

def get_openai_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "kilt_search",
                "description": (
                    "Search Wikipedia (KILT knowledge base) for entries related to a query. "
                    "Returns a list of matching article titles and their first paragraph. "
                    "Use this to discover Wikipedia articles relevant to the seed domain."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string, e.g. a concept, entity, or topic name."
                        },
                        "size": {
                            "type": "integer",
                            "description": "Number of results to return (default: 10, max: 20).",
                            "default": 10
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "kilt_open",
                "description": (
                    "Open a full Wikipedia article by its title. "
                    "Returns the article text and related article links (anchors). "
                    "Use this to read the article content and find related topics to explore. "
                    "To get images for an article, use wiki_images separately."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {
                            "type": "string",
                            "description": "Wikipedia article title (e.g. 'Mandelbrot set') or wikipedia_id."
                        }
                    },
                    "required": ["doc_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "wiki_images",
                "description": (
                    "Fetch the list of images used in a Wikipedia article, with their direct URLs. "
                    "Call this after kilt_open to get actual image URLs for an article. "
                    "Returns up to 20 image URLs from the article."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Wikipedia article title (e.g. 'Quantum dot cellular automaton')."
                        }
                    },
                    "required": ["title"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "visit_img",
                "description": (
                    "Analyze one or more images by URL. For each image, describe its content "
                    "and assess whether it contains visually rich, domain-specific information "
                    "suitable for a professional visual question (e.g. anatomical diagram, "
                    "mineral micrograph, topographic map, circuit schematic, musical score, "
                    "ancient script, spectral plot, etc.). "
                    "Returns a textual description for each image."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "images": {
                            "type": "array",
                            "description": "List of image objects to analyze.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "url": {"type": "string", "description": "URL of the image."},
                                    "caption": {"type": "string", "description": "Optional caption or context for the image."}
                                },
                                "required": ["url"]
                            }
                        }
                    },
                    "required": ["images"]
                }
            }
        }
    ]


# ===========================
# 工具执行
# ===========================

WIKI_API_HEADERS = {"User-Agent": "HLE-VQA-Bot/1.0 (research project)"}
WIKI_API_URL = "https://en.wikipedia.org/w/api.php"


def _get_proxies(proxies: Optional[Dict] = None) -> Optional[Dict]:
    """返回有效的 proxies 字典，优先用传入的，否则从环境变量读取"""
    if proxies and any(v for v in proxies.values() if v):
        return proxies
    http_proxy = os.getenv("http_proxy") or os.getenv("HTTP_PROXY")
    https_proxy = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
    if http_proxy or https_proxy:
        return {"http": http_proxy, "https": https_proxy}
    return None


def _fetch_wiki_image_urls(title: str, proxies: Optional[Dict] = None, max_images: int = 20) -> List[Dict[str, str]]:
    """
    通过 Wikipedia API 获取词条中的图片列表及直链 URL。
    返回 [{"title": "File:xxx.jpg", "url": "https://upload.wikimedia.org/..."}]

    策略：
    1. 先用 Wikipedia API 拿图片列表（带重试）
    2. 用 Wikimedia Commons Special:FilePath 构造直链（无需第二次 API 调用）
    """
    proxies = _get_proxies(proxies)
    try:
        # Step 1: 获取词条中引用的图片列表（带重试）
        for attempt in range(4):
            r = requests.get(
                WIKI_API_URL,
                params={"action": "query", "titles": title, "prop": "images",
                        "imlimit": str(max_images), "format": "json"},
                headers=WIKI_API_HEADERS,
                proxies=proxies,
                timeout=20,
            )
            if r.status_code in (429, 403):
                wait = 10 * (attempt + 1)
                print(f"[wiki_images] rate limited ({r.status_code}), waiting {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            break
        else:
            print(f"[wiki_images] giving up after retries for: {title}")
            return []

        data = r.json()
        pages = data.get("query", {}).get("pages", {})
        results = []
        skip_keywords = ("icon", "logo", "flag", "commons-logo", "wikimedia", "edit-clear",
                         "disambig", "question_book", "ambox", "portal")
        for page in pages.values():
            for img in page.get("images", []):
                file_title = img.get("title", "")
                lower_t = file_title.lower()
                if any(x in lower_t for x in skip_keywords):
                    continue
                # 从 "File:Xxx.jpg" 构造 Special:FilePath URL（会重定向到真实 CDN URL）
                filename = file_title.replace("File:", "").replace("Image:", "").replace(" ", "_")
                direct_url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{filename}"
                results.append({"title": file_title, "url": direct_url})
                if len(results) >= max_images:
                    break

        return results

    except Exception as e:
        print(f"[wiki_images] error: {e}")
        return []


def run_tool(
    tool_name: str,
    tool_input: Dict[str, Any],
    proxies: Optional[Dict] = None,
) -> Any:
    """执行工具调用，返回 JSON 可序列化结果"""
    tool_name_base = tool_name.replace("_tool", "")

    if tool_name_base == "kilt_search":
        query = tool_input.get("query", "")
        size = int(tool_input.get("size", 10))
        size = min(size, 20)
        client = get_kilt_client()
        raw = client.kilt_search(query, size=size)
        # 整理成更易读的格式
        hits = raw.get("hits", {}).get("hits", [])
        results = []
        for h in hits:
            src = h.get("_source", {})
            results.append({
                "wikipedia_id": src.get("wikipedia_id"),
                "title": src.get("wikipedia_title"),
                "first_paragraph": (src.get("first_paragraph") or "")[:500],
                "anchor_count": src.get("anchor_count", 0),
                "para_count": src.get("para_count", 0),
            })
        return {"query": query, "results": results}

    if tool_name_base == "kilt_open":
        doc_id = tool_input.get("doc_id", "")
        client = get_kilt_client()
        doc = client.kilt_open(doc_id)
        if not doc:
            return {"error": f"Article not found: {doc_id}"}

        # 提取文本
        text_field = doc.get("text", "")
        if isinstance(text_field, list):
            text = "\n\n".join(p for p in text_field if isinstance(p, str))
        else:
            text = str(text_field or "")
        text = text[:3000]

        # 返回精简的 anchors（只保留 href 和 text，供跳转相关词条用）
        anchors = doc.get("anchors", [])
        if not isinstance(anchors, list):
            anchors = []
        anchor_summary = []
        for a in anchors[:30]:
            if isinstance(a, dict):
                anchor_summary.append({
                    "href": a.get("href", ""),
                    "text": a.get("text", ""),
                })

        wiki_title = doc.get("wikipedia_title", doc_id)
        return {
            "wikipedia_id": doc.get("wikipedia_id"),
            "title": wiki_title,
            "text": text,
            "note": f"Use wiki_images(title='{wiki_title}') to get image URLs for this article.",
            "related_articles": anchor_summary,
        }

    if tool_name_base == "wiki_images":
        title = tool_input.get("title", "")
        images = _fetch_wiki_image_urls(title, proxies=proxies)
        return {
            "title": title,
            "image_count": len(images),
            "images": images,  # [{"title": "File:xxx", "url": "https://upload..."}]
        }

    if tool_name_base == "visit_img":
        images = tool_input.get("images", [])
        return visit_img_tool(images)

    raise ValueError(f"Unknown tool: {tool_name_base}")


# ===========================
# 多轮 LLM 工具调用
# ===========================

def call_llm_with_tools(
    model: str,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    max_iterations: int = 15,
    max_tokens: int = 20000,
    proxies: Optional[Dict] = None,
) -> tuple:
    """
    支持工具调用的多轮 LLM 调用。

    Returns:
        (messages, total_input_tokens, total_output_tokens, thinking_content)
    """
    if not API_KEY:
        return messages, 0, 0, ""

    tools = get_openai_tools()
    total_input_tokens = 0
    total_output_tokens = 0
    all_thinking = []

    conversation = []
    if system_prompt:
        conversation.append({"role": "system", "content": system_prompt})
    conversation.extend(messages)

    for iteration in range(max_iterations):
        is_last = (iteration == max_iterations - 1)
        try:
            extra: Dict[str, Any] = {
                "max_tokens": max_tokens,
                "temperature": 0.7,
            }
            if not is_last:
                extra["tools"] = tools
                extra["tool_choice"] = "auto"

            response = _openai_chat_completions(
                base_url=BASE_URL,
                api_key=API_KEY,
                model=model or MODEL_NAME,
                messages=conversation,
                provider_slug=PROVIDER_SLUG,
                timeout=3600,
                extra_body=extra,
            )

            choice = response["choices"][0]
            message = choice["message"]

            # token 统计
            if "usage" in response:
                u = response["usage"]
                total_input_tokens += u.get("prompt_tokens", 0)
                total_output_tokens += u.get("completion_tokens", 0)

            # 思考内容
            for key in ("thinking", "reasoning", "reasoning_content"):
                val = message.get(key, "")
                if val:
                    all_thinking.append(val)

            conversation.append(message)

            tool_calls = message.get("tool_calls", [])
            if not tool_calls or is_last:
                break

            # 执行所有工具
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                fn = tc["function"]
                t_name = fn["name"]
                try:
                    t_args = json.loads(fn["arguments"])
                except Exception:
                    t_args = {}

                print(f"[WIKI Tool] {t_name}({list(t_args.keys())})")
                try:
                    result = run_tool(t_name, t_args, proxies=proxies)
                    result_str = json.dumps(_json_sanitize(result), ensure_ascii=False)
                except Exception as e:
                    result_str = json.dumps({"error": str(e)})

                conversation.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": t_name,
                    "content": result_str,
                })

        except Exception as e:
            print(f"[WIKI LLM] Error at iteration {iteration + 1}: {e}")
            break

    return conversation, total_input_tokens, total_output_tokens, "\n".join(all_thinking)


# ===========================
# System Prompt
# ===========================

def build_wiki_visual_question_prompt(seed: str) -> str:
    return f"""You are a professional visual question design agent. Your task is to find a Wikipedia article with a high-value image and create a hard visual question that requires expert knowledge to answer.

**Current domain**: {seed}

**Workflow**:
1. Think of a specific, niche concept or entity within "{seed}" (e.g. a rare mineral, anatomical structure, ancient script, specific circuit topology, astronomical phenomenon, etc.)
2. Use `kilt_search` to find relevant Wikipedia articles
3. Use `kilt_open` to read the article text and find related articles to explore
4. Use `wiki_images` to fetch the actual image URLs from the article
5. Use `visit_img` to analyze the images and assess their quality
6. Judge whether an image is suitable:
   - ✅ Good: microscopy images, anatomical diagrams, mineral crystal structures, spectral plots, circuit schematics, musical scores, ancient inscriptions, geological cross-sections, phylogenetic trees, etc.
   - ❌ Bad: portrait photos, simple maps, logos, landscapes, common animal/plant photos
7. Once a suitable image is found, write a question and answer based on it
8. If no suitable image found in current article, follow related articles from `kilt_open` results or try a new concept

**Tool usage order for each article**:
  kilt_search → kilt_open → wiki_images → visit_img → (judge) → output or try next

**Output format** (output this in your final reply when done):
<image_url>full URL of the image</image_url>
<question>a question requiring expert knowledge to answer (in English)</question>
<answer>concise, unique answer (in English, one sentence max)</answer>

**Principles**:
- Question must be visually dependent (cannot be answered without seeing the image)
- Question must require specialist knowledge (a non-expert cannot answer it)
- Answer must be concise and unique
- Explore multiple articles if needed; do not settle for a low-quality image

Start now: think of a niche concept in "{seed}", then use `kilt_search` to begin.
"""


# ===========================
# 主入口
# ===========================

def generate_e2hqa_sample(
    seed: str,
    llm_client: Optional[Any] = None,   # 保留参数兼容主脚本，实际不使用
    model: Optional[str] = None,
    proxies: Optional[Dict] = None,
    max_search_iterations: int = 15,
    visited_file: Optional[str] = None,  # wiki 版本暂不使用，保留兼容
) -> Dict[str, Any]:
    """
    根据 seed 领域，在 Wikipedia 中寻找高质量视觉元素并生成视觉问答对。

    Returns:
        样本字典，字段与 e2hqa_generator_gemini_image.py 保持一致，便于主脚本统一处理。
    """
    if model is None:
        model = MODEL_NAME

    start_time = time.time()

    sample_data: Dict[str, Any] = {
        "seed": seed,
        "question": None,
        "answer": None,
        "image_url": None,
        "specific_noun": None,
        "paper_info": None,
        "search_iterations": [],
        "check_results": [],
        "scholar_search_results": [],
        "conversation_history": [],
        "stats": {
            "total_time_sec": 0.0,
            "main_input_tokens": 0,
            "main_output_tokens": 0,
            "check_input_tokens": 0,
            "check_output_tokens": 0,
        },
        "thinking_content": "",
        "status": "failed",
        "error_message": None,
    }

    print(f"[WIKI START] seed: {seed}")

    user_prompt = build_wiki_visual_question_prompt(seed)
    messages = [{"role": "user", "content": user_prompt}]

    try:
        final_messages, input_tok, output_tok, thinking = call_llm_with_tools(
            model=model,
            messages=messages,
            system_prompt=None,
            max_iterations=max_search_iterations,
            max_tokens=20000,
            proxies=proxies,
        )

        sample_data["conversation_history"] = final_messages
        sample_data["thinking_content"] = thinking
        sample_data["stats"]["main_input_tokens"] = input_tok
        sample_data["stats"]["main_output_tokens"] = output_tok

        # 记录工具调用历史
        tool_usage = []
        for msg in final_messages:
            if msg.get("role") in ("assistant", "model"):
                for tc in msg.get("tool_calls", []):
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    tool_usage.append({"tool": fn.get("name", ""), "input": args})
        sample_data["search_iterations"] = tool_usage

        # 从最后一条 assistant 消息中提取输出标签
        for msg in reversed(final_messages):
            if msg.get("role") in ("assistant", "model"):
                text = msg.get("content", "") or ""
                if not isinstance(text, str):
                    continue
                image_url = _extract_tag(text, "image_url")
                question = _extract_tag(text, "question")
                answer = _extract_tag(text, "answer")
                if image_url and question and answer:
                    sample_data["image_url"] = image_url.strip()
                    sample_data["question"] = question.strip()
                    sample_data["answer"] = answer.strip()
                    sample_data["status"] = "success"
                    print(f"[WIKI SUCCESS] question: {question[:80]}")
                    break

        if sample_data["status"] != "success":
            sample_data["error_message"] = "No valid image_url/question/answer found in final response"
            print("[WIKI WARN] Did not extract valid output from conversation")

    except Exception as e:
        import traceback
        traceback.print_exc()
        sample_data["status"] = "failed"
        sample_data["error_message"] = str(e)

    sample_data["stats"]["total_time_sec"] = time.time() - start_time
    return sample_data


def _extract_tag(text: str, tag: str) -> Optional[str]:
    """从文本中提取 <tag>...</tag> 内容"""
    m = re.search(rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # 无闭合标签时，取到文本末尾
    m2 = re.search(rf"<{re.escape(tag)}>\s*(.*?)$", text, re.DOTALL | re.IGNORECASE)
    return m2.group(1).strip() if m2 else None
