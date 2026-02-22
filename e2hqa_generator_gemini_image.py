"""
E2HQA核心生成器模块
实现从简单问题到复杂问题的迭代生成流程
支持多轮工具调用来复杂化问题和答案
v2版本：答案可以变化，只需要简洁唯一
适配 Gemini 模型版本
"""
import os
import json
import uuid
import traceback
from typing import Any, Dict, Optional, List, Set
import logging
import datetime
import requests
import base64
import time
import re
from test_search_scholar import search, scholar_search, ReaderConfig, images_search, lens_search, len_search_with_url
from test_check import check as check_tool


cfg = ReaderConfig(authorization="anonymous", timeout=180)

# ===========================
# API 配置
# ===========================

BASE_URL = os.getenv("GEMINI_BASE_URL", "https://api-gateway.glm.ai/v1")
API_KEY = os.getenv("GEMINI_API_KEY","sk-Bi1LTfq4y0Z5DPUT70AyHraNiByHx3H0")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3-pro-preview")
PROVIDER_SLUG = os.getenv("PROVIDER_SLUG", "google-ai-studio")


def _openai_chat_completions(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    provider_slug: str = None,
    timeout: int = 3600,
    verify_tls: bool = True,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    用 OpenAI 兼容方式调用：
      POST {base_url}/chat/completions
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    if provider_slug:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "provider": {
                "only": [provider_slug],
                "allow_fallbacks": False,
            },
        }
    else:
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        
    if extra_body:
        body.update(extra_body)

    r = requests.post(endpoint, headers=headers, data=json.dumps(body), timeout=timeout, verify=verify_tls)
    r.raise_for_status()
    return r.json()


def remove_link_field(resp: dict) -> dict:
    """移除响应中的 link 字段"""
    for item in resp.get("organic", []):
        item.pop("link", None)
    return resp


def run_tool(tool_name: str, tool_input: Dict[str, Any], proxies: Optional[Dict] = None, visited_file: Optional[str] = None, visited_urls: Optional[Set[str]] = None) -> Dict[str, Any]:
    """
    Return JSON-serializable dict. We'll json.dumps it into tool 'content'.
    支持 Gemini 格式的工具名称（带 _tool 后缀）和原始名称
    """

    # 处理 Gemini 格式的工具名称（可能带 _tool 后缀）
    tool_name_base = tool_name.replace("_tool", "")

    if tool_name_base == "search":
        q = tool_input["query"]
        js = search(q, cfg=cfg, accept="json", num=10, proxies=proxies)
        return js

    if tool_name_base == "open":
        url = tool_input["url"]
        pattern = tool_input.get("pattern") or "relevant evidence"

        resp = open_url(
            url=url,
            goal=pattern,
            cfg=cfg,
            api_key=API_KEY,
            gateway_base_url=os.environ.get("GLM_GATEWAY_BASE_URL", "https://api-gateway.glm.ai/v1"),
            model="openrouter:gemini-3-pro-preview",
            provider_slug=os.environ.get("PROVIDER_SLUG", "google-ai-studio"),
            max_images=10,
            proxies=proxies
        )
        return {"result": resp}

    if tool_name_base == "google_scholar":
        q = tool_input["query"]
        page = tool_input.get("page", 1)  # 支持page参数，默认为1
        papers = scholar_search(q, page=page, cfg=cfg, proxies=proxies)
        papers = remove_link_field(papers)
        return papers

    if tool_name_base == "python":
        code = tool_input["code"]
        session = get_session()
        sandbox_id = create_sandbox(session)
        stdout, stderr = execute_code(session, sandbox_id, code)

        output_str = f"STDOUT:\n{stdout}"
        if stderr:
            output_str += f"\n\nSTDERR:\n{stderr}"

        # optional: print locally for debugging
        print(output_str)
        return {"result": output_str}

    if tool_name_base == "visit_img":
        images = tool_input["images"]
        return visit_img_tool(images)

    if tool_name_base == "images_search":
        return images_search(tool_input["query"], cfg=cfg,
            proxies=proxies)

    if tool_name_base == "images_lens":
        return lens_search(tool_input["url"],
            proxies=proxies)

    if tool_name_base == "crop_image":
        img_url = tool_input["img_url"]
        box = tool_input["box"]
        return crop_image_tool(img_url, box)

    if tool_name_base == "check":
        # check工具：用于让子代理检查论文中是否有合适的视觉元素
        paper_url = tool_input.get("paper_url", "")
        
        if not paper_url:
            return {
                "has_visual_element": False,
                "reason": "paper_url 参数缺失",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        # 检查visited URLs（如果提供了visited_file和visited_urls）
        if visited_urls and paper_url in visited_urls:
            print(f"[CHECK TOOL] URL已访问过，直接返回visited: {paper_url}")
            return {
                "has_visual_element": False,
                "reason": "This URL has already been visited.",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        print(f"[CHECK TOOL] 检查论文: {paper_url}")
        
        try:
            # 调用 check 工具
            result = check_tool(
                paper_url=paper_url,
                cfg=cfg,
                api_key=API_KEY,
                gateway_base_url=BASE_URL,
                model=MODEL_NAME,
                provider_slug=PROVIDER_SLUG,
                mineru_api_url=os.getenv("MINERU_API_URL", "http://172.20.104.71:7861/file_parse"),
                output_root=os.getenv("PDF_OUTPUT_ROOT", "/workspace/ocr_document_data/lizhijie/hle_vl_query/test_pdf_out"),
                proxies=proxies
            )
            
            # 将URL添加到visited文件（如果提供了visited_file）
            if visited_file and visited_urls is not None:
                try:
                    visited_urls.add(paper_url)
                    # 追加到文件
                    with open(visited_file, "a", encoding="utf-8") as f:
                        f.write(paper_url + "\n")
                    print(f"[CHECK TOOL] 已将URL添加到visited文件: {paper_url}")
                except Exception as e:
                    print(f"[CHECK TOOL] 警告: 无法写入visited文件: {e}")
            
            return result
        except Exception as e:
            print(f"[CHECK TOOL] 错误: {e}")
            import traceback
            traceback.print_exc()
            return {
                "has_visual_element": False,
                "reason": f"检查过程中发生错误: {str(e)}",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }

    raise ValueError(f"Unknown tool: {tool_name_base}")


def get_openai_tools():
    """
    返回 OpenAI 格式的工具定义列表
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web and return a ranked list of results with title, url, snippet.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "The search query string."}
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "google_scholar",
                "description": "Search academic publications (Google Scholar or equivalent). You can use the 'page' parameter to access different pages of search results (page 1, 2, 3, etc.). ",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Scholar search query string."},
                        "page": {"type": "integer", "description": "Page number for pagination (default: 1). ", "minimum": 1}
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "check",
                "description": "Check if a paper contains suitable visual elements for designing professional visual questions. This tool uses a sub-agent to analyze the paper and determine if it has appropriate visual content (images, diagrams, charts, etc.) that can be used to create a highly specialized visual question. Returns image_url and question if suitable visual elements are found, otherwise returns a brief reason.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paper_url": {"type": "string", "description": "URL of the paper to check."},
                    },
                    "required": ["paper_url"]
                }
            }
        }
    ]


def _json_sanitize(obj):
    """Recursively convert non-JSON types (esp. bytes) into JSON-serializable forms."""
    if isinstance(obj, bytes):
        return {"__type__": "bytes_base64", "data": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, bytearray):
        return {"__type__": "bytes_base64", "data": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    return obj


def call_llm_with_tools(
    client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    max_iterations: int = 10,
    max_tokens: int = 20000,
    thinking: Optional[Dict] = None,
    proxies: Optional[Dict] = None,
    visited_file: Optional[str] = None,
    visited_urls: Optional[Set[str]] = None,
) -> tuple[List[Dict[str, Any]], int, int, str, int, int]:
    """
    支持工具调用的多轮LLM调用函数（使用简单的 HTTP 请求）
    
    Args:
        client: 客户端实例（不再使用，保留以兼容）
        model: 模型名称
        messages: 消息列表（对话历史，格式：{"role": "user", "content": "..."}）
        system_prompt: 系统提示词
        max_iterations: 最大迭代次数
        max_tokens: 最大生成token数
        thinking: Thinking 配置（dict，包含 "budget_tokens" 等）
        proxies: 代理配置（已通过 run_tool 传递）
    
    Returns:
        (messages, total_input_tokens, total_output_tokens, thinking_content, check_input_tokens, check_output_tokens)
        - messages: 完整的对话历史（包括工具调用和结果，转换为可序列化格式）
        - total_input_tokens: 主模型总输入token数
        - total_output_tokens: 主模型总输出token数
        - thinking_content: 所有思考内容的累积（字符串）
        - check_input_tokens: check工具的总输入token数
        - check_output_tokens: check工具的总输出token数
    """
    if not API_KEY:
        return messages, 0, 0, "", 0, 0
    
    # 获取工具定义
    tools = get_openai_tools()
    
    total_input_tokens = 0
    total_output_tokens = 0
    check_input_tokens = 0
    check_output_tokens = 0
    all_thinking_content = []
    
    # 构建初始消息列表
    conversation_messages = []
    if system_prompt:
        conversation_messages.append({"role": "system", "content": system_prompt})
    
    # 添加初始用户消息
    if messages and len(messages) > 0:
        first_message = messages[0].get("content", "")
        if isinstance(first_message, str):
            conversation_messages.append({"role": "user", "content": first_message})
        elif isinstance(first_message, list):
            # 处理多部分消息
            text_parts = []
            for item in first_message:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif item.get("type") == "image_url":
                        # 图片消息，保留原始格式
                        text_parts.append(str(item))
                elif isinstance(item, str):
                    text_parts.append(item)
            conversation_messages.append({"role": "user", "content": "\n".join(text_parts) if text_parts else str(first_message)})
        else:
            conversation_messages.append({"role": "user", "content": str(first_message)})
    else:
        return messages, 0, 0, "", 0, 0
    
    # 多轮迭代
    for iteration in range(max_iterations):
        try:
            # 准备 extra_body
            extra_body = {}
            if thinking:
                extra_body["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": thinking.get("budget_tokens", 8192)
                }
            
            # 调用 API
            response = _openai_chat_completions(
                base_url=BASE_URL,
                api_key=API_KEY,
                model=model or MODEL_NAME,
                messages=conversation_messages,
                provider_slug=PROVIDER_SLUG,
                timeout=3600,
                verify_tls=True,
                extra_body={
                    "tools": tools,
                    "tool_choice": "auto",
                    "max_tokens": max_tokens,
                    "temperature": 0.7,
                    **extra_body
                }
            )


            
            # 解析响应
            choice = response["choices"][0]
            message = choice["message"]
            
            # 统计 token
            if "usage" in response:
                usage = response["usage"]
                total_input_tokens += usage.get("prompt_tokens", 0)
                total_output_tokens += usage.get("completion_tokens", 0)
            
            # 提取思考内容（如果有）
            if "thinking" in message:
                thinking_text = message.get("thinking", "")
                if thinking_text:
                    all_thinking_content.append(thinking_text)
            
            if "reasoning" in message:
                thinking_text = message.get("reasoning", "")
                if thinking_text:
                    all_thinking_content.append(thinking_text)
            
            if "reasoning_content" in message:
                thinking_text = message.get("reasoning_content", "")
                if thinking_text:
                    all_thinking_content.append(thinking_text)
            
            # 添加助手消息到对话历史
            conversation_messages.append(message)
            
            # 检查是否有工具调用
            tool_calls = message.get("tool_calls", [])
            if not tool_calls:
                # 没有工具调用，完成
                break
            
            # 检查是否达到最大迭代次数
            is_last_iteration = (iteration == max_iterations - 1)
            
            # 执行所有工具调用
            for tool_call in tool_calls:
                tool_call_id = tool_call.get("id", "")
                tool_name = tool_call["function"]["name"]
                try:
                    tool_args = json.loads(tool_call["function"]["arguments"])
                except:
                    tool_args = {}
                
                print(f"[Tool Call] {tool_name}({tool_args})")
                
                try:
                    tool_output = run_tool(tool_name, tool_args, proxies, visited_file=visited_file, visited_urls=visited_urls)
                    
                    # 统计check工具的token使用情况
                    if tool_name.replace("_tool", "") == "check" and isinstance(tool_output, dict):
                        usage = tool_output.get("usage", {})
                        if isinstance(usage, dict):
                            check_input_tokens += usage.get("input_tokens", 0)
                            check_output_tokens += usage.get("output_tokens", 0)
                    
                    # 将工具输出转换为字符串
                    if tool_name.replace("_tool", "") == "visit_img":
                        tool_response_str = tool_output
                    elif isinstance(tool_output, dict):
                        tool_response_str = json.dumps(tool_output, ensure_ascii=False)
                    elif isinstance(tool_output, str):
                        tool_response_str = tool_output
                    else:
                        tool_response_str = str(tool_output)
                    
                    # 添加工具响应消息
                    conversation_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "content": tool_response_str
                    })
                except Exception as e:
                    print(f"[ERROR] Error executing tool {tool_name}: {e}")
                    # 添加错误响应
                    conversation_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": tool_name,
                        "content": json.dumps({"error": f"Error executing tool {tool_name}: {str(e)}"}, ensure_ascii=False)
                    })
            
            # 如果是最后一次迭代，添加提示让模型完成任务
            if is_last_iteration:
                conversation_messages.append({
                    "role": "user",
                    "content": "The number of tool invocations has reached the limit. Please complete the task based on the available information."
                })
                # 再次调用 API 获取最终响应
                response = _openai_chat_completions(
                    base_url=BASE_URL,
                    api_key=API_KEY,
                    model=model or MODEL_NAME,
                    messages=conversation_messages,
                    provider_slug=PROVIDER_SLUG,
                    timeout=3600,
                    verify_tls=True,
                    extra_body={
                        "max_tokens": max_tokens,
                        "temperature": 0.7,
                        **extra_body
                    }
                )
                
                choice = response["choices"][0]
                message = choice["message"]
                
                # 统计 token
                if "usage" in response:
                    usage = response["usage"]
                    total_input_tokens += usage.get("prompt_tokens", 0)
                    total_output_tokens += usage.get("completion_tokens", 0)
                
                # 提取思考内容
                if "thinking" in message:
                    thinking_text = message.get("thinking", "")
                    if thinking_text:
                        all_thinking_content.append(thinking_text)
                
                if "reasoning" in message:
                    thinking_text = message.get("reasoning", "")
                    if thinking_text:
                        all_thinking_content.append(thinking_text)
                
                if "reasoning_content" in message:
                    thinking_text = message.get("reasoning_content", "")
                    if thinking_text:
                        all_thinking_content.append(thinking_text)
                
                conversation_messages.append(message)
                break
        
        except Exception as e:
            print(f"[ERROR] Exception in call_llm_with_tools at iteration {iteration + 1}: {e}")
            import traceback
            traceback.print_exc()
            break
    
    # 合并所有思考内容
    thinking_content = "\n\n".join(all_thinking_content)
    
    # 返回序列化的消息历史
    serialized_messages = _json_sanitize(conversation_messages)
    
    return serialized_messages, total_input_tokens, total_output_tokens, thinking_content, check_input_tokens, check_output_tokens

def extract_json_from_messages(messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    从多轮对话消息中提取 JSON 格式的输出（适配 Gemini 格式）
    
    Args:
        messages: 完整的对话历史（Gemini 格式）
    
    Returns:
        包含 question, answer, explanation 的字典，如果未找到则返回 None
    """
    # 从最后一条assistant消息中提取
    for msg in reversed(messages):
        # Gemini 格式：检查 role 或 parts
        role = msg.get("role") or msg.get("role", "")
        if role == "model" or role == "assistant" or "model" in str(msg).lower():
            # 提取 parts
            parts = msg.get("parts", [])
            if not parts:
                # 尝试从 content 字段提取
                content = msg.get("content", {})
                if isinstance(content, dict):
                    parts = content.get("parts", [])
            
            text_content = None
            
            # 处理 Gemini parts 格式
            if isinstance(parts, list):
                for part in parts:
                    # 处理字典格式的 part
                    if isinstance(part, dict):
                        if "text" in part:
                            text_content = part["text"]
                        elif "thought" in part:
                            text_content = part["thought"]
                    # 处理对象格式的 part
                    elif hasattr(part, "text"):
                        text_content = part.text
                    elif hasattr(part, "thought"):
                        text_content = part.thought
                    
                    if text_content:
                        result = _extract_json_from_text(text_content)
                        if result:
                            return result
            
            # 处理字符串格式
            elif isinstance(parts, str):
                text_content = parts
                result = _extract_json_from_text(text_content)
                if result:
                    return result
            
            # 尝试直接从 content 字段提取
            content = msg.get("content", "")
            if isinstance(content, str):
                result = _extract_json_from_text(content)
                if result:
                    return result
    
    return None


def extract_tag(text: str, tag: str, peer_tags=None):
    """
    从文本中提取标签内容（用于提取 <question>, <answer> 等）
    """
    if peer_tags is None:
        peer_tags = []

    escaped_tag = re.escape(tag)
    escaped_peers = [re.escape(t) for t in peer_tags]

    peer_patterns = [f"<{t}>" for t in escaped_peers]
    peer_or_end = "|".join(peer_patterns) if peer_patterns else ""

    if peer_or_end:
        lookahead = f"(?=</{escaped_tag}>|{peer_or_end}|$)"
    else:
        lookahead = f"(?=</{escaped_tag}>|$)"

    pattern = rf"<{escaped_tag}>\s*:?\s*(.*?){lookahead}"

    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    else:
        strict = rf"<{escaped_tag}>\s*:?\s*(.*?)\s*</{escaped_tag}>"
        m2 = re.search(strict, text, re.DOTALL | re.IGNORECASE)
        return m2.group(1).strip() if m2 else None


def extract_qa(text: str) -> Dict[str, Optional[str]]:
    """从文本中提取 question 和 answer"""
    if not isinstance(text, str):
        return {"question": None, "answer": None}
    q = extract_tag(text, "question", ["answer", "explanation"])
    a = extract_tag(text, "answer", ["explanation"])
    return {"question": q, "answer": a}


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    从文本中提取 JSON 对象
    
    Args:
        text: 包含 JSON 的文本
    
    Returns:
        解析后的 JSON 字典，如果失败则返回 None
    """
    if not text:
        return None
    
    # 方法1: 尝试找到完整的 JSON 对象（使用平衡括号匹配）
    try:
        # 查找第一个 {
        start_idx = text.find('{')
        if start_idx == -1:
            return None
        
        # 从第一个 { 开始，找到匹配的 }
        brace_count = 0
        end_idx = start_idx
        for i in range(start_idx, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_idx = i + 1
                    break
        
        if brace_count == 0:
            json_str = text[start_idx:end_idx]
            result = json.loads(json_str)
            # 验证是否包含必需的字段
            if "question" in result and "answer" in result and "explanation" in result:
                return result
    except:
        pass
    
    # 方法2: 使用正则表达式匹配（更宽松）
    try:
        json_match = re.search(r'\{.*?"question".*?"answer".*?"explanation".*?\}', text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
            if "question" in result and "answer" in result and "explanation" in result:
                return result
    except:
        pass
    
    # 方法3: 尝试提取代码块中的 JSON（如果被 ```json 包裹）
    try:
        json_block_match = re.search(r'```(?:json)?\s*(\{.*?"question".*?"answer".*?"explanation".*?\})\s*```', text, re.DOTALL)
        if json_block_match:
            result = json.loads(json_block_match.group(1))
            if "question" in result and "answer" in result and "explanation" in result:
                return result
    except:
        pass
    
    return None

def call_llm(
    client: Optional[Any],
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    retries: int = 3,
    backoff_sec: float = 2.0,
    max_tokens: int = 10000,
    thinking: Optional[Dict] = None,
) -> tuple[Optional[str], int, int, str]:
    """
    调用 LLM 生成文本（不使用工具），并返回本次调用的 input tokens 和 output tokens。
    用于第二阶段模糊化改写。
    
    Args:
        client: 客户端实例（不再使用，保留以兼容）
        model: 模型名称
        prompt: 用户提示词
        system_prompt: 系统提示词（可选）
        retries: 重试次数
        backoff_sec: 退避时间（秒）
        max_tokens: 最大生成token数
        thinking: Thinking 配置
    
    Returns:
        (text, input_tokens, output_tokens, thinking_content)
        - text: LLM生成的文本，如果失败则为 None
        - input_tokens: 本次调用的 input token 数量，如果无法获取则为 0
        - output_tokens: 本次调用的 output token 数量，如果无法获取则为 0
        - thinking_content: 思考内容（如果模型支持），否则为空字符串
    """
    if not API_KEY:
        return None, 0, 0, ""
    
    err: Optional[Exception] = None
    
    # 构建消息列表
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    # 准备 extra_body
    extra_body = {}
    if thinking:
        extra_body["thinking"] = {
            "type": "enabled",
            "budget_tokens": thinking.get("budget_tokens", 8000) if isinstance(thinking, dict) else 8000
        }
    
    for attempt in range(1, retries + 1):
        try:
            # 调用 API
            response = _openai_chat_completions(
                base_url=BASE_URL,
                api_key=API_KEY,
                model=model or MODEL_NAME,
                messages=messages,
                provider_slug=PROVIDER_SLUG,
                timeout=3600,
                verify_tls=True,
                extra_body={
                    "max_tokens": max_tokens,
                    "temperature": 0.7,
                    **extra_body
                }
            )
            
            # 解析响应
            choice = response["choices"][0]
            message = choice["message"]
            text_content = message.get("content", "")
            
            # 提取思考内容
            thinking_content = message.get("thinking", "")
            
            # 统计 token
            input_tokens = 0
            output_tokens = 0
            if "usage" in response:
                usage = response["usage"]
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)
            
            if text_content:
                return text_content, input_tokens, output_tokens, thinking_content
            else:
                raise Exception(f"No text content in response: {response}")
                
        except Exception as e:
            err = e
            sleep_for = backoff_sec * attempt
            print(f"[LLM] error (attempt {attempt}/{retries}): {e}. sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)
    
    print(f"[LLM] failed after {retries} attempts: {err}")
    return None, 0, 0, ""


def build_professional_visual_question_prompt(seed: str) -> str:
    """
    构建设计依赖高度专业知识解答视觉问题的提示词
    
    Args:
        seed: 问题领域（从seed文件中抽取）
    
    Returns:
        系统提示词
    """
    return f"""
你是一个专业的视觉问题设计代理，任务是设计需要高度专业知识才能解答的视觉问题。

**任务流程**：
1. **领域确定**：你当前的工作领域是：{seed}
2. **考虑特定名词**：在该领域内，考虑一个特定的专业名词、概念或实体，这个名词应该：
   - 是该领域内的前沿研究概念或非常见实体
   - 有相关的学术研究论文
   - 可能包含视觉元素（如图表、示意图、实验结果图等）
3. **搜索相关论文**：使用 `google_scholar` 工具搜索与该特定名词相关的学术论文。可以使用 `page` 参数访问不同页面的搜索结果（page 1, 2, 3 等）。建议优先查看较后面的页面（page 2, 3, 4 等），因为这些页面通常包含较偏、引用数较少的论文，可能包含更独特的视觉内容。
4. **选择并检查论文**：从搜索结果中选择论文时，**优先选择引用数较少、较偏的论文**（通常出现在搜索结果较后面的页面），因为这些论文可能包含更独特、未被广泛使用的视觉元素。使用 `check` 工具让子代理检查论文中是否有合适的视觉元素
5. **判断结果**：
   - 如果 `check` 工具返回 `has_visual_element: true`，说明找到了合适的视觉元素，子代理会返回 `image_url` 和 `question`，此时任务完成
   - 如果 `check` 工具返回 `has_visual_element: false`，子代理会返回简要理由，你需要：
     a. 理解为什么这个论文不合适
     b. 增大page数，往后继续寻找相关论文。或者考虑另一个特定名词，或者从搜索结果中选择其他论文
     c. 继续迭代搜索和检查，直到找到合适的视觉元素

**重要原则**：
- 问题必须需要高度专业知识才能解答，不能是简单的识别或常识问题
- 视觉元素必须与专业知识紧密相关，能够体现该领域的专业深度
- 问题应该基于论文中的视觉内容，确保问题有学术依据
- **优先选择引用数较少、较偏的论文**：这些论文通常包含更独特、未被广泛使用的视觉元素，更适合设计高难度的专业视觉问题。可以通过使用 `google_scholar` 工具的 `page` 参数（page 2, 3, 4 等）来访问这些较偏的论文
- 如果多次尝试后仍未找到合适的视觉元素，可以尝试考虑该领域内的其他特定名词，或者尝试搜索结果的更后面页面

**工具使用指南**：
- `google_scholar`: 搜索学术论文，查询格式应为 "{seed} [特定名词]" 或类似的学术搜索格式。可以使用 `page` 参数（如 page=2, page=3）访问不同页面的搜索结果。**强烈建议优先查看较后面的页面**，因为这些页面通常包含引用数较少、较偏的论文，可能包含更独特的视觉内容。
- `check`: 检查论文是否有合适的视觉元素，需要提供 `paper_url` 和 `paper_title`，可选提供 `paper_content`

**输出格式**：
当找到合适的视觉元素时（`check` 工具返回 `has_visual_element: true`），任务完成。
最终输出应该包含：
- 使用的特定名词
- 选择的论文信息
- 子代理返回的 `image_url` 和 `question`

高难度的问题很难构造，宁缺毋滥，你有无限制的搜索尝试机会。
当check工具提示你url已经看过的时候，说明这个关键词你已经搜过了，可以换一个关键词。

现在开始工作：首先在该领域 "{seed}" 内考虑一个特定名词，然后开始搜索相关论文。
"""

def generate_e2hqa_sample(
    seed: str,
    llm_client: Optional[Any] = None,
    model: Optional[str] = None,
    proxies: Optional[Dict] = None,
    max_search_iterations: int = 10,
    visited_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    根据seed领域，设计依赖高度专业知识解答的视觉问题（适配 Gemini 模型）
    新流程：领域 → 特定名词 → 搜索论文 → check工具检查 → 输出问题
    
    Args:
        seed: 问题领域（从seed文件中按概率抽取）
        llm_client: Gemini 客户端实例（如果为None则自动创建）
        model: 模型名称（如果为None则使用环境变量或默认值）
        proxies: 代理配置（可选）
        max_search_iterations: 最大搜索迭代次数（防止无限循环）
        visited_file: visited文件路径（可选），用于记录已访问的URL
    
    Returns:
        一个包含所有信息的样本字典，包含问题、图片URL、领域等信息
    """
    
    
    if model is None:
        model = MODEL_NAME

    start_time = time.time()
    all_thinking_content = []  # 收集所有思考内容
    
    # 初始化token统计变量
    total_input_tokens = 0
    total_output_tokens = 0
    check_input_tokens = 0
    check_output_tokens = 0
    
    # 读取visited URLs（如果提供了visited_file）
    visited_urls = set()
    if visited_file and os.path.exists(visited_file):
        try:
            with open(visited_file, "r", encoding="utf-8") as f:
                for line in f:
                    url = line.strip()
                    if url:
                        visited_urls.add(url)
            print(f"[INFO] 从visited文件读取了 {len(visited_urls)} 个URL")
        except Exception as e:
            print(f"[WARN] 无法读取visited文件: {e}")
    elif visited_file:
        # 如果文件不存在，创建它
        try:
            os.makedirs(os.path.dirname(visited_file) if os.path.dirname(visited_file) else ".", exist_ok=True)
            with open(visited_file, "w", encoding="utf-8") as f:
                pass  # 创建空文件
            print(f"[INFO] 创建了新的visited文件: {visited_file}")
        except Exception as e:
            print(f"[WARN] 无法创建visited文件: {e}")
    
    sample_data: Dict[str, Any] = {
        "seed": seed,
        "question": None,
        "answer": None,
        "image_url": None,
        "specific_noun": None,
        "paper_info": None,
        "search_iterations": [],
        "stats": {
            "total_time_sec": 0.0,
            "main_input_tokens": 0,
            "main_output_tokens": 0,
            "check_input_tokens": 0,
            "check_output_tokens": 0,
        },
        "thinking_content": "",
        "status": "failed",  # "success" or "failed"
        "error_message": None,
    }

    print(f"[START] Processing seed domain: {seed}")
    
    # 构建提示词
    user_prompt = build_professional_visual_question_prompt(seed)
    messages = [{"role": "user", "content": user_prompt}]
    
    try:
        # 调用LLM，允许工具调用
        final_messages, total_input_tokens, total_output_tokens, thinking_content, check_input_tokens, check_output_tokens = call_llm_with_tools(
            llm_client,
            model,
            messages,
            system_prompt=None,
            max_iterations=max_search_iterations,  # 允许多次迭代搜索
            max_tokens=20000,
            thinking={"budget_tokens": 8000},
            proxies=proxies,
            visited_file=visited_file,
            visited_urls=visited_urls,
        )
        
        # 保存思考内容
        if thinking_content:
            all_thinking_content.append(f"=== Main Process Thinking ===\n{thinking_content}")
        
        # 从对话历史中提取工具调用信息
        tool_usage_history = []
        check_results = []
        scholar_search_results = []
        
        for msg in final_messages:
            role = msg.get("role", "")
            if role == "model" or role == "assistant" or "model" in str(msg).lower():
                # 提取工具调用
                tool_calls = msg.get("tool_calls", [])
                if tool_calls:
                    for tc in tool_calls:
                        func = tc.get("function", {})
                        tool_name = func.get("name", "")
                        tool_args = func.get("arguments", {})
                        if isinstance(tool_args, str):
                            try:
                                tool_args = json.loads(tool_args)
                            except:
                                tool_args = {}
                        tool_usage_history.append({
                            "tool": tool_name,
                            "input": tool_args
                        })
                        
                        # 记录scholar搜索结果，用于后续提取论文信息
                        if tool_name == "google_scholar" or tool_name == "google_scholar_tool":
                            # 这个查询会被记录，实际的搜索结果在tool响应中
                            pass
            elif role == "tool":
                # 提取工具结果
                tool_name = msg.get("name", "")
                tool_content = msg.get("content", "")
                
                # 处理google_scholar搜索结果
                if tool_name == "google_scholar" or tool_name == "google_scholar_tool":
                    try:
                        if isinstance(tool_content, str):
                            try:
                                scholar_result = json.loads(tool_content)
                            except:
                                scholar_result = {"raw_content": tool_content}
                        else:
                            scholar_result = tool_content
                        scholar_search_results.append(scholar_result)
                    except Exception as e:
                        print(f"[WARN] Failed to parse scholar result: {e}")
                
                # 处理check工具结果
                if tool_name == "check" or tool_name == "check_tool":
                    try:
                        # 解析工具返回的内容
                        if isinstance(tool_content, str):
                            # 尝试解析JSON
                            try:
                                check_result = json.loads(tool_content)
                            except:
                                # 如果不是JSON，尝试从文本中提取
                                check_result = {"raw_content": tool_content}
                        else:
                            check_result = tool_content
                        
                        check_results.append(check_result)
                        
                        # 检查是否找到合适的视觉元素
                        has_visual = check_result.get("has_visual_element", False)
                        if has_visual:
                            sample_data["status"] = "success"
                            sample_data["question"] = check_result.get("question")
                            sample_data["answer"] = check_result.get("answer")
                            sample_data["image_url"] = check_result.get("image_url")
                            print(f"[SUCCESS] Found suitable visual element!")
                            if sample_data.get("image_url"):
                                print(f"[SUCCESS] Image URL: {sample_data['image_url']}")
                            if sample_data.get("question"):
                                print(f"[SUCCESS] Question: {sample_data['question']}")
                            if sample_data.get("answer"):
                                print(f"[SUCCESS] Answer: {sample_data['answer']}")
                        else:
                            reason = check_result.get("reason", "No reason provided")
                            print(f"[INFO] Check result: No suitable visual element. Reason: {reason[:100]}...")
                    except Exception as e:
                        print(f"[WARN] Failed to parse check result: {e}")
                        import traceback
                        traceback.print_exc()
        
        # 从最后一条消息中提取特定名词和论文信息（如果模型有输出）
        for msg in reversed(final_messages):
            role = msg.get("role", "")
            if role == "model" or role == "assistant" or "model" in str(msg).lower():
                content = msg.get("content", "")
                if isinstance(content, str) and content:
                    # 尝试提取特定名词和论文信息（简单模式匹配）
                    # 这里可以根据实际输出格式调整
                    pass
                break
        
        # 记录搜索迭代历史
        sample_data["search_iterations"] = tool_usage_history
        sample_data["check_results"] = check_results
        sample_data["scholar_search_results"] = scholar_search_results
        # 保存完整的对话历史作为trace
        sample_data["conversation_history"] = final_messages
        
        # 尝试从工具调用历史中提取特定名词和论文信息
        for tool_usage in tool_usage_history:
            if tool_usage["tool"] == "google_scholar" or tool_usage["tool"] == "google_scholar_tool":
                query = tool_usage.get("input", {}).get("query", "")
                # 可以从查询中提取特定名词（简单启发式方法）
                if query and not sample_data.get("specific_noun"):
                    # 尝试从查询中提取（去除seed部分）
                    parts = query.replace(seed, "").strip().split()
                    if parts:
                        sample_data["specific_noun"] = " ".join(parts[:3])  # 取前几个词作为特定名词
        
        # 如果成功找到视觉元素，任务完成
        if sample_data["status"] == "success":
            print(f"[DONE] Successfully generated visual question")
        else:
            print(f"[WARN] Did not find suitable visual element after {max_search_iterations} iterations")
            sample_data["error_message"] = "No suitable visual element found after maximum iterations"
    
    except Exception as e:
        print(f"[ERROR] Exception during generation: {e}")
        import traceback
        traceback.print_exc()
        sample_data["status"] = "failed"
        sample_data["error_message"] = str(e)
    
    # 统计信息
    total_time = time.time() - start_time
    sample_data["stats"]["total_time_sec"] = total_time
    sample_data["stats"]["main_input_tokens"] = total_input_tokens
    sample_data["stats"]["main_output_tokens"] = total_output_tokens
    sample_data["stats"]["check_input_tokens"] = check_input_tokens
    sample_data["stats"]["check_output_tokens"] = check_output_tokens
    
    # 保存所有思考内容
    sample_data["thinking_content"] = "\n\n".join(all_thinking_content)
    
    return sample_data

