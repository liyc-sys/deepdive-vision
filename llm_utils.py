"""
LLM工具模块 - 实现大语言模型调用
支持多种模型：Claude (Anthropic), GPT (OpenAI), Gemini (Google) 等
参考 DeepDive/qa_synthetic/generate_qa.py 和 generate_cot_interved.py
"""
import os
import json
import time
import httpx
import base64
import mimetypes
from typing import Optional, Union, Any, Dict, List, Tuple
from anthropic import Anthropic
from dotenv import load_dotenv

# 尝试导入 OpenAI，如果失败则设为 None
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

load_dotenv()

# 移除代理环境变量（如果需要）
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(key, None)


def _download_image_to_base64(
    image_url: str,
    proxies: Optional[Dict] = None,
    timeout: float = 20.0,
    max_bytes: int = 8 * 1024 * 1024,  # 8MB
) -> Optional[Tuple[str, str]]:
    """
    下载图片并转换为 base64 编码
    
    Args:
        image_url: 图片 URL
        proxies: 代理配置
        timeout: 超时时间（秒）
        max_bytes: 最大文件大小（字节）
    
    Returns:
        (base64_string, media_type) 元组，如果失败则返回 None
    """
    try:
        proxy_str = proxies.get('https') if proxies and 'https' in proxies else None
        if not proxy_str and proxies and 'http' in proxies:
            proxy_str = proxies.get('http')
        
        with httpx.Client(follow_redirects=True, proxy=proxy_str, timeout=timeout) as client:
            response = client.get(image_url, timeout=timeout)
            response.raise_for_status()
            
            # 检查文件大小
            content_length = response.headers.get("content-length")
            if content_length and int(content_length) > max_bytes:
                print(f"[IMAGE] Image too large: {image_url} ({content_length} bytes)")
                return None
            
            # 获取 content type
            content_type = response.headers.get("content-type", "")
            if content_type:
                media_type = content_type.split(";")[0].strip().lower()
            else:
                # 尝试从 URL 猜测
                media_type, _ = mimetypes.guess_type(image_url)
                media_type = media_type or "image/png"
            
            # 检查是否是图片
            if not media_type.startswith("image/"):
                print(f"[IMAGE] Not an image: {image_url} (content-type: {media_type})")
                return None
            
            # 跳过 SVG
            if media_type == "image/svg+xml":
                print(f"[IMAGE] Skipping SVG: {image_url}")
                return None
            
            # 读取图片数据
            image_data = response.content
            if len(image_data) > max_bytes:
                print(f"[IMAGE] Image too large after download: {image_url} ({len(image_data)} bytes)")
                return None
            
            # 转换为 base64
            base64_str = base64.b64encode(image_data).decode("utf-8")
            
            return (base64_str, media_type)
    
    except Exception as e:
        print(f"[IMAGE] Error downloading image {image_url}: {e}")
        return None


class CustomClient(httpx.Client):
    """自定义HTTP客户端，用于支持模型选择"""
    def __init__(self, model, base_url=None, api_key=None, *args, **kwargs):
        self.model = model
        self.base_url = base_url or os.getenv("ANTHROPIC_BASE_URL") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        super().__init__(*args, **kwargs)
    
    def send(self, request, *args, **kwargs):
        request_data = request.content.decode('utf-8')
        request_data = json.loads(request_data)
        request_data["model"] = self.model

        anthropic_beta = request.headers.get("anthropic-beta")
        if anthropic_beta:
            request_data["anthropic_beta"] = anthropic_beta.split(",")
        
        if kwargs.get("stream"):
            request_data["stream"] = True

        request_data = json.dumps(request_data).encode('utf-8')
        
        response = httpx.post(
            url=self.base_url,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.api_key}'
            },
            data=request_data,
            timeout=3600,
        )
        
        return response


def _detect_model_type(model: str) -> str:
    """
    根据模型名称检测模型类型
    
    Returns:
        "anthropic", "openai", 或 "unknown"
    """
    model_lower = model.lower()
    
    # Claude 模型
    if any(x in model_lower for x in ["claude", "sonnet", "opus", "haiku"]):
        return "anthropic"
    
    # GPT 模型
    if any(x in model_lower for x in ["gpt-", "o1", "o3"]):
        return "openai"
    
    # Gemini 模型
    if any(x in model_lower for x in ["gemini", "geminipro"]):
        return "openai"  # Gemini 通过 OpenAI 兼容接口调用
    
    # 其他通过 OpenAI 兼容接口的模型（如 OpenRouter）
    if any(x in model_lower for x in ["openrouter:", "anthropic:", "google/"]):
        return "openai"
    
    # 默认：如果包含 anthropic 关键词，使用 Anthropic；否则使用 OpenAI 兼容接口
    if "anthropic" in model_lower:
        return "anthropic"
    
    return "openai"  # 默认使用 OpenAI 兼容接口


def build_llm_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None
) -> Optional[Union[Anthropic, Any]]:
    """
    构建LLM客户端，自动根据模型类型选择 Anthropic 或 OpenAI SDK
    
    Args:
        api_key: API密钥，如果为None则从环境变量读取
        base_url: API基础URL，如果为None则根据模型类型自动从环境变量读取
        model: 模型名称，如果为None则从环境变量读取
    
    Returns:
        LLM客户端实例（Anthropic 或 OpenAI），如果配置无效则返回None
    """
    model = model or os.getenv("OPENAI_MODEL", "claude-3-5-sonnet-20241022")
    model_type = _detect_model_type(model)
    
    # 根据模型类型自动选择 base_url 和 api_key
    if model_type == "anthropic":
        # Claude 模型：使用 ANTHROPIC_API_KEY 和 ANTHROPIC_BASE_URL
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("ANTHROPIC_BASE_URL")
    else:
        # OpenAI 兼容模型：使用 OPENAI_API_KEY 和 OPENAI_BASE_URL
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api-gateway.glm.ai/v1")
        if 'glm-4.6v' in model:
            base_url = os.getenv("GLM_BASE_URL")
    
    if not api_key:
        print(f"[WARN] {'ANTHROPIC_API_KEY' if model_type == 'anthropic' else 'OPENAI_API_KEY'} is not set; LLM calls will fail.")
        return None
    
    if model_type == "anthropic":
        # 使用 Anthropic SDK
        #return Anthropic(api_key=api_key, base_url=base_url, http_client=CustomClient(model, base_url=base_url, api_key=api_key))
        return Anthropic(max_retries=0)
    else:
        # 使用 OpenAI SDK（兼容 GPT、Gemini 等）
        if not OPENAI_AVAILABLE:
            print("[ERROR] openai package is required for non-Anthropic models. Install it with: pip install openai")
            return None
        return OpenAI(api_key=api_key, base_url=base_url)


def call_llm(
    client: Optional[Union[Anthropic, Any]],
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    retries: int = 3,
    backoff_sec: float = 2.0,
    max_tokens: int = 10000,
    thinking: dict = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], int, int]:
    """
    调用LLM生成文本，并返回本次调用的 input tokens 和 output tokens。
    自动适配 Anthropic 和 OpenAI 兼容接口。
    
    Args:
        client: LLM客户端实例（Anthropic 或 OpenAI）
        model: 模型名称
        prompt: 用户提示词
        system_prompt: 系统提示词（可选）
        retries: 重试次数
        backoff_sec: 退避时间（秒）
        max_tokens: 最大生成token数
        thinking: Anthropic thinking 配置（仅对 Anthropic 模型有效）
    
    Returns:
        (text, input_tokens, output_tokens)
        - text: LLM生成的文本，如果失败则为 None
        - input_tokens: 本次调用的 input token 数量，如果无法获取则为 0
        - output_tokens: 本次调用的 output token 数量，如果无法获取则为 0
    """
    if not client:
        return None, 0, 0
    
    model_type = _detect_model_type(model)
    err: Optional[Exception] = None
    
    for attempt in range(1, retries + 1):
        try:
            if model_type == "anthropic":
                # Anthropic API
                messages = [{"role": "user", "content": prompt}]
                kwargs = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "messages": messages
                }
                if thinking:
                    kwargs['thinking'] = thinking
                
                if system_prompt:
                    kwargs["system"] = system_prompt
                
                resp = client.messages.create(**kwargs)

                # 统计 token 消耗
                input_tokens = 0
                output_tokens = 0
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    input_tokens = getattr(usage, "input_tokens", 0) or 0
                    output_tokens = getattr(usage, "output_tokens", 0) or 0

                # 提取文本内容
                for block in resp.content:
                    if block.type == "text":
                        return block.text, input_tokens, output_tokens
                
                raise Exception("No text content in response")
            
            else:
                # OpenAI 兼容 API (GPT, Gemini, etc.)
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                if "gpt" in model:
                    kwargs = {
                        "model": model,
                        "messages": messages,
                        "max_completion_tokens": max_tokens,
                    }
                else:
                    if False and 'glm' in model:
                        kwargs = {
                            "model": model,
                            "messages": messages,
                            "max_tokens": max_tokens,
                            "extra_body":{
                            "provider":{
                                'order': ['z-ai/fp8'],
                                'allow_fallbacks': False
                            }}
                        }
                    else:
                        kwargs = {
                            "model": model,
                            "messages": messages,
                            "max_tokens": max_tokens
                        }
                        if extra_body:
                            kwargs["extra_body"] = extra_body
                
                # OpenAI SDK
                resp = client.chat.completions.create(**kwargs)

                # 统计 token 消耗
                input_tokens = 0
                output_tokens = 0
                if hasattr(resp, "usage") and resp.usage:
                    input_tokens = resp.usage.prompt_tokens or 0
                    output_tokens = resp.usage.completion_tokens or 0

                # 提取文本内容
                if resp.choices and len(resp.choices) > 0:
                    choice = resp.choices[0]
                    content = choice.message.content
                    finish_reason = getattr(choice, "finish_reason", None)
                    
                    if content:
                        return content, input_tokens, output_tokens
                    
                    # 处理空内容的情况
                    # 对于推理模型（如 Gemini 3 Pro），可能因为达到 max_tokens 限制而只生成了推理内容
                    if finish_reason == "length":
                        # 检查是否有推理 tokens 但没有文本 tokens
                        usage = getattr(resp, "usage", None)
                        if usage and hasattr(usage, "completion_tokens_details"):
                            details = usage.completion_tokens_details
                            reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
                            text_tokens = getattr(details, "text_tokens", 0) or 0
                            if reasoning_tokens > 0 and text_tokens == 0:
                                raise Exception(f"No text content in response: Model hit max_tokens limit ({max_tokens}) "
                                              f"with only reasoning tokens ({reasoning_tokens}). "
                                              f"Try increasing max_tokens or using a simpler prompt.")
                    
                    # 其他情况
                    error_msg = f"No text content in response. Finish reason: {finish_reason or 'unknown'}, Model: {model}"
                    raise Exception(error_msg)
                
                raise Exception(f"No choices in response. Model: {model}")
                
        except Exception as e:
            err = e
            sleep_for = backoff_sec * attempt
            print(f"[LLM] error (attempt {attempt}/{retries}): {e}. sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)
    
    print(f"[LLM] failed after {retries} attempts: {err}")
    return None, 0, 0


def extract_entity_from_question(question: str, answer: str, client: Optional[Anthropic], model: str) -> str:
    """
    从问题中提取关键实体，用于后续搜索
    
    Args:
        question: 当前问题
        answer: 答案
        client: LLM客户端
        model: 模型名称
    
    Returns:
        提取的实体字符串
    """
    
    # Use LLM to extract the key entity from the question
    prompt = f"""
    ## Task description
    You will help increase the reasoning complexity of the following question.
    Please analyze the question and identify ONE word or phrase in the question
    that is most suitable to be treated as an entity whose properties can be
    looked up. The information obtained about this entity will later be used to
    replace the direct mention of the entity in the question so that the
    question becomes more complex and requires multi-step reasoning.

    ## Requirements
    1. The returned word or phrase MUST appear explicitly in the question.
       Do NOT return anything that is only implicitly inferred.
    2. Do NOT choose or rely on information that directly reveals the answer.
       We should avoid leaking the answer through the entity choice.
    3. Only output the single best entity (word or phrase) to search for.
       Do NOT output any explanation or additional text.

    ## Example
    For the question:
      "How many years was Daniel Charbonell's contract with San Francisco Giants when he signed in 2014"
    a good entity to search for is:
      "Daniel Charbonell"

    ## Input
    Question: {question}
    Answer: {answer}
    """
    
    entity, _, _ = call_llm(
        client,
        model,
        prompt,
        retries=2,
        max_tokens=2048,
        thinking={"type": "enabled", "budget_tokens": 1024},
    )
    if entity:
        return entity.strip()
    
    # 回退：返回答案
    return answer.strip()


def call_llm_with_tools(
    client: Optional[Union[Anthropic, Any]],
    model: str,
    messages: List[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_executor: Optional[Any] = None,
    max_iterations: int = 10,
    max_tokens: int = 20000,
    thinking: Optional[Dict] = None,
    proxies: Optional[Dict] = None,
) -> tuple[List[Dict[str, Any]], int, int]:
    """
    支持工具调用的多轮LLM调用函数
    
    Args:
        client: LLM客户端实例
        model: 模型名称
        messages: 消息列表（对话历史）
        system_prompt: 系统提示词
        tools: 工具定义列表（如果为None则自动创建默认工具）
        tool_executor: 工具执行器函数，接收 (tool_name, tool_input) 返回结果
        max_iterations: 最大迭代次数
        max_tokens: 最大生成token数
        thinking: Anthropic thinking 配置
        proxies: 代理配置
    
    Returns:
        (messages, total_input_tokens, total_output_tokens)
        - messages: 完整的对话历史（包括工具调用和结果）
        - total_input_tokens: 总输入token数
        - total_output_tokens: 总输出token数
    """
    if not client:
        return messages, 0, 0
    
    # 导入工具模块
    try:
        from search_utils import web_search
        from scholar_utils import scholar_search
        from sandbox_utils import create_sandbox, execute_code, get_session
    except ImportError as e:
        print(f"[WARN] Failed to import tool modules: {e}")
        web_search = None
        scholar_search = None
        create_sandbox = None
        execute_code = None
        get_session = None
    
    model_type = _detect_model_type(model)
    total_input_tokens = 0
    total_output_tokens = 0
    
    # 默认工具定义
    if tools is None:
        tools = []
        
        # Web search tool
        if web_search:
            if model_type == "anthropic":
                tools.append({
                    "name": "web_search",
                    "description": "Search the web for information. Use this to find facts, background knowledge, or current information about entities, events, or topics.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query string"},
                            "page_num": {"type": "string", "description": "Page index starting from 0. Each page returns 5 results. Default is '0'."}
                        },
                        "required": ["query"]
                    }
                })
            else:
                tools.append({
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web for information. Use this to find facts, background knowledge, or current information about entities, events, or topics.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Search query string"},
                                "page_num": {"type": "string", "description": "Page index starting from 0. Each page returns 5 results. Default is '0'."}
                            },
                            "required": ["query"]
                        }
                    }
                })
        
        # Scholar search tool
        if scholar_search:
            if model_type == "anthropic":
                tools.append({
                    "name": "scholar_search",
                    "description": "Search academic papers and scholarly articles. Use this to find theoretical frameworks, research findings, or academic perspectives.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "q": {"type": "string", "description": "Academic search query string"}
                        },
                        "required": ["q"]
                    }
                })
            else:
                tools.append({
                    "type": "function",
                    "function": {
                        "name": "scholar_search",
                        "description": "Search academic papers and scholarly articles. Use this to find theoretical frameworks, research findings, or academic perspectives.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "q": {"type": "string", "description": "Academic search query string"}
                            },
                            "required": ["q"]
                        }
                    }
                })
        
        # Code execution tool (sandbox)
        if create_sandbox and execute_code:
            if model_type == "anthropic":
                tools.append({
                    "name": "execute_code",
                    "description": "Execute Python code in a sandbox environment. Use this for calculations, simulations, or data processing. The code will be executed and you'll receive the output.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Python code to execute"},
                            "sandbox_id": {"type": "string", "description": "Sandbox ID (optional, will be created if not provided)"}
                        },
                        "required": ["code"]
                    }
                })
            else:
                tools.append({
                    "type": "function",
                    "function": {
                        "name": "execute_code",
                        "description": "Execute Python code in a sandbox environment. Use this for calculations, simulations, or data processing. The code will be executed and you'll receive the output.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {"type": "string", "description": "Python code to execute"},
                                "sandbox_id": {"type": "string", "description": "Sandbox ID (optional, will be created if not provided)"}
                            },
                            "required": ["code"]
                        }
                    }
                })
    
    # 工具执行器
    if tool_executor is None:
        sandbox_id_cache = {}  # 缓存 sandbox_id
        
        def default_tool_executor(tool_name: str, tool_input: Dict[str, Any]) -> Any:
            """默认工具执行器，返回 Anthropic 格式的内容列表"""
            try:
                if tool_name == "web_search" and web_search:
                    query = tool_input.get("query", "")
                    page_num = tool_input.get("page_num", "0")
                    try:
                        page_num = int(page_num) if isinstance(page_num, str) else page_num
                    except:
                        page_num = 0
                    search_result = web_search(query, page_num=page_num, proxies=proxies)
                    
                    # 构建 Anthropic 格式的内容列表
                    tool_content = []
                    MAX_PDF_PAGE = 5
                    
                    # 添加文本结果
                    if search_result.get('text_result', {}).get('count', 0) > 0:
                        text_result = search_result['text_result']
                        tool_content.append({
                            'type': 'text',
                            'text': json.dumps(text_result, ensure_ascii=False, indent=2)
                        })
                        
                        # 处理 HTML 页面中的图片 URL
                        # 从 text_result 中提取 image_urls 并转换为图像块
                        MAX_HTML_IMAGES = 5  # 限制 HTML 图片数量
                        html_image_count = 0
                        for result_item in text_result.get('results', []):
                            if html_image_count >= MAX_HTML_IMAGES:
                                break
                            
                            image_urls = result_item.get('image_urls', [])
                            if not image_urls:
                                continue
                            
                            
                            # image_urls 是 (url, caption) 元组列表
                            for img_url, caption in image_urls:
                                if html_image_count >= MAX_HTML_IMAGES:
                                    break
                                
                                # 下载图片并转换为 base64
                                img_data = _download_image_to_base64(
                                    img_url,
                                    proxies=proxies,
                                    timeout=20.0,
                                    max_bytes=8 * 1024 * 1024
                                )
                                
                                if img_data:
                                    base64_str, media_type = img_data
                                    tool_content.append({
                                        'type': 'image',
                                        'source': {
                                            'type': 'base64',
                                            'media_type': media_type,
                                            'data': base64_str
                                        }
                                    })
                                    html_image_count += 1
                                    
                                    # 可选：添加图片说明文本
                                    if caption:
                                        tool_content.append({
                                            'type': 'text',
                                            'text': f"[Image from {result_item.get('link', 'unknown')}]: {caption[:200]}"
                                        })
                    
                    # 添加图像结果（base64格式，来自 PDF）
                    if search_result.get('img_result', {}).get('count', 0) > 0:
                        for img_re in search_result['img_result']['results']:
                            img_list = img_re.get('content', [])
                            if isinstance(img_list, list):
                                # 限制PDF页数
                                if len(img_list) > MAX_PDF_PAGE:
                                    img_list = img_list[:MAX_PDF_PAGE]
                                # 为每个图像添加 image 块
                                for img in img_list:
                                    tool_content.append({
                                        'type': 'image',
                                        'source': {
                                            'type': 'base64',
                                            'media_type': 'image/png',
                                            'data': img
                                        }
                                    })
                    
                    return tool_content
                
                elif tool_name == "scholar_search" and scholar_search:
                    q = tool_input.get("q", "")
                    result = scholar_search(q, proxies=proxies)
                    # 学术搜索只返回文本
                    return [{
                        'type': 'text',
                        'text': json.dumps(result, ensure_ascii=False, indent=2)
                    }]
                
                elif tool_name == "execute_code" and execute_code and create_sandbox:
                    code = tool_input.get("code", "")
                    sandbox_id = tool_input.get("sandbox_id")
                    
                    if not sandbox_id:
                        # 创建或获取缓存的 sandbox_id
                        if "default" not in sandbox_id_cache:
                            session = get_session()
                            sandbox_id_cache["default"] = create_sandbox(session)
                        sandbox_id = sandbox_id_cache["default"]
                    
                    session = get_session()
                    stdout, stderr = execute_code(session, sandbox_id, code)
                    result = {"stdout": stdout, "stderr": stderr}
                    # 代码执行结果只返回文本
                    return [{
                        'type': 'text',
                        'text': json.dumps(result, ensure_ascii=False, indent=2)
                    }]
                
                else:
                    return [{
                        'type': 'text',
                        'text': f"Tool {tool_name} is not available or not implemented."
                    }]
            except Exception as e:
                return [{
                    'type': 'text',
                    'text': f"Error executing tool {tool_name}: {str(e)}"
                }]
        
        tool_executor = default_tool_executor
    
    # 多轮迭代
    for iteration in range(max_iterations):
        try:
            # 检查是否达到最大迭代次数（最后一次迭代）
            is_last_iteration = (iteration == max_iterations - 1)
            
            if model_type == "anthropic":
                # 如果是最后一次迭代，添加提示让模型基于已有信息完成任务
                if is_last_iteration:
                    # 添加用户消息，明确告诉模型不要再使用工具
                    messages.append({
                        "role": "user",
                        "content": "The number of tool invocations has reached the limit. Please complete the task based on the available information."
                    })
                
                # Anthropic API with tools
                kwargs = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "messages": messages,
                }
                
                if system_prompt:
                    kwargs["system"] = system_prompt
                
                if thinking:
                    kwargs["thinking"] = thinking
                    kwargs["extra_headers"] = {"anthropic-beta": "interleaved-thinking-2025-05-14"}
                
                # 如果是最后一次迭代，不传递 tools 参数，强制模型不使用工具
                # 否则，如果提供了工具，则传递工具参数
                if not is_last_iteration and tools:
                    kwargs["tools"] = tools
                
                resp = client.beta.messages.create(**kwargs) if thinking else client.messages.create(**kwargs)
                
                # 统计 token
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    total_input_tokens += getattr(usage, "input_tokens", 0) or 0
                    total_output_tokens += getattr(usage, "output_tokens", 0) or 0
                
                # 添加助手回复到消息历史
                messages.append({"role": "assistant", "content": resp.content})
                
                # 如果是最后一次迭代，直接结束，不再检查工具调用
                if is_last_iteration:
                    break
                
                # 检查是否有工具调用
                tool_results = []
                has_tool_use = False
                
                for block in resp.content:
                    if hasattr(block, "type") and block.type == "tool_use":
                        has_tool_use = True
                        tool_name = block.name
                        tool_input = block.input
                        tool_use_id = block.id
                        
                        # 执行工具
                        tool_output = tool_executor(tool_name, tool_input)
                        
                        # tool_output 应该是一个列表（Anthropic 格式的内容块）
                        # 如果返回的不是列表，转换为列表
                        if not isinstance(tool_output, list):
                            tool_output = [{'type': 'text', 'text': str(tool_output)}]
                        
                        # 构建工具结果
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": tool_output
                        })
                
                # 如果有工具调用，添加工具结果并继续
                if tool_results:
                    messages.append({"role": "user", "content": tool_results})
                else:
                    # 没有工具调用，结束迭代
                    break
                
                # 检查停止原因
                stop_reason = getattr(resp, "stop_reason", None)
                if stop_reason and stop_reason != "tool_use":
                    break
            
            else:
                # OpenAI 兼容 API
                openai_messages = []
                if system_prompt:
                    openai_messages.append({"role": "system", "content": system_prompt})
                
                # 转换消息格式
                for msg in messages:
                    role = msg.get("role")
                    content = msg.get("content")
                    
                    if role == "assistant" and isinstance(content, list):
                        # 处理 Anthropic 格式的 assistant 消息
                        text_parts = []
                        image_parts = []
                        tool_calls = []
                        for block in content:
                            if isinstance(block, dict):
                                if block.get("type") == "text":
                                    text_parts.append(block.get("text", ""))
                                elif block.get("type") == "image":
                                    # 转换 Anthropic 图像块为 OpenAI 格式
                                    source = block.get("source", {})
                                    if source.get("type") == "base64":
                                        media_type = source.get("media_type", "image/png")
                                        data = source.get("data", "")
                                        data_url = f"data:{media_type};base64,{data}"
                                        image_parts.append({
                                            "type": "image_url",
                                            "image_url": {
                                                "url": data_url
                                            }
                                        })
                                elif block.get("type") == "tool_use":
                                    tool_calls.append({
                                        "id": block.get("id", ""),
                                        "type": "function",
                                        "function": {
                                            "name": block.get("name", ""),
                                            "arguments": json.dumps(block.get("input", {}))
                                        }
                                    })
                            elif hasattr(block, "type"):
                                # 处理 Anthropic SDK 对象
                                if block.type == "text":
                                    text_parts.append(block.text if hasattr(block, "text") else str(block))
                                elif block.type == "tool_use":
                                    tool_calls.append({
                                        "id": block.id if hasattr(block, "id") else "",
                                        "type": "function",
                                        "function": {
                                            "name": block.name if hasattr(block, "name") else "",
                                            "arguments": json.dumps(block.input if hasattr(block, "input") else {})
                                        }
                                    })
                        
                        assistant_msg = {"role": "assistant"}
                        # 组合文本和图像内容
                        if text_parts or image_parts:
                            content_parts = []
                            if text_parts:
                                text_content = "\n".join(text_parts)
                                if image_parts:
                                    # 有图像时，文本和图像都作为数组元素
                                    content_parts.append({
                                        "type": "text",
                                        "text": text_content
                                    })
                                else:
                                    # 只有文本时，直接使用字符串
                                    assistant_msg["content"] = text_content
                            if image_parts:
                                content_parts.extend(image_parts)
                                if text_parts:
                                    # 有文本和图像，使用数组格式
                                    assistant_msg["content"] = content_parts
                                else:
                                    # 只有图像，使用数组格式
                                    assistant_msg["content"] = content_parts
                        if tool_calls:
                            assistant_msg["tool_calls"] = tool_calls
                        openai_messages.append(assistant_msg)
                    elif role == "tool":
                        # 处理工具结果（OpenAI 格式）
                        # OpenAI 格式的 tool 消息应该直接使用 msg 中的字段
                        tool_msg = {
                            "role": "tool",
                            "tool_call_id": msg.get("tool_call_id", ""),
                            "name": msg.get("name", ""),
                            "content": str(content) if content else ""
                        }
                        openai_messages.append(tool_msg)
                    elif role == "user" and isinstance(content, list):
                        # 处理 Anthropic 格式的工具结果
                        # 这种情况在 Anthropic 格式中，工具结果会作为 user 消息的 content
                        # 但在 OpenAI 格式中，工具结果应该作为 tool 消息
                        # 这里暂时跳过，因为工具结果会在执行工具时单独处理
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_result":
                                # 这种情况不应该出现在 OpenAI 格式转换中，但为了兼容性保留
                                pass
                    elif role and content:
                        if isinstance(content, str):
                            openai_messages.append({"role": role, "content": content})
                        elif isinstance(content, list):
                            # 处理包含多种内容类型的消息（文本、图像等）
                            openai_content = []
                            for block in content:
                                if isinstance(block, dict):
                                    if block.get("type") == "text":
                                        openai_content.append({
                                            "type": "text",
                                            "text": block.get("text", "")
                                        })
                                    elif block.get("type") == "image":
                                        # 转换 Anthropic 图像块为 OpenAI 格式
                                        source = block.get("source", {})
                                        if source.get("type") == "base64":
                                            # 构建 data URL
                                            media_type = source.get("media_type", "image/png")
                                            data = source.get("data", "")
                                            data_url = f"data:{media_type};base64,{data}"
                                            openai_content.append({
                                                "type": "image_url",
                                                "image_url": {
                                                    "url": data_url
                                                }
                                            })
                            if openai_content:
                                openai_messages.append({"role": role, "content": openai_content})
                            else:
                                openai_messages.append({"role": role, "content": str(content)})
                        else:
                            openai_messages.append({"role": role, "content": str(content)})
                
                # 如果是最后一次迭代，添加提示消息并强制不使用工具
                if is_last_iteration:
                    openai_messages.append({
                        "role": "user",
                        "content": "The number of tool invocations has reached the limit. Please complete the task based on the available information."
                    })
                

                if "gpt" in model:
                    kwargs = {
                        "model": model,
                        "messages": openai_messages,
                        "max_completion_tokens": max_tokens,
                    }
                else:
                    if False and 'glm' in model:
                        kwargs = {
                            "model": model,
                            "messages": messages,
                            "max_tokens": max_tokens,
                            "extra_body":{
                            "provider":{
                                'order': ['z-ai/fp8'],
                                'allow_fallbacks': False
                            }}
                        }
                    else:
                        kwargs = {
                            "model": model,
                            "messages": messages,
                            "max_tokens": max_tokens
                        }
                
                # 如果是最后一次迭代，不提供工具或强制不使用工具
                if is_last_iteration:
                    # 不传递 tools 参数，或者设置 tool_choice 为 "none"
                    if tools:
                        kwargs["tools"] = tools
                        kwargs["tool_choice"] = "none"  # 强制不使用工具
                elif tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                
                resp = client.chat.completions.create(**kwargs)
                
                # 统计 token
                if hasattr(resp, "usage") and resp.usage:
                    total_input_tokens += resp.usage.prompt_tokens or 0
                    total_output_tokens += resp.usage.completion_tokens or 0
                
                choice = resp.choices[0]
                assistant_content = choice.message.content or ""
                tool_calls = choice.message.tool_calls or []
                
                # 构建 assistant 消息
                assistant_msg = {"role": "assistant", "content": assistant_content}
                if tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in tool_calls
                    ]
                
                messages.append(assistant_msg)
                
                # 如果是最后一次迭代，直接结束，不再执行工具调用
                if is_last_iteration:
                    break
                
                # 执行工具调用
                if tool_calls:
                    tool_results = []
                    for tc in tool_calls:
                        tool_name = tc.function.name
                        try:
                            tool_input = json.loads(tc.function.arguments)
                        except:
                            tool_input = {}
                        
                        tool_output = tool_executor(tool_name, tool_input)
                        
                        # 转换工具输出格式：Anthropic 格式 -> OpenAI 格式
                        # tool_output 是一个列表（Anthropic 格式的内容块）
                        if isinstance(tool_output, list):
                            openai_content = []
                            for block in tool_output:
                                if isinstance(block, dict):
                                    if block.get("type") == "text":
                                        openai_content.append({
                                            "type": "text",
                                            "text": block.get("text", "")
                                        })
                                    elif block.get("type") == "image":
                                        # 转换 Anthropic 图像块为 OpenAI 格式
                                        source = block.get("source", {})
                                        if source.get("type") == "base64":
                                            # 构建 data URL
                                            media_type = source.get("media_type", "image/png")
                                            data = source.get("data", "")
                                            data_url = f"data:{media_type};base64,{data}"
                                            openai_content.append({
                                                "type": "image_url",
                                                "image_url": {
                                                    "url": data_url
                                                }
                                            })
                            
                            # 如果只有文本内容，可以简化为字符串
                            if len(openai_content) == 1 and openai_content[0].get("type") == "text":
                                tool_content = openai_content[0].get("text", "")
                            else:
                                tool_content = openai_content
                        else:
                            # 如果不是列表，直接转换为字符串
                            tool_content = str(tool_output)
                        
                        # OpenAI 格式使用 tool_call_id
                        tool_results.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tool_name,
                            "content": tool_content
                        })
                    
                    if tool_results:
                        messages.extend(tool_results)
                else:
                    # 没有工具调用，结束迭代
                    break
        
        except Exception as e:
            print(f"[LLM_TOOLS] Error at iteration {iteration + 1}: {e}")
            break
    
    return messages, total_input_tokens, total_output_tokens

def _call_llm_stream(
    llm_client,
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    retries: int = 3,
    max_tokens: int = 10000,
    thinking: dict = None,
    extra_body: Optional[Dict[str, Any]] = None,
) -> tuple[Optional[str], int, int]:
    """
    流式调用LLM生成文本，并返回本次调用的 input tokens 和 output tokens。
    自动适配 Anthropic 和 OpenAI 兼容接口。
    
    Args:
        client: LLM客户端实例（Anthropic 或 OpenAI）
        model: 模型名称
        prompt: 用户提示词
        system_prompt: 系统提示词（可选）
        retries: 重试次数
        max_tokens: 最大生成token数
        thinking: Anthropic thinking 配置（仅对 Anthropic 模型有效）
    
    Returns:
        (text, input_tokens, output_tokens)
        - text: LLM生成的文本，如果失败则为 None
        - input_tokens: 本次调用的 input token 数量，如果无法获取则为 0
        - output_tokens: 本次调用的 output token 数量，如果无法获取则为 0
    """
    if not llm_client:
        return None, 0, 0
    
    model_type = _detect_model_type(model)
    err: Optional[Exception] = None
    
    for attempt in range(1, retries + 1):
        try:
            if model_type == "anthropic":
                # Anthropic API 流式调用
                messages = [{"role": "user", "content": prompt}]
                kwargs = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "messages": messages,
                    "stream": True,
                }
                if thinking:
                    kwargs['thinking'] = thinking
                
                if system_prompt:
                    kwargs["system"] = system_prompt
                
                stream = llm_client.messages.stream(**kwargs)
                
                # 累积文本内容
                text_content = ""
                input_tokens = 0
                output_tokens = 0
                
                with stream as s:
                    for event in s:
                        # 处理文本增量
                        if event.type == "content_block_delta":
                            if hasattr(event.delta, "text") and event.delta.text:
                                text_content += event.delta.text
                        # 处理 usage 信息（通常在最后）
                        elif event.type == "message_delta":
                            if hasattr(event.usage, "input_tokens"):
                                input_tokens = event.usage.input_tokens or 0
                            if hasattr(event.usage, "output_tokens"):
                                output_tokens = event.usage.output_tokens or 0
                        elif event.type == "message_stop":
                            # 最终统计信息
                            if hasattr(event, "usage"):
                                usage = event.usage
                                if hasattr(usage, "input_tokens"):
                                    input_tokens = usage.input_tokens or 0
                                if hasattr(usage, "output_tokens"):
                                    output_tokens = usage.output_tokens or 0
                
                if text_content:
                    return text_content, input_tokens, output_tokens
                else:
                    raise Exception("No text content in stream response")
            
            else:
                # OpenAI 兼容 API 流式调用
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                if False and 'glm' in model:
                    kwargs = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "extra_body":{
                            "provider":{
                                'order': ['z-ai/fp8'],
                                'allow_fallbacks': False
                            }},
                        "stream": True
                    }
                else:
                    kwargs = {
                        "model": model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "stream": True
                    }
                    if extra_body:
                        kwargs["extra_body"] = extra_body
                
                stream = llm_client.chat.completions.create(**kwargs)
                
                # 累积文本内容
                text_content = ""
                input_tokens = 0
                output_tokens = 0
                
                for chunk in stream:
                    # 处理文本增量
                    if chunk.choices and len(chunk.choices) > 0:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, "content") and delta.content:
                            text_content += delta.content
                    
                    # 处理 usage 信息（通常在最后）
                    if hasattr(chunk, "usage") and chunk.usage:
                        input_tokens = chunk.usage.prompt_tokens or 0
                        output_tokens = chunk.usage.completion_tokens or 0
                
                if text_content:
                    return text_content, input_tokens, output_tokens
                else:
                    raise Exception("No text content in stream response")
                
        except Exception as e:
            err = e
            import time
            sleep_for = 2.0 * attempt
            print(f"[LLM-STREAM] error (attempt {attempt}/{retries}): {e}. sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)
    
    print(f"[LLM-STREAM] failed after {retries} attempts: {err}")
    raise Exception("No text content in stream response")