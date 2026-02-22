from __future__ import annotations

import os
import time
# 取消 HTTP 代理

import random
import base64
import json
import mimetypes
import re
import requests
import urllib3
from requests.exceptions import ConnectionError, Timeout, SSLError, HTTPError
from typing import Any, Dict, List, Optional, Tuple, Set
from urllib.parse import urljoin, urlparse

# 禁用 SSL 警告（因为使用代理时需要禁用证书验证）
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 假设原来的 reader 还在
from test_search_scholar import ReaderConfig, read, _make_session 
from io import BytesIO

# 导入新的 PDF 处理模块
import pdf_pipeline
from pdf_pipeline import (
    convert_pdf_to_images,
    run_mineru_parsing,
    crop_images_from_json,
    urlfy,
    encode_image_to_base64,
    _guess_mime_from_path,
)

_PDF_URL_HINTS = [
    r"\.pdf($|[?#])",          # .pdf, .pdf?x=, .pdf#...
    r"/pdf/[^/?#]+($|[?#])",   # /pdf/2511.15244
    r"/pdf/[^?#]+($|[?#])",
    r"format=pdf($|&)",
    r"type=pdf($|&)",
    r"download=pdf($|&)",
    r"pdf=1($|&)",
    r"https?://.*/pdf/[^?#]+($|[?#])"
]

# 系统级提示 (仅用于 HTML 分支，PDF 分支使用了 pdf_pipeline 内部的专用 Prompt)
EXTRACTOR_SYSTEM_PROMPT = """
You are a precise web content extraction engine. Always return a single JSON object (not wrapped by a list).

Output fields (all required):
- rationale (string): Explain why the extracted evidence is relevant to the user goal.
- evidence (string): The most relevant, verbatim context from the page. Preserve original wording; include multi-paragraph snippets if needed. Keep inline URLs if they appear in the text.
- summary (string): A concise, logically ordered summary tailored to the user goal.
- critical_visuals (array of strings): **ONLY select from the images you actually saw above** (those provided with "Image N:" labels and their URLs). For each important image that supports the user goal, write a concise caption summarizing what you see in that image, and return it as a markdown link using the exact URL provided: `[caption](url)`. **You MUST actually see the image to include it** - do not select images from the markdown text. If no images were shown to you, or none are relevant, return an empty array.

General rules: stay factual, do not invent data, keep JSON valid, and do not wrap the object in a list.
"""

EXTRACTOR_PROMPT = """Please process the following webpage content and user goal to extract relevant information:

## **Webpage Content**
{webpage_content}

## **User Goal**
{goal}

## **Task Guidelines**
1. **Content Scanning for Rationale**: Locate the **specific sections/data** directly related to the user's goal within the webpage content.
2. **Key Extraction for Evidence**: Identify and extract the **most relevant information** from the content. Do not miss any important information; output the **full original context** of the content as far as possible, it can be more than three paragraphs.
3. **Summary Output for Summary**: Organize into a concise paragraph with logical flow, prioritizing clarity and judging the contribution of the information to the goal.
4. **Critical Visuals Selection**: Below are the images successfully retrieved from this webpage. **Review each image carefully**, and select only those that are relevant to the user goal. For each selected image, write a brief caption describing what you see in the image and its relevance, then format it as `[caption](url)` using the exact URL provided below. **If you did not see any images below, or none are relevant to the goal, return an empty array**.

**Final Output Format using JSON format has "rationale", "evidence", "summary", "critical_visuals"**
"""

def _guess_mime_from_url(url: str) -> str:
    mt, _ = mimetypes.guess_type(url)
    return mt or "application/octet-stream"

def _to_data_url(binary: bytes, mime: str) -> str:
    b64 = base64.b64encode(binary).decode("ascii")
    return f"data:{mime};base64,{b64}"

def _download_binary(
    url: str,
    session: requests.Session,
    timeout: int = 30,
    verify: bool = True,
    max_bytes: Optional[int] = None,
) -> Tuple[bytes, str]:
    """下载二进制并返回 (bytes, content_type)"""
    with session.get(url, stream=True, timeout=timeout, verify=verify, allow_redirects=True) as r:
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        chunks: List[bytes] = []
        size = 0
        for chunk in r.iter_content(chunk_size=1024 * 128):
            if not chunk:
                continue
            chunks.append(chunk)
            size += len(chunk)
            if max_bytes is not None and size > max_bytes:
                raise ValueError(f"Download exceeds max_bytes={max_bytes}: {url}")
        data = b"".join(chunks)
    return data, (ctype or _guess_mime_from_url(url))

def _is_pdf_url(url: str) -> bool:
    u = url.lower()
    return any(re.search(pat, u) for pat in _PDF_URL_HINTS)

def _extract_images_with_captions(md: str, base_url: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    seen = set()
    # 1) markdown image
    for m in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", md):
        alt = (m.group(1) or "").strip()
        raw = (m.group(2) or "").strip().strip('"').strip("'")
        if not raw: continue
        u = urljoin(base_url, raw)
        if u in seen: continue
        seen.add(u)
        out.append((u, alt))
    # 2) html img
    for m in re.finditer(r"<img[^>]*>", md, flags=re.IGNORECASE):
        tag = m.group(0)
        src_m = re.search(r"src=['\"]([^'\"]+)['\"]", tag, flags=re.IGNORECASE)
        if not src_m: continue
        raw = src_m.group(1).strip()
        u = urljoin(base_url, raw)
        alt_m = re.search(r"alt=['\"]([^'\"]*)['\"]", tag, flags=re.IGNORECASE)
        alt = (alt_m.group(1).strip() if alt_m else "")
        if u in seen: continue
        seen.add(u)
        out.append((u, alt))
    return out

def _extract_json_object(raw_str: str) -> Dict[str, Any]:
    """
    容错：从模型输出里“抠”出第一个 JSON object。
    强制要求包含 </T>，否则直接报错。
    """
    if "</T>" in raw_str:
        raw_str = raw_str.split("</T>")[-1]
    else:
        print("no </T>: ", raw_str)
        return {"error": "Missing </T>", "raw_content": raw_str}

    raw_str = raw_str.strip()
    try:
        obj = json.loads(raw_str)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    if "```json" in raw_str:
        try:
            sub = raw_str.split("```json")[1].split("```")[0].strip()
            return json.loads(sub)
        except Exception:
            pass

    try:
        match = re.search(r'\{.*?\}', raw_str, re.S)
        if match:
            return json.loads(match.group(0))
    except Exception:
        pass

    return {"error": "Failed to parse JSON", "raw_content": raw_str}

def _openai_chat_completions(
    *,
    base_url: str,
    api_key: str,
    max_tokens: int,
    model: str,
    messages: List[Dict[str, Any]],
    provider_slug: str = None,
    timeout: int = 360,
    verify_tls: bool = True,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """常规 HTML 流程使用的 OpenAI 调用"""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body: Dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if provider_slug:
        body["provider"] = {"only": [provider_slug], "allow_fallbacks": False}
    if extra_body:
        body.update(extra_body)
    max_retries = 6
        
    for attempt in range(max_retries):
        try:
            # 1. 发起请求
            print(f"尝试第 {attempt + 1} 次请求...")
            r = requests.post(endpoint, headers=headers, data=json.dumps(body), timeout=300, verify=verify_tls)
            r.raise_for_status()
            # 如果是 404, 500, 401 等错误，这行代码会立刻抛出 requests.exceptions.HTTPError
            # 因为下方的 except 没有捕获 HTTPError，所以程序会直接报错停止，不会重试。
            
            # 3. 如果成功，直接返回
            return r.json()

        except (ConnectionError, Timeout, SSLError) as e:
            # ✅ 场景 A：网络连不上、超时、SSL 握手失败 (比如 443 报错)
            print(f"⚠️ 网络/连接层错误: {e}")
            
            if attempt < max_retries - 1:
                time.sleep(3 ** attempt)    # 指数退避等待
                continue  # 继续下一次循环
            else:
                print("❌ 重试次数用尽，抛出网络异常。")
                raise e  # 抛出最后一次的网络异常
        
        except HTTPError as e:
            # ✅ 场景 B：HTTP 5xx 错误（502, 503, 504 等）可以重试
            status_code = e.response.status_code if e.response is not None else 0
            if 500 <= status_code < 600:
                print(f"⚠️ HTTP {status_code} 服务端错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(3 ** attempt)
                    continue
                else:
                    print("❌ 重试次数用尽，抛出 HTTP 异常。")
                    raise e
            else:
                # 4xx 等客户端错误不重试，直接抛出
                raise e

    return None

def _simple_is_http_url(u: str) -> bool:
    try:
        p = urlparse(u)
        return p.scheme in ("http", "https")
    except: return False

def _image_url_to_data_url_simple(u: str, session, *, timeout: int, verify: bool, max_bytes: int) -> Optional[str]:
    try:
        blob, ctype = _download_binary(u, session, timeout=timeout, verify=verify, max_bytes=max_bytes)
        if not (ctype or "").lower().startswith("image/"): return None
        if "svg" in (ctype or "").lower() or "gif" in (ctype or "").lower(): return None
        return _to_data_url(blob, ctype)
    except: return None

def open_url(
    url: str,
    *,
    goal: str,
    save_path: str = None,
    cfg: "ReaderConfig",
    api_key: str,
    gateway_base_url: str = "https://api-gateway.glm.ai/v1",
    model: str = "openrouter:gemini-3-flash-preview",
    mineru_api_url: str = "http://10.178.152.69:7861/file_parse",
    provider_slug: str = None,
    output_root: str = "/tmp/pdf_processing", # 默认临时目录
    max_pdf_pages: int = 20,
    max_images: int = 10,
    proxies: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    统一入口：
      - PDF：下载 -> 保存临时文件 -> 调用 pdf_pipeline (MinerU + Crop)
      - HTML：read(带图) -> 抽图 -> 调用常规 LLM
    """
    dl_sess = _make_session(cfg, proxies=proxies)

    # -------------------------------------------------------
    # 1. 判定是否为 PDF 并处理
    # -------------------------------------------------------
    if _is_pdf_url(url):
        print(f"Detected PDF URL: {url}")
        try:
            # 下载 PDF 二进制
            pdf_bytes, ctype = _download_binary(
                url, dl_sess, timeout=cfg.timeout, verify=cfg.verify_tls, max_bytes=None
            )
            
            # 双重检查：如果后缀不是PDF且ContentType也不是PDF，可能是HTML
            if "pdf" not in ctype and not _is_pdf_url(url):
                print("Content-Type is not PDF, falling back to HTML processing.")
                # Fall through to HTML logic
            else:
                # 确保输出目录存在
                if not os.path.exists(output_root):
                    os.makedirs(output_root)
                
                # 保存临时 PDF 文件 (MinerU 需要文件路径)
                filename = os.path.basename(urlparse(url).path)
                if not filename.endswith(".pdf"):
                    filename = filename + ".pdf"
                
                # 使用 output_root 下的 temp 文件夹来放原始 PDF
                temp_pdf_dir = os.path.join(output_root, "temp_downloads")
                os.makedirs(temp_pdf_dir, exist_ok=True)
                temp_pdf_path = os.path.join(temp_pdf_dir, filename)
                
                with open(temp_pdf_path, "wb") as f:
                    f.write(pdf_bytes)
                
                print(f"PDF saved to {temp_pdf_path}, starting detailed processing...")

                # 调用 PDF Pipeline
                result = pdf_pipeline.process_single_pdf(
                    pdf_path=temp_pdf_path,
                    output_root=output_root,
                    mineru_api_url=mineru_api_url,
                    api_key=api_key,
                    api_base=gateway_base_url,
                    model=model,
                    user_query=goal,
                    max_pages=max_pdf_pages,
                    max_crops=15, # 默认裁剪图数量限制
                    save_path=save_path,  # 保存思考过程和响应
                )
                
                if result:
                    return result
                else:
                    return {"error": "PDF processing failed to return valid JSON."}
                    
        except Exception as e:
            print(f"Error handling PDF: {e}")
            return {"error": str(e)}

    # -------------------------------------------------------
    # 2. HTML 常规处理流程
    # -------------------------------------------------------
    print(f"Processing as Webpage: {url}")
    
    max_read_retries = 6
    md = None
    for attempt in range(max_read_retries):
        try:
            print(f"读取网页，尝试第 {attempt + 1} 次...")
            md = read(url, cfg=cfg, with_images=True, retain_images="all", proxies=proxies)
            break  # 成功则退出循环
        except HTTPError as e:
            status_code = e.response.status_code if e.response is not None else 0
            if 500 <= status_code < 600:
                print(f"⚠️ read() HTTP {status_code} 错误: {e}")
                if attempt < max_read_retries - 1:
                    time.sleep(3 ** attempt)
                    continue
                else:
                    print("❌ read() 重试次数用尽")
                    raise e
            else:
                raise e
        except (ConnectionError, Timeout, SSLError) as e:
            print(f"⚠️ read() 网络错误: {e}")
            if attempt < max_read_retries - 1:
                time.sleep(3 ** attempt)
                continue
            else:
                raise e
    
    if md is None:
        return {"error": "Failed to read webpage after retries."}
    
    images = _extract_images_with_captions(md, base_url=url)
    
    webpage_content = md
    prompt = EXTRACTOR_PROMPT.format(webpage_content=webpage_content, goal=goal)
    user_parts = [{"type": "text", "text": prompt}]

    attached_images: List[Tuple[int, str, str, str]] = []

    # 添加图片选择说明
    user_parts.append({
        "type": "text",
        "text": "\n\n## **Available Images for Selection**\n"
               "**IMPORTANT**: For the `critical_visuals` field, you MUST ONLY select from the images listed below. "
               "Do NOT extract image links from the webpage content above. "
               "Each successfully downloaded image will be clearly labeled with 'Image N' and its original URL.\n"
    })

    img_count = 0
    for img_url, caption in images:
        if max_images is not None and img_count >= max_images:
            break

        # 简单过滤，避免下载太慢
        data_url = _image_url_to_data_url_simple(
            img_url, dl_sess, timeout=cfg.timeout, verify=cfg.verify_tls, max_bytes=8*1024*1024
        )
        if not data_url:
            # 图片下载失败，跳过该图片
            continue

        img_count += 1

        # 明确标注图片编号和原始URL，让模型清楚知道这是可用的图片
        user_parts.append({
            "type": "text",
            "text": f"\n---\n**Image {img_count}**\nOriginal URL: {img_url}"
        })

        # 如果有caption，也附加上
        cap = (caption or "").strip()
        if cap:
            cap = cap[:200]
            user_parts.append({"type": "text", "text": f"Alt text: {cap}"})

        # 实际的图片数据（base64 data URL）
        user_parts.append({"type": "image_url", "image_url": {"url": data_url}})

    # 如果没有成功下载任何图片，明确告知模型
    if img_count == 0:
        user_parts.append({
            "type": "text",
            "text": "\n**No images were successfully downloaded from this webpage.** "
                   "Therefore, you must return an empty array `[]` for the `critical_visuals` field.\n"
        })

    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
        {
            "role": "assistant",
            "content": "Here's a breakdown of my thoughts. I will put my reasoning content between <T> and </T>."
        }
    ]
    
    resp = _openai_chat_completions(
        base_url=gateway_base_url,
        api_key=api_key,
        model=model,
        provider_slug=provider_slug,
        messages=messages,
        timeout=max(360, cfg.timeout),
        verify_tls=cfg.verify_tls,
        extra_body={"reasoning": {"enabled": True}},
        max_tokens=32000,
    )

    content = resp["choices"][0]["message"]["content"]
    out = _extract_json_object(content)
    
    if out.get("error") == "Missing </T>":
        # 如果没有思考过程标记，重试使用 json_object 格式
        resp = _openai_chat_completions(
            base_url=gateway_base_url,
            api_key=api_key,
            model=model,
            provider_slug=provider_slug,
            messages=[
                {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_parts},
            ],
            timeout=max(360, cfg.timeout),
            verify_tls=cfg.verify_tls,
            extra_body={
                "response_format": {"type": "json_object"},
                "reasoning": {"enabled": True}
            },
            max_tokens=32000,
        )
        content = resp["choices"][0]["message"]["content"]
        out = _extract_json_object(content)
        print("Retry open... ", out)
    else:
        # 保存 messages 和 response 到文件
        tmp = {
            "messages": messages,
            "response": resp
        }
        if save_path:
            with open(save_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(tmp, ensure_ascii=False) + "\n")

    return out


# ===========================
# Check 工具：检查论文是否有合适的视觉元素
# ===========================

def _check_html_url(
    paper_url: str,
    *,
    cfg: "ReaderConfig",
    api_key: str,
    gateway_base_url: str,
    model: str,
    provider_slug: str = None,
    dl_sess: requests.Session,
    output_root: str,
    max_images: int = 15,
    proxies: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    处理 HTML URL 的检查逻辑，按照 open_url 的方式处理图像与文本
    """
    print(f"[CHECK-HTML] 开始处理 HTML URL: {paper_url}")
    
    try:
        # 步骤1: 读取网页内容（带图片）
        max_read_retries = 6
        md = None
        for attempt in range(max_read_retries):
            try:
                print(f"[CHECK-HTML] 读取网页，尝试第 {attempt + 1} 次...")
                md = read(paper_url, cfg=cfg, with_images=True, retain_images="all", proxies=proxies)
                break
            except HTTPError as e:
                status_code = e.response.status_code if e.response is not None else 0
                if 500 <= status_code < 600:
                    print(f"⚠️ read() HTTP {status_code} 错误: {e}")
                    if attempt < max_read_retries - 1:
                        time.sleep(3 ** attempt)
                        continue
                    else:
                        print("❌ read() 重试次数用尽")
                        raise e
                else:
                    raise e
            except (ConnectionError, Timeout, SSLError) as e:
                print(f"⚠️ read() 网络错误: {e}")
                if attempt < max_read_retries - 1:
                    time.sleep(3 ** attempt)
                    continue
                else:
                    raise e
        
        if md is None:
            return {
                "has_visual_element": False,
                "reason": "Failed to read webpage after retries.",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        # 步骤2: 提取图片
        images = _extract_images_with_captions(md, base_url=paper_url)
        print(f"[CHECK-HTML] 从网页中提取到 {len(images)} 个图片链接")
        
        # 步骤3: 下载图片并上传到图床
        if not os.path.exists(output_root):
            os.makedirs(output_root)
        
        temp_images_dir = os.path.join(output_root, "temp_html_images")
        os.makedirs(temp_images_dir, exist_ok=True)
        
        image_public_urls = []
        img_count = 0
        
        for img_url, caption in images:
            if max_images is not None and img_count >= max_images:
                break
            
            # 下载图片
            try:
                blob, ctype = _download_binary(
                    img_url, dl_sess, timeout=cfg.timeout, verify=cfg.verify_tls, max_bytes=8*1024*1024
                )
                if not (ctype or "").lower().startswith("image/"):
                    continue
                if "svg" in (ctype or "").lower() or "gif" in (ctype or "").lower():
                    continue
                
                # 保存到临时文件
                img_filename = f"img_{img_count}.jpg"
                temp_img_path = os.path.join(temp_images_dir, img_filename)
                with open(temp_img_path, "wb") as f:
                    f.write(blob)
                
                # 上传到图床
                public_url = urlfy(temp_img_path, proxies=proxies)
                if public_url:
                    image_public_urls.append({
                        "url": public_url,
                        "original_url": img_url,
                        "caption": caption,
                        "index": img_count
                    })
                    img_count += 1
                    print(f"[CHECK-HTML] 成功上传图片 {img_count}/{len(images)} 到图床: {public_url}")
                else:
                    print(f"[CHECK-HTML] 图片上传失败: {img_url}")
                    # 删除临时文件
                    if os.path.exists(temp_img_path):
                        os.remove(temp_img_path)
            except Exception as e:
                print(f"[CHECK-HTML] 下载/上传图片失败 {img_url}: {e}")
                continue
        
        print(f"[CHECK-HTML] 成功上传 {len(image_public_urls)} 个图片到图床")
        
        # 步骤4: 构建消息给模型（按照 open_url 的方式）
        user_content = []
        
        # 添加网页内容
        user_content.append({
            "type": "text",
            "text": f"## **Webpage Content**\n{md}\n\n"
                   f"## **Task**\n"
                   f"Please analyze the webpage content and images above to determine if there are suitable visual elements "
                   f"that can be used to construct knowledge-based visual questions that only highly specialized professionals can answer."
        })
        
        # 添加图片选择说明
        user_content.append({
            "type": "text",
            "text": "\n\n## **Available Images for Selection**\n"
                   "**IMPORTANT**: For the `image_url` field, you MUST ONLY select from the images listed below. "
                   "Each successfully downloaded and uploaded image will be clearly labeled with 'Image N' and its public URL.\n"
        })
        
        # 添加图片（使用 base64 data URL 和 public URL）
        for idx, img_info in enumerate(image_public_urls):
            img_url_orig = img_info["original_url"]
            public_url = img_info["url"]
            caption = img_info.get("caption", "")
            
            # 下载图片转换为 data URL（用于模型查看）
            data_url = _image_url_to_data_url_simple(
                img_url_orig, dl_sess, timeout=cfg.timeout, verify=cfg.verify_tls, max_bytes=8*1024*1024
            )
            if not data_url:
                continue
            
            user_content.append({
                "type": "text",
                "text": f"\n---\n**Image {idx + 1}**\nOriginal URL: {img_url_orig}\nPublic URL: {public_url}"
            })
            
            if caption:
                cap = caption.strip()[:200]
                user_content.append({"type": "text", "text": f"Alt text: {cap}"})
            
            user_content.append({"type": "image_url", "image_url": {"url": data_url}})
        
        if len(image_public_urls) == 0:
            user_content.append({
                "type": "text",
                "text": "\n**No images were successfully downloaded and uploaded from this webpage.** "
                       "Therefore, you must return `has_visual_element: false`.\n"
            })
        
        # 构建 URL 映射（用于验证）
        url_map = {img_info["url"]: img_info for img_info in image_public_urls}
        
        # 构建消息
        messages = [
            {"role": "system", "content": CHECK_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": "Here's my analysis. I will put my reasoning content between <T> and </T>."
            }
        ]
        
        # 调用 LLM
        endpoint = gateway_base_url.rstrip("/") + "/chat/completions"
        headers = {
            'Content-Type': 'application/json',
            "Authorization": f"Bearer {api_key}"
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 16000,
        }
        
        if provider_slug:
            payload["provider"] = {"only": [provider_slug], "allow_fallbacks": False}
        
        max_retries = 6
        resp = None
        for attempt in range(max_retries):
            try:
                print(f"[CHECK-HTML] 尝试第 {attempt + 1} 次 LLM 请求...")
                r = requests.post(endpoint, headers=headers, json=payload, timeout=300)
                r.raise_for_status()
                resp = r.json()
                break
            except (ConnectionError, Timeout, SSLError) as e:
                print(f"⚠️ 网络/连接层错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(3 ** attempt)
                    continue
                else:
                    raise e
            except HTTPError as e:
                status_code = e.response.status_code if e.response is not None else 0
                if 500 <= status_code < 600:
                    print(f"⚠️ HTTP {status_code} 服务端错误: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(3 ** attempt)
                        continue
                    else:
                        raise e
                else:
                    raise e
        
        if resp is None:
            return {
                "has_visual_element": False,
                "reason": "LLM 请求失败",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        content = resp['choices'][0]['message']['content']
        
        # 提取 </T> 后的 JSON 内容
        if "</T>" in content:
            content = content.split("</T>")[-1].strip()
        
        # 简单清洗 Markdown 标记
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        try:
            result = json.loads(content)
        except Exception as e:
            print(f"[CHECK-HTML] 解析失败: {e}")
            # 如果解析失败，尝试使用 json_object 格式重试
            print(f"[CHECK-HTML] 第一次解析失败，尝试使用 json_object 格式重试...")
            payload_retry = {
                "model": model,
                "messages": [
                    {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.1,
                "max_tokens": 16000,
                "response_format": {"type": "json_object"},
            }
            if provider_slug:
                payload_retry["provider"] = {"only": [provider_slug], "allow_fallbacks": False}
            
            response = requests.post(endpoint, headers=headers, json=payload_retry, timeout=300)
            response.raise_for_status()
            res_json = response.json()
            resp = res_json
            content = res_json['choices'][0]['message']['content']
            
            if "</T>" in content:
                content = content.split("</T>")[-1].strip()
            
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
        
        # 提取usage信息
        usage_info = {}
        if "usage" in resp:
            usage = resp["usage"]
            usage_info["input_tokens"] = usage.get("prompt_tokens", 0)
            usage_info["output_tokens"] = usage.get("completion_tokens", 0)
        else:
            usage_info["input_tokens"] = 0
            usage_info["output_tokens"] = 0
        
        # 验证结果格式
        if "error" in result:
            return {
                "has_visual_element": False,
                "reason": f"LLM 分析失败: {result.get('error', 'Unknown error')}",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": usage_info
            }
        
        # 确保返回格式正确
        if not isinstance(result, dict):
            if isinstance(result, str):
                result = json.loads(result)
            elif isinstance(result, list):
                result = result[0]
            else:
                return {
                    "has_visual_element": False,
                    "reason": "LLM 返回的格式不正确",
                    "image_url": None,
                    "question": None,
                    "answer": None,
                    "usage": usage_info
                }
        
        has_visual = result.get("has_visual_element", False)
        
        if has_visual:
            image_url = result.get("image_url")
            question = result.get("question")
            answer = result.get("answer")
            
            # 验证必要字段
            if not image_url or not question:
                return {
                    "has_visual_element": False,
                    "reason": "LLM 返回 has_visual_element=true 但缺少 image_url 或 question",
                    "image_url": None,
                    "question": None,
                    "answer": None,
                    "usage": usage_info
                }
            
            # 验证 image_url 是否在提供的 URL 列表中
            if image_url not in url_map:
                print(f"[CHECK-HTML] 警告: LLM 返回的 image_url 不在提供的 URL 列表中，但继续使用")
            
            print(f"[CHECK-HTML] 找到合适的视觉元素!")
            print(f"[CHECK-HTML] Image URL: {image_url}")
            print(f"[CHECK-HTML] Question: {question[:100]}...")
            if answer:
                print(f"[CHECK-HTML] Answer: {answer[:100]}...")
            
            return {
                "has_visual_element": True,
                "reason": result.get("reason", "找到合适的视觉元素"),
                "image_url": image_url,
                "question": question,
                "answer": answer,
                "usage": usage_info
            }
        else:
            reason = result.get("reason", "未找到合适的视觉元素")
            print(f"[CHECK-HTML] 未找到合适的视觉元素: {reason[:100]}...")
            
            return {
                "has_visual_element": False,
                "reason": reason,
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": usage_info
            }
    
    except Exception as e:
        print(f"[CHECK-HTML] 发生错误: {e}")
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

CHECK_SYSTEM_PROMPT = """
你是一名负责筛选“人类顶尖专家级（HLE, High-Level Expert）”难题的资深学术编辑。你的核心任务是审查给定的论文及其视觉元素，**极其严苛**地判断是否能基于此构造出只有该领域 **博士候选人或资深从业者** 才能回答的超高难度题目。

我们的目标是“宁缺毋滥”。如果视觉元素不够硬核、问题不够深度，必须果断放弃。

### **核心判断逻辑**

你必须依次执行以下审查步骤，只要有任意一步不满足，立即将 `has_visual_element` 设为 `false`：

#### **第一步：视觉元素类型审查（负面过滤）**
以下类型的视觉元素**绝对不符合**标准，必须直接拒绝：
1.  **统计图表**：常规的柱状图、折线图、饼图、散点图、箱线图等（除非包含极其罕见且反直觉的数据模式）。
2.  **流程图/示意图**：算法流程图、系统架构图、概念模型图、简单的生物循环示意图。
3.  **文本主导图**：主要由文字框或表格构成的图片，或通过OCR技术即可直接获取答案的图片。
4.  **宏观物体照**：无需专业背景即可识别的普通物体、风景、通用设备照片。
5.  **基础教学图**：本科教科书级别的解剖图、基础化学结构式、经典物理实验装置图。

#### **第二步：专业深度审查（HLE标准）**
只有包含**高密度原始信息**的视觉元素才合格：
1.  **原始数据图像**：如病理切片（HE染色、IHC等）、复杂的波谱图（NMR, MS, XRD等且需结合特定峰值分析）、遥感多光谱图像、地质层析成像、高能物理粒子轨迹等。
2.  **极需领域经验**：必须依赖长期的专业训练（如医生阅片、材料科学家看电镜图）才能解读的图像。
3.  **不可替代性**：如果不看图，仅凭题目中的文字绝对无法回答问题；且图片中的关键特征无法用简单的自然语言描述清楚。

#### **第三步：问题设计审查**
1.  **拒绝“找不同”或“读数”**：不能问“图A和图B有什么区别”或“图3中X的值是多少”。
2.  **拒绝“名词解释”**：不能问“这是什么器官”或“这是什么仪器”，除非该识别需要极深的病理或工程学特征分析。
3.  **必须包含推理**：问题必须难度类似“基于图中显示的[微观特征X]，结合[实验条件Y]，推断[结论Z]”的形式。
4.  **推荐结合论文信息**: 问题在设计时可以借助论文中对该视觉信息的描述（如描述图中细胞所属细胞类型），但注意作答者理应只需足够的知识水平便能回答问题，不需完全找到该论文，避免设计“根据该图来源论文，回答那篇论文中验证的核心结论”等必须完全获知论文细节的问题。
4.  **答案明确可验证**: 问题的答案应是明确的短语而非一段论述，便于验证是否正确。

---

### **输出格式**

返回一个 JSON 对象：
- `has_visual_element` (boolean): **严格判定**。仅当图片属于“原始高维数据”且能提出“博士级难题”时为 true，否则一律为 false。
- `reason` (string):
    - 若为 false：明确指出原因（例如：“这是统计图表，属于直观数据”、“这是本科生级别的基础解剖图”、“通过OCR可直接读取答案”）。
    - 若为 true：简述该视觉元素的专业壁垒在哪里（例如：“需要通过特异性染色特征区分罕见亚型”）。
- `image_url` (string, optional): 合格图片的 Public URL，绝对不能是Figure 2, Page 1这种，作答者从合理的url获取图片，而不被提供论文。
- `question` (string, optional): 只有 `has_visual_element` 为 true 时提供。题目必须通过视觉特征进行深度推理。
- `answer` (string, optional): 对应的简短确切答案（短语或数字）。

### **自我验证清单（Self-Reflection）**
在生成 JSON 前，请在内心进行以下测试，若任何一个答案为“是”，则设置 `has_visual_element: false`：
1.  **本科生测试**：本专业的本科优等生能否通过查阅教科书在5分钟内回答？（是 -> 拒绝）
2.  **文字替代测试**：如果我把图片删掉，只把图片标题和图注给人类看，人类能猜出答案吗？（是 -> 拒绝）
3.  **OCR测试**：答案是否直接写在图片里的文字标签或图例中？（是 -> 拒绝）
4.  **直观测试**：是否一眼就能看懂趋势（如“A比B高”）？（是 -> 拒绝）

### **示例**

**负面示例（必须拒绝）：**
- **场景**：一张显示模型准确率随Epoch变化的折线图。
- **输出**：`{"has_visual_element": false, "reason": "属于常规统计图表，仅需基础读图能力，无需领域深层知识。"}`

- **场景**：一张带有标签的简单光合作用流程示意图。
- **输出**：`{"has_visual_element": false, "reason": "属于概念示意图，包含大量文本提示，属于通识教育范畴。"}`

**正面示例（予以通过）：**
- **场景**：电子显微镜下的特定合金晶格位错图像。
- **问题**：观察图C中的晶界特征，该合金在经过1200°C退火处理后，析出的主要第二相颗粒呈现何种具体的取向关系（Orientation Relationship）？
- **输出**：`{"has_visual_element": true, "reason": "需要材料学专家识别TEM衍射花样及微观组织形态", ...}`
"""

# CHECK_PROMPT = """请分析以下PDF论文，判断是否有合适的视觉元素能够结合论文内容构造出只有高度专业从事者才能回答出的知识性视觉问题。

# ## **任务要求**

# 1. **仔细分析论文中的所有视觉元素**（图片、图表、示意图等）
#    - 首先查看完整的PDF页面，了解论文的整体内容和结构
#    - 然后查看裁剪后的具体视觉元素（图片、表格等）
   
# 2. **评估每个视觉元素**：
#    - 是否与专业知识紧密相关？
#    - 是否清晰可读？
#    - 论文中是否有足够的上下文来解释该视觉元素？
#    - 基于该视觉元素能否设计出需要高度专业知识才能回答的问题？
   
# 3. **选择最合适的视觉元素**（如果有）：
#    - 选择最能体现专业深度的视觉元素
#    - 确保该视觉元素能够支持设计高度专业的问题
#    - 必须使用提供的 Public URL（在裁剪元素的元数据中）
   
# 4. **设计专业问题**（如果有合适的视觉元素）：
#    - 问题必须基于论文中的视觉元素和内容
#    - 问题必须需要该领域的深度专业知识才能回答
#    - 问题不能是简单的识别或常识问题
#    - 问题应该能够通过观察视觉元素并结合论文内容来回答

# **输出格式**：返回 JSON 对象，包含 `has_visual_element`, `reason`, `image_url` (如果合适，必须是提供的Public URL之一), `question` (如果合适)
# """


def check(
    paper_url: str,
    *,
    cfg: "ReaderConfig" = None,
    api_key: str = None,
    gateway_base_url: str = "https://api-gateway.glm.ai/v1",
    model: str = "openrouter:gemini-3-pro-preview",
    provider_slug: str = None,
    mineru_api_url: str = None,
    output_root: str = "/tmp/pdf_processing",
    max_pdf_pages: int = 20,
    max_crops: int = 15,
    proxies: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    检查论文是否有合适的视觉元素能够结合论文内容构造出只有高度专业从事者才能回答出的知识性视觉问题。
    
    该函数会：
    1. 判断是否为 PDF URL
    2. 如果是 PDF，下载并处理（转换为图片、MinerU解析、裁剪）
    3. 使用 LLM 分析视觉元素并设计问题
    
    Args:
        paper_url: 论文URL
        cfg: ReaderConfig 配置对象
        api_key: API密钥
        gateway_base_url: API网关基础URL
        model: 模型名称
        provider_slug: 提供商标识
        mineru_api_url: MinerU API URL
        output_root: 输出根目录
        max_pdf_pages: 最大PDF页数
        max_crops: 最大裁剪图片数量
        proxies: 代理配置
    
    Returns:
        包含以下字段的字典：
        - has_visual_element (bool): 是否有合适的视觉元素
        - reason (str): 如果不合适，说明原因；如果合适，简要说明
        - image_url (str, optional): 如果有合适的视觉元素，返回图片URL
        - question (str, optional): 如果有合适的视觉元素，返回设计的问题
    """
    print(f"[CHECK] 开始检查论文: {paper_url}")
    
    try:
        dl_sess = _make_session(cfg, proxies=proxies)
        
        # 步骤1: 判断是否为 PDF URL
        is_pdf = _is_pdf_url(paper_url)
        
        # 如果不是 PDF，按 HTML 处理
        if not is_pdf:
            print(f"[CHECK] 检测到 HTML URL，按网页处理...")
            return _check_html_url(
                paper_url=paper_url,
                cfg=cfg,
                api_key=api_key,
                gateway_base_url=gateway_base_url,
                model=model,
                provider_slug=provider_slug,
                dl_sess=dl_sess,
                output_root=output_root,
                max_images=max_crops,  # 使用 max_crops 作为 max_images
                proxies=proxies,
            )
        
        # 步骤2: 下载 PDF
        print(f"[CHECK] 检测到 PDF URL，开始下载...")
        
        try:
            pdf_bytes, ctype = _download_binary(
                paper_url, dl_sess, timeout=cfg.timeout, verify=cfg.verify_tls, max_bytes=None
            )
        except Exception as e:
            print(f"[CHECK] 下载 PDF 失败: {str(e)}")
            return {
                "has_visual_element": False,
                "reason": f"Unable to download PDF: {str(e)}",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        # 双重检查：如果后缀不是PDF且ContentType也不是PDF，可能是HTML，按HTML处理
        if "pdf" not in ctype.lower() and not _is_pdf_url(paper_url):
            print(f"[CHECK] 下载的文件不是 PDF 格式 ({ctype})，按 HTML 处理...")
            return _check_html_url(
                paper_url=paper_url,
                cfg=cfg,
                api_key=api_key,
                gateway_base_url=gateway_base_url,
                model=model,
                provider_slug=provider_slug,
                dl_sess=dl_sess,
                output_root=output_root,
                max_images=max_crops,
                proxies=proxies,
            )
        
        # 步骤3: 保存临时 PDF 文件
        if not os.path.exists(output_root):
            os.makedirs(output_root)
        
        temp_pdf_dir = os.path.join(output_root, "temp_downloads")
        os.makedirs(temp_pdf_dir, exist_ok=True)
        
        filename = os.path.basename(urlparse(paper_url).path)
        if not filename.endswith(".pdf"):
            filename = filename + ".pdf"
        
        temp_pdf_path = os.path.join(temp_pdf_dir, filename)
        
        with open(temp_pdf_path, "wb") as f:
            f.write(pdf_bytes)
        
        print(f"[CHECK] PDF 已保存到 {temp_pdf_path}，开始处理...")
        
        # 步骤4: 处理 PDF（类似 pdf_pipeline.process_single_pdf）
        from pathlib import Path
        pdf_path = Path(temp_pdf_path).resolve()
        pdf_name = pdf_path.stem
        
        # 建立目录结构
        base_output_dir = os.path.join(output_root, pdf_name)
        pages_dir = os.path.join(base_output_dir, "pages")
        mineru_dir = os.path.join(base_output_dir, "mineru")
        crops_dir = os.path.join(base_output_dir, "crops")
        os.makedirs(base_output_dir, exist_ok=True)
        
        # 4.1 PDF -> Images
        print(f"[CHECK] 将 PDF 转换为图片...")
        convert_pdf_to_images(str(pdf_path), pages_dir, pdf_pipeline.DPI)
        
        # 4.2 MinerU 解析
        print(f"[CHECK] 使用 MinerU 解析 PDF...")
        actual_mineru_dir = run_mineru_parsing(str(pdf_path), mineru_dir, mineru_api_url)
        
        image_list = []
        if actual_mineru_dir:
            # MinerU 成功，开始裁剪
            target_dir = os.path.join(actual_mineru_dir, pdf_name, "auto")
            if not os.path.exists(target_dir):
                target_dir = actual_mineru_dir
            
            image_list_path = os.path.join(base_output_dir, "image_list.json")
            image_list = crop_images_from_json(pdf_name, pages_dir, target_dir, crops_dir, image_list_path)
            print(f"[CHECK] 找到 {len(image_list)} 个视觉元素（图片/表格）")
        
        # 4.3 上传裁剪后的图片到图床
        print(f"[CHECK] 上传裁剪后的图片到图床...")
        crop_public_urls = []
        for item in image_list:
            crop_abs = item.get('abs_crop_path')
            if not crop_abs or not os.path.exists(crop_abs):
                continue
            url = urlfy(crop_abs, proxies=proxies)
            if url:
                crop_public_urls.append({
                    "id": item.get("id"),
                    "url": url
                })
        
        print(f"[CHECK] 成功上传 {len(crop_public_urls)} 个图片到图床")
        
        # 步骤5: 调用 LLM 分析视觉元素并设计问题
        print(f"[CHECK] 调用 LLM 分析视觉元素并设计问题...")
        
        # 准备页面文件列表
        page_files = sorted([f for f in os.listdir(pages_dir) if f.startswith("page_") and f.endswith(".png")])
        page_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
        if max_pdf_pages is not None:
            page_files = page_files[:max_pdf_pages]
        
        # 构建 URL 映射
        url_map = {item["id"]: item["url"] for item in crop_public_urls if "id" in item and "url" in item}
        
        # 构建用户消息内容
        # user_content = [{"type": "text", "text": CHECK_PROMPT}]
        user_content = []

        # 添加完整页面
        for page_idx, page_file in enumerate(page_files):
            page_path = os.path.join(pages_dir, page_file)
            base64_img = encode_image_to_base64(page_path)
            mime = _guess_mime_from_path(page_path)
            user_content.append({"type": "text", "text": f"Page {page_idx + 1} (full page screenshot)."})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_img}"}})
        
        # 添加裁剪后的视觉元素
        if image_list:
            user_content.append({"type": "text", "text": "Now the cropped figures/tables follow. Each crop is preceded by its metadata."})
        
        crops_added = 0
        for item in image_list:
            if max_crops is not None and crops_added >= max_crops:
                break
            
            if item.get("type") not in {"image", "table"}:
                continue
                
            crop_abs = item.get("abs_crop_path")
            if not crop_abs or not os.path.exists(crop_abs):
                continue
            
            crops_added += 1
            page_id = item.get("page_idx")
            display_page_num = page_id + 1 if page_id is not None else "Unknown"
            
            caption = None
            if item.get('type') == 'table':
                caption = item.get('table_caption')
            else:
                caption = item.get('image_caption')
            
            caption_str = f"Caption: {caption}" if caption else "Caption: None"
            bbox = item.get("bbox")
            
            # 获取 public URL
            p_url = url_map.get(item.get("id"))
            url_line = f"Public URL: {p_url}" if p_url else "Public URL: None (Do not use in critical_visuals)"
            
            desc = (
                f"Crop {crops_added} ({item.get('type')})\n"
                f"{caption_str}\n"
                f"Location: Page {display_page_num}, BBox: {bbox}\n"
                f"{url_line}"
            )
            
            base64_img = encode_image_to_base64(crop_abs)
            mime = _guess_mime_from_path(crop_abs)
            
            user_content.append({"type": "text", "text": desc})
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_img}"}})
        
        # 构建消息
        messages = [
            {"role": "system", "content": CHECK_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": "Here's my analysis. I will put my reasoning content between <T> and </T>."
            }
        ]
        
        # 调用 LLM
        endpoint = gateway_base_url.rstrip("/") + "/chat/completions"
        headers = {
            'Content-Type': 'application/json',
            "Authorization": f"Bearer {api_key}"
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 16000,
        }
        
        if provider_slug:
            payload["provider"] = {"only": [provider_slug], "allow_fallbacks": False}
        
        max_retries = 6
        resp = None
        for attempt in range(max_retries):
            try:
                print(f"[CHECK] 尝试第 {attempt + 1} 次 LLM 请求...")
                r = requests.post(endpoint, headers=headers, json=payload, timeout=300)
                r.raise_for_status()
                resp = r.json()
                break
            except (ConnectionError, Timeout, SSLError) as e:
                print(f"⚠️ 网络/连接层错误: {e}")
                if attempt < max_retries - 1:
                    time.sleep(3 ** attempt)
                    continue
                else:
                    raise e
            except HTTPError as e:
                status_code = e.response.status_code if e.response is not None else 0
                if 500 <= status_code < 600:
                    print(f"⚠️ HTTP {status_code} 服务端错误: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(3 ** attempt)
                        continue
                    else:
                        raise e
                else:
                    raise e
        
        if resp is None:
            return {
                "has_visual_element": False,
                "reason": "LLM 请求失败",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        
        content = resp['choices'][0]['message']['content']
        
        # 提取 </T> 后的 JSON 内容
        if "</T>" in content:
            content = content.split("</T>")[-1].strip()
        
        # 简单清洗 Markdown 标记
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        try:
            result = json.loads(content)
        except Exception as e:
            print(f"[CHECK] 解析失败: {e}")
            # 如果解析失败，尝试使用 json_object 格式重试
            print(f"[CHECK] 第一次解析失败，尝试使用 json_object 格式重试...")
            payload_retry = {
                "model": model,
                "messages": [
                    {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.1,
                "max_tokens": 16000,
                "response_format": {"type": "json_object"},
            }
            if provider_slug:
                payload_retry["provider"] = {"only": [provider_slug], "allow_fallbacks": False}
            
            response = requests.post(endpoint, headers=headers, json=payload_retry, timeout=300)
            response.raise_for_status()
            res_json = response.json()
            # 更新resp以便提取usage信息
            resp = res_json
            content = res_json['choices'][0]['message']['content']
            
            if "</T>" in content:
                content = content.split("</T>")[-1].strip()
            
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            
            result = json.loads(content)
        
        # 提取usage信息（在验证结果格式之前）
        usage_info = {}
        if "usage" in resp:
            usage = resp["usage"]
            usage_info["input_tokens"] = usage.get("prompt_tokens", 0)
            usage_info["output_tokens"] = usage.get("completion_tokens", 0)
        else:
            usage_info["input_tokens"] = 0
            usage_info["output_tokens"] = 0
        
        # 验证结果格式
        if "error" in result:
            return {
                "has_visual_element": False,
                "reason": f"LLM 分析失败: {result.get('error', 'Unknown error')}",
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": usage_info
            }
        
        # 提取usage信息（在验证结果格式之前）
        usage_info = {}
        if "usage" in resp:
            usage = resp["usage"]
            usage_info["input_tokens"] = usage.get("prompt_tokens", 0)
            usage_info["output_tokens"] = usage.get("completion_tokens", 0)
        else:
            usage_info["input_tokens"] = 0
            usage_info["output_tokens"] = 0
        
        # 确保返回格式正确
        if not isinstance(result, dict):
            if isinstance(result, str):
                result = json.loads(result)
            elif isinstance(result, list):
                result = result[0]
            else:
                return {
                    "has_visual_element": False,
                    "reason": "LLM 返回的格式不正确",
                    "image_url": None,
                    "question": None,
                    "answer": None,
                    "usage": usage_info
                }
        has_visual = result.get("has_visual_element", False)
        
        if has_visual:
            image_url = result.get("image_url")
            question = result.get("question")
            answer = result.get("answer")
            
            # 验证必要字段
            if not image_url or not question:
                return {
                    "has_visual_element": False,
                    "reason": "LLM 返回 has_visual_element=true 但缺少 image_url 或 question",
                    "image_url": None,
                    "question": None,
                    "answer": None,
                    "usage": usage_info
                }
            
            # 验证 image_url 是否在提供的 URL 列表中
            if image_url not in url_map.values():
                print(f"[CHECK] 警告: LLM 返回的 image_url 不在提供的 URL 列表中，但继续使用")
            
            print(f"[CHECK] 找到合适的视觉元素!")
            print(f"[CHECK] Image URL: {image_url}")
            print(f"[CHECK] Question: {question[:100]}...")
            if answer:
                print(f"[CHECK] Answer: {answer[:100]}...")
            
            return {
                "has_visual_element": True,
                "reason": result.get("reason", "找到合适的视觉元素"),
                "image_url": image_url,
                "question": question,
                "answer": answer,
                "usage": usage_info
            }
        else:
            reason = result.get("reason", "未找到合适的视觉元素")
            print(f"[CHECK] 未找到合适的视觉元素: {reason[:100]}...")
            
            return {
                "has_visual_element": False,
                "reason": reason,
                "image_url": None,
                "question": None,
                "answer": None,
                "usage": usage_info
            }
    
    except Exception as e:
        print(f"[CHECK] 发生错误: {e}")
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


if __name__ == '__main__':
    # 测试代码 - 从环境变量读取配置
    cfg = ReaderConfig(
        authorization=os.getenv("READER_AUTHORIZATION", "anonymous"),
        timeout=int(os.getenv("READER_TIMEOUT", "180"))
    )
    
    # 示例：PDF 测试
    resp = check(
        # url="https://journals.openedition.org/palimpsestes/5538?lang=en",
        # goal="Find information about a 2009 interview where the interviewer (who wrote this article) spoke to an interviewee who grew up with Yiddish-speaking mother, learned French at 12, was told by a client they had 'too much ego' to do their job, and had a first partner who was a Uruguayan literary critic. Also confirm if the author MC Guzmán is the interviewer, and if she worked in Hispanic Studies.",
        paper_url="https://arxiv.org/pdf/1706.03762",
        cfg=cfg,
        api_key=os.getenv("DEEPSEEK_API_KEY", "sk-Bi1LTfq4y0Z5DPUT70AyHraNiByHx3H0"),
        gateway_base_url=os.getenv("GLM_GATEWAY_BASE_URL", "https://api-gateway.glm.ai/v1"),
        # mineru_api_url=os.getenv("MINERU_API_URL", "http://172.20.101.166:7861/file_parse"),
        mineru_api_url=random.choice(os.getenv("MINERU_API_URLS", "http://172.20.101.166:7861/file_parse").split(",")).strip(),
        model=os.getenv("MODEL_NAME", "gemini-3-flash-preview"),
        output_root=os.getenv("PDF_OUTPUT_ROOT", "/workspace/ocr_document_data/lizhijie/deepresearch-v/test_pdf_out"),
        proxies={"http":"http://httpproxy.glm.ai:8888", "https":"http://httpproxy.glm.ai:8888"}
        # provider_slug="google-ai-studio"
    )
    
    print(json.dumps(resp, indent=2, ensure_ascii=False))