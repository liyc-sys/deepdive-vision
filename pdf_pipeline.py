import os
import json
import fitz  # PyMuPDF
import requests
import base64
from pathlib import Path
from PIL import Image
from io import BytesIO
from requests.exceptions import ConnectionError, Timeout, SSLError, HTTPError
from typing import Any, Dict, List, Optional, Tuple
import time
import random
# ---------------------------------------------------------
# Configuration Defaults (从环境变量读取)
# ---------------------------------------------------------
DPI = int(os.getenv("PDF_DPI", "120"))  # PDF 转图片的分辨率
IMAGE_HOST_URL = os.getenv("IMAGE_HOST_URL", "https://up.i.nekoai.one")
IMAGE_HOST_KEY = os.getenv("IMAGE_HOST_KEY", "glm")

# ---------------------------------------------------------
# 1. PDF Processing & Cropping
# ---------------------------------------------------------

def convert_pdf_to_images(pdf_path, output_dir, dpi=DPI):
    """将 PDF 的每一页转换为图片"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # print(f"Converting PDF to images: {pdf_path} -> {output_dir}")
    try:
        doc = fitz.open(pdf_path)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_path = os.path.join(output_dir, f"page_{i}.png")
            pix.save(out_path)
        
        doc.close()
        return True
    except Exception as e:
        print(f"Error converting PDF to images: {e}")
        return False

def run_mineru_parsing(pdf_path, output_dir, api_url):
    """使用 API 方式调用 MinerU 解析 PDF"""
    if not os.path.exists(pdf_path):
        print(f"错误: 文件 {pdf_path} 不存在")
        return None

    # 准备文件数据
    files = [
        ('files', (os.path.basename(pdf_path), open(pdf_path, 'rb'), 'application/pdf'))
    ]

    # 准备表单参数
    data = {
        "output_dir": output_dir,
        "backend": "pipeline",
        "parse_method": "auto",
        "formula_enable": "false",
        "table_enable": "true",
        "return_md": "true",
        "return_middle_json": "true",
        "return_model_output": "false",
        "return_content_list": "true",
        "return_images": "true",
        "response_format_zip": "false",
        "lang_list": ["ch", "en"],
        "start_page_id": 0,
    }

    try:
        # print(f"正在上传并处理文件: {pdf_path} ...")
        response = requests.post(api_url, files=files, data=data, timeout=300)

        if response.status_code == 200:
            try:
                result = response.json()
                # MinerU API 返回的 output_dir 通常是请求中的 output_dir
                # 但实际文件会生成在 output_dir/{pdf_filename_without_ext}/auto/ 下
                if "output_dir" in result:
                    return result["output_dir"]
                else:
                    return output_dir
            except json.JSONDecodeError:
                print("响应不是有效的 JSON")
                return None
        else:
            print(f"MinerU 请求失败: {response.status_code} - {response.text}")
            return None

    except requests.exceptions.RequestException as e:
        print(f"发生网络错误: {e}")
        return None
    finally:
        files[0][1][1].close()

def crop_images_from_json(pdf_name, pages_dir, mineru_output_dir, crops_output_dir, image_list_output_path):
    """根据 MinerU 生成的 JSON 裁剪图片"""
    # 修正路径：MinerU 通常会在输出目录下建立 {pdf_name}/auto 目录
    json_path = os.path.join(mineru_output_dir, f"{pdf_name}_content_list.json")
    
    if not os.path.exists(json_path):
        # 尝试备用路径，防止 API 版本差异
        alt_path = os.path.join(mineru_output_dir, "auto", f"{pdf_name}_content_list.json")
        if os.path.exists(alt_path):
            json_path = alt_path
        else:
            print(f"Content list JSON not found: {json_path}")
            return []

    if not os.path.exists(crops_output_dir):
        os.makedirs(crops_output_dir)

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            content_list = json.load(f)
        
        image_items = []
        for idx, item in enumerate(content_list):
            if item.get("type") in ["image", "table"]:
                page_idx = item.get("page_idx")
                bbox = item.get("bbox")
                
                if page_idx is None or not bbox:
                    continue
                
                item_data = item.copy()
                item_data['id'] = idx
                
                page_image_path = os.path.join(pages_dir, f"page_{page_idx}.png")
                if not os.path.exists(page_image_path):
                    continue
                
                try:
                    with Image.open(page_image_path) as img:
                        img_w, img_h = img.size
                        x0, y0, x1, y1 = bbox
                        crop_box = (
                            int(x0 / 1000.0 * img_w),
                            int(y0 / 1000.0 * img_h),
                            int(x1 / 1000.0 * img_w),
                            int(y1 / 1000.0 * img_h)
                        )
                        cropped_img = img.crop(crop_box)
                        
                        # 命名逻辑
                        original_img_path = item.get("img_path")
                        if original_img_path:
                            stem = Path(original_img_path).stem
                            crop_filename = f"{stem}.png"
                        else:
                            crop_filename = f"{item.get('type')}_{idx}_page_{page_idx}.png"

                        crop_path = os.path.join(crops_output_dir, crop_filename)
                        cropped_img.save(crop_path)
                        
                        item_data['abs_crop_path'] = os.path.abspath(crop_path)
                        image_items.append(item_data)
                except Exception as e:
                    print(f"Error cropping image index {idx}: {e}")
        
        with open(image_list_output_path, 'w', encoding='utf-8') as f:
            json.dump(image_items, f, ensure_ascii=False, indent=4)
        
        return image_items
    except Exception as e:
        print(f"Error processing JSON for cropping: {e}")
        return []

# ---------------------------------------------------------
# 2. Upload Function
# ---------------------------------------------------------

def urlfy(image_path, oversea=True, proxies: Optional[Dict[str, str]] = None):
    """Upload image to image host and return URL"""
    try:
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
            
        headers = {'Content-Type': 'image/jpeg'}
        params = {'name': os.path.basename(image_path), 'key': IMAGE_HOST_KEY}
        
        response = requests.put(IMAGE_HOST_URL, params=params, headers=headers, data=image_bytes, timeout=30,proxies=proxies)
        if response.status_code != 200:
            return None
            
        url = response.json().get("url")
        if not url:
            return None
            
        if oversea:
            return url        
        return url.replace('i.nekoai.one','i.neko.psmoe.com')
    except Exception as e:
        print(f"Upload warning for {image_path}: {e}")
        return None

# ---------------------------------------------------------
# 3. LLM Interaction
# ---------------------------------------------------------

def _guess_mime_from_path(path: str) -> str:
    ext = Path(path).suffix.lower().lstrip('.')
    return f"image/{ext}" if ext in {"png", "webp", "gif"} else "image/jpeg"

def encode_image_to_base64(image_path):
    with Image.open(image_path) as image:
        buffered = BytesIO()
        fmt = (image.format or "PNG").upper()
        image.save(buffered, format=fmt)
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return img_str

def call_llm_for_summary_and_selection(
    pdf_pages_dir,
    image_list,
    user_goal: str,
    api_key: str,
    api_base: str,
    model: str,
    max_pages: int | None = None,
    max_crops: int | None = None,
    crop_public_urls: list | None = None,
    save_path: str | None = None,
    pdf_path: str | None = None,
):
    """
    Construct prompt and call LLM
    """
    page_files = sorted([f for f in os.listdir(pdf_pages_dir) if f.startswith("page_") and f.endswith(".png")])
    page_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    if max_pages is not None:
        page_files = page_files[:max_pages]
    
    # 构造 Image Metadata 描述
    images_desc = []
    for item in image_list:
        desc = f"ID: {item['id']}, Type: {item['type']}, Page: {item['page_idx']}, BBox: {item['bbox']}"
        
        caption = None
        if item.get('type') == 'table':
            caption = item.get('table_caption')
        else:
            caption = item.get('image_caption')
            
    crop_public_urls = crop_public_urls or []
    # Build URL map for faster lookup
    url_map = {item["id"]: item["url"] for item in crop_public_urls if "id" in item and "url" in item}

    system_prompt = """You are a precise PDF document extraction engine. Always return a single JSON object (not wrapped by a list).

Output fields (all required):
- rationale (string): Explain why the extracted evidence is relevant to the user goal.
- evidence (string): The most relevant, verbatim context from the page. Preserve original wording; include multi-paragraph snippets if needed. Keep inline URLs if they appear in the text.
- summary (string): A concise, logically ordered summary tailored to the user goal.
- critical_visuals (array of strings): Use ONLY the provided image URLs you received (prefixed as “Image N URL: …”). Pick the most important images for the goal, summarize each chosen image in a short caption, and return as markdown links in the form `[caption](url)`. Use the original image URL, not data URLs. Return an empty array if no image is clearly valuable.

General rules: stay factual, do not invent data, keep JSON valid, and do not wrap the object in a list.
"""
    
    # 构造 Extractor Prompt (Instruction + Goal + Task Guidelines)
    # 不再在此处列出所有 Metadata，而是分散到各个图片前
    extractor_prompt = (
        "Please process the following PDF document content and user goal to extract relevant information:\n\n"
        "## **User Goal**\n"
        "{goal}\n\n"
        "## **Task Guidelines**\n"
        "1. **Content Scanning for Rationale**: Locate the **specific sections/data** directly related to the user's goal within the PDF content.\n"
        "2. **Key Extraction for Evidence**: Identify and extract the **most relevant information** from the content. Do not miss any important information; output the **full original context** of the content as far as possible, it can be more than three paragraphs.\n"
        "3. **Summary Output for Summary**: Organize into a concise paragraph with logical flow, prioritizing clarity and judging the contribution of the information to the goal.\n"
        "4. **Critical URLs from Visuals**: Decide which attached images best support the goal. For each important image, craft a concise caption that summarizes the image content and return it as `[caption](url)` using the provided **Public URL** in the crop metadata. Only use the provided image URLs; ignore other links. If none are helpful, return an empty array.\n\n"
        "**Final Output Format using JSON format has \"rationale\", \"evidence\", \"summary\", \"critical_visuals\"**\n\n"
        "## **PDF Document Content**\n"
        "You are given a PDF document in the form of full-page screenshots, plus a set of cropped figures/tables.\n"
        "First, I will present the full PDF pages. Then, I will present specific cropped figures/tables with their metadata."
    )

    user_content = [{"type": "text", "text": extractor_prompt.format(goal=user_goal)}]

    # 1. Add Full Pages
    for page_idx, page_file in enumerate(page_files):
        page_path = os.path.join(pdf_pages_dir, page_file)
        base64_img = encode_image_to_base64(page_path)
        mime = _guess_mime_from_path(page_path)
        user_content.append({"type": "text", "text": f"Page {page_idx + 1} (full page screenshot)."})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_img}"}})

    # 2. Add Crops (Limit quantity to avoid context overflow)
    if image_list:
        user_content.append({"type": "text", "text": "Now the cropped figures/tables follow. Each crop is preceded by its metadata."})

    crops_added = 0
    for item in image_list:
        if max_crops is not None and crops_added >= max_crops:
            break
        
        # 只处理图片和表格
        if item.get("type") not in {"image", "table"}:
            continue
            
        crop_abs = item.get("abs_crop_path")
        if not crop_abs or not os.path.exists(crop_abs):
            continue

        crops_added += 1
        page_id = item.get("page_idx")  # 0-based index from MinerU usually
        display_page_num = page_id + 1 if page_id is not None else "Unknown"

        caption = None
        if item.get('type') == 'table':
            caption = item.get('table_caption')
        else:
            caption = item.get('image_caption')
        
        caption_str = f"Caption: {caption}" if caption else "Caption: None"
        bbox = item.get("bbox")
        
        # Get public URL
        p_url = url_map.get(item.get("id"))
        url_line = f"Public URL: {p_url}" if p_url else "Public URL: None (Do not use in critical_visuals)"

        # 构建符合要求的简洁描述
        # "caption，在原文的第几页，bbox是什么...以及url文件版"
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

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        {
            "role": "assistant",
            "content": "Here's a breakdown of my thoughts. I will put my reasoning content between <T> and </T>."
        }
    ]
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 32000,
        # "reasoning": {"enabled": True}  # 启用思考过程
    }
    
    endpoint = api_base.rstrip("/") + "/chat/completions"
    headers = {
        'Content-Type': 'application/json',
        "Authorization": f"Bearer {api_key}"
    }
    
    try:
        # TODO: retry
        max_retries = 6
        for attempt in range(max_retries):
            try:
                # 1. 发起请求
                print(f"尝试第 {attempt + 1} 次请求...")
                r = requests.post(endpoint, headers=headers, json=payload, timeout=300)
                r.raise_for_status()
                # 如果是 404, 500, 401 等错误，这行代码会立刻抛出 requests.exceptions.HTTPError
                # 因为下方的 except 没有捕获 HTTPError，所以程序会直接报错停止，不会重试。
                
                # 3. 如果成功，跳出循环
                break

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
        # response = requests.post(endpoint, headers=headers, json=payload, timeout=300)
        # response.raise_for_status()
        res_json = r.json()
        content = res_json['choices'][0]['message']['content']
        
        # 提取 </T> 后的 JSON 内容
        if "</T>" in content:
            content = content.split("</T>")[-1].strip()
        
        # 简单清洗 Markdown 标记
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        result = json.loads(content)
        
        # 保存 messages 和 response 到文件
        if save_path:
            tmp = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "pdf_path": pdf_path,
                "raw_content": res_json['choices'][0]['message']['content'],
                "usage": res_json.get("usage"),
                "messages": messages,
                "response": res_json
            }
            with open(save_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(tmp, ensure_ascii=False) + "\n")
        
        return result
    except Exception as e:
        print(f"Error calling LLM: {e}")
        # 重试使用 json_object 格式
        try:
            payload_retry = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": "Here's a breakdown of my thoughts. I will put my reasoning content between <T> and </T>."
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 32000,
                "response_format": {"type": "json_object"},
            }
            response = requests.post(endpoint, headers=headers, json=payload_retry, timeout=300)
            response.raise_for_status()
            res_json = response.json()
            content = res_json['choices'][0]['message']['content']
            
            # 提取 </T> 后的 JSON 内容
            if "</T>" in content:
                content = content.split("</T>")[-1].strip()
            
            # 简单清洗 Markdown 标记
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            print("Retry PDF open... ", content[:200])
            
            if save_path:
                tmp = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "pdf_path": pdf_path,
                    "raw_content": res_json['choices'][0]['message']['content'],
                    "usage": res_json.get("usage"),
                    "messages": payload_retry["messages"],
                    "response": res_json,
                    "retry": True
                }
                with open(save_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(tmp, ensure_ascii=False) + "\n")

            return json.loads(content)
        except Exception as e2:
            print(f"Retry also failed: {e2}")
            return None

# ---------------------------------------------------------
# Main Entry Point for Open
# ---------------------------------------------------------

def process_single_pdf(
    pdf_path,
    output_root,
    mineru_api_url,
    api_key,
    api_base,
    model,
    user_query: str,
    max_pages: int | None = 20,
    max_crops: int | None = 15,
    save_path: str | None = None,
):
    """
    处理单个PDF的核心逻辑：PDF -> 图片 -> MinerU -> 裁剪 -> 上传 -> LLM
    返回: dict (JSON result)
    """
    pdf_path = Path(pdf_path).resolve()
    pdf_name = pdf_path.stem
    
    # 建立目录结构
    base_output_dir = os.path.join(output_root, pdf_name)
    pages_dir = os.path.join(base_output_dir, "pages")
    mineru_dir = os.path.join(base_output_dir, "mineru")
    crops_dir = os.path.join(base_output_dir, "crops")
    os.makedirs(base_output_dir, exist_ok=True)
    
    # 1. PDF -> Images
    convert_pdf_to_images(str(pdf_path), pages_dir, DPI)

    # 2. MinerU
    actual_mineru_dir = run_mineru_parsing(str(pdf_path), mineru_dir, mineru_api_url)
    
    image_list = []
    if actual_mineru_dir:
        # MinerU 成功，开始裁剪
        # 注意: 如果API返回在 output_dir 下创建了 pdf_name 目录，需要拼接
        target_dir = os.path.join(actual_mineru_dir, pdf_name, "auto")
        if not os.path.exists(target_dir):
            # Fallback: 有时候直接在 actual_mineru_dir 下 (取决于API的具体实现)
             target_dir = actual_mineru_dir
        
        image_list_path = os.path.join(base_output_dir, "image_list.json")
        image_list = crop_images_from_json(pdf_name, pages_dir, target_dir, crops_dir, image_list_path)

    # 3. Upload Crops (为了让 LLM 可以返回链接)
    crop_public_urls = []
    for item in image_list:
        crop_abs = item.get('abs_crop_path')
        if not crop_abs or not os.path.exists(crop_abs):
            continue
        url = urlfy(crop_abs)
        if url:
            crop_public_urls.append({
                "id": item.get("id"),
                "url": url
            })

    # 4. Call LLM
    llm_result = call_llm_for_summary_and_selection(
        pages_dir,
        image_list,
        user_query,
        api_key=api_key,
        api_base=api_base,
        model=model,
        max_pages=max_pages,
        max_crops=max_crops,
        crop_public_urls=crop_public_urls,
        save_path=save_path,
        pdf_path=str(pdf_path),
    )
    
    if llm_result:
        # 保存一份到本地 Debug 用
        with open(os.path.join(base_output_dir, "final_result.json"), 'w', encoding='utf-8') as f:
            json.dump(llm_result, f, ensure_ascii=False, indent=4)
            
    return llm_result

# ---------------------------------------------------------
# Test Main
# ---------------------------------------------------------
if __name__ == "__main__":
    # 尝试加载 .env (如果存在 python-dotenv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    import sys

    # 配置测试参数
    # 默认查找 pdf_output/temp_downloads 下的第一个 PDF
    test_pdf_dir = Path(__file__).parent / "pdf_output" / "temp_downloads"
    
    if test_pdf_dir.exists():
        pdfs = list(test_pdf_dir.glob("*.pdf"))
        if pdfs:
            test_pdf_path = str(pdfs[0])

    test_pdf_path = "/workspace/ocr_document_data/liuyusen/deepresearch-v-blc/deepresearch-v/pdf_output/temp_downloads/2010.11929.pdf"
    
    # 如果没找到，可以手动指定一个路径 (方便用户修改)
    if not test_pdf_path:
        test_pdf_path = "test.pdf"

    print(f"Testing with PDF: {test_pdf_path}")

    if not os.path.exists(test_pdf_path):
        print(f"Error: File not found: {test_pdf_path}")
        # sys.exit(1) # Commented out to allow partial run or user to fix path
    
    else:

        # 模拟参数
        # 注意：确保环境变量 DEEPSEEK_API_KEY 等已设置，或在此处硬编码
        # MINERU_URL = os.getenv("MINERU_API_URL", "http://10.178.152.79:7861/file_parse")
        MINERU_URL=random.choice(os.getenv("MINERU_API_URLS", "http://172.20.101.166:7861/file_parse").split(",")).strip(),
        API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-Bi1LTfq4y0Z5DPUT70AyHraNiByHx3H0")
        API_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api-gateway.glm.ai/v1")
        MODEL = os.getenv("DEEPSEEK_MODEL", "gemini-3-pro-preview")
        
        if not API_KEY:
            print("Warning: DEEPSEEK_API_KEY not set. Please set it in env or .env file.")

        OUTPUT_ROOT = "/workspace/ocr_document_data/liuyusen/deepresearch-v-blc/deepresearch-v/pdf_output"
        QUERY = "这篇论文的主要贡献是什么？" # "这个文章的标题是什么" # "这篇论文的主要贡献是什么？"

        print("-" * 50)
        print(f"MinerU URL: {MINERU_URL}")
        print(f"Model: {MODEL}")
        print(f"Output Root: {OUTPUT_ROOT}")
        print(f"Query: {QUERY}")
        print("-" * 50)

        result = process_single_pdf(
            pdf_path=test_pdf_path,
            output_root=OUTPUT_ROOT,
            mineru_api_url=MINERU_URL,
            api_key=API_KEY,
            api_base=API_BASE,
            model=MODEL,
            user_query=QUERY,
            save_path=os.path.join(OUTPUT_ROOT, "debug_llm_response.jsonl")
        )

        if result:
            print("\n=== Result ===")
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print("\nProcessing failed.")