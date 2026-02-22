import os
import base64
import requests
import io
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

# 从环境变量读取配置
MAX_IMAGE_DIMENSION = int(os.getenv("MAX_IMAGE_DIMENSION", "1568"))

def _get_image_type(image_bytes: bytes) -> str:
    """根据图片字节头判断图片类型"""
    header = image_bytes[:12]  # 检查前12字节
    if header.startswith(b'\xFF\xD8\xFF'):
        return "jpeg"
    elif header.startswith(b'\x89PNG\r\n\x1a\n'):
        return "png"
    elif header.startswith(b'GIF8'):
        return "gif"
    elif header.startswith(b'BM'):
        return "bmp"
    elif header.startswith(b'RIFF') and b'WEBP' in header:
        return "webp"
    elif header.startswith(b'\x49\x49\x2A\x00') or header.startswith(b'\x4D\x4D\x00\x2A'):
        return "tiff"
    elif header.startswith(b'<?xml') or header.startswith(b'<svg') or b'<svg' in header[:100]:
        return "svg"
    else:
        return "unknown"

def _resize_and_encode(image_bytes: bytes, url: str, caption: str) -> dict:
    """内部处理函数：解码 -> 缩放 -> Base64"""
    try:
        # 检测图片类型
        image_type = _get_image_type(image_bytes)
        
        # 过滤 SVG 格式
        if image_type == "svg":
            return {
                "status": "error",
                "caption": caption,
                "original_url": url,
                "error_message": "SVG format is not supported"
            }
        
        image = Image.open(io.BytesIO(image_bytes))
        original_format = image.format  # 获取原始格式
        
        # 确定输出格式和 media_type
        format_mapping = {
            "JPEG": ("JPEG", "image/jpeg"),
            "JPG": ("JPEG", "image/jpeg"),
            "PNG": ("PNG", "image/png"),
            "GIF": ("GIF", "image/gif"),
            "WEBP": ("WEBP", "image/webp"),
            "BMP": ("BMP", "image/bmp"),
            "TIFF": ("TIFF", "image/tiff"),
        }
        
        # 根据原始格式或检测结果确定输出格式
        if original_format and original_format.upper() in format_mapping:
            output_format, media_type = format_mapping[original_format.upper()]
        elif image_type in ["jpeg", "png", "gif", "webp", "bmp", "tiff"]:
            output_format = image_type.upper()
            if output_format == "JPEG":
                media_type = "image/jpeg"
            else:
                media_type = f"image/{image_type}"
        else:
            # 默认使用 JPEG
            output_format = "JPEG"
            media_type = "image/jpeg"
        
        # 处理需要转换模式的情况
        if output_format == "JPEG" and image.mode in ("RGBA", "P"):
            image = image.convert("RGB")
        elif output_format == "PNG" and image.mode == "P":
            image = image.convert("RGBA")

        # 缩放
        width, height = image.size
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            ratio = min(MAX_IMAGE_DIMENSION / width, MAX_IMAGE_DIMENSION / height)
            new_size = (int(width * ratio), int(height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # 转字节
        img_out = io.BytesIO()
        save_kwargs = {}
        if output_format == "JPEG":
            save_kwargs["quality"] = 85
        elif output_format == "PNG":
            save_kwargs["optimize"] = True
        elif output_format == "WEBP":
            save_kwargs["quality"] = 85
            
        image.save(img_out, format=output_format, **save_kwargs)
        base64_str = base64.b64encode(img_out.getvalue()).decode('utf-8')
        
        return {
            "status": "success",
            "caption": caption,
            "original_url": url,
            "media_type": media_type,
            "data": base64_str
        }
    except Exception as e:
        return {
            "status": "error",
            "caption": caption,
            "original_url": url,
            "error_message": str(e)
        }

def _download_single(item: dict) -> dict:
    """单个下载任务"""
    url = item.get("url")
    caption = item.get("caption", "Unknown Image")
    
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        return _resize_and_encode(resp.content, url, caption)
        
    except Exception as e:
        return {
            "status": "error",
            "caption": caption,
            "original_url": url,
            "error_message": f"Download failed: {str(e)}"
        }

def visit_images(items: list) -> dict:
    """
    批量处理入口
    Input: [{"url": "...", "caption": "..."}, ...]
    Output: {"type": "batch_image_results", "results": [...]}
    """
    results = []
    # 使用线程池并发下载，最多同时下 5 张
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_to_item = {executor.submit(_download_single, item): item for item in items}
        for future in as_completed(future_to_item):
            results.append(future.result())
            
    return {
        "type": "batch_image_results", # 标记这是批量结果
        "results": results
    }

def visit_img_tool(images: list, max_images_per_batch: int = 3) -> list:
    """
    Tool 入口：将图片 URL 列表转成多模态消息列表
    返回格式：[{"type": "text"|"image_url", ...}, ...]
    """
    content_list = []
    images_to_process = images
    limit_msg = None

    if not isinstance(images, list) or len(images) == 0:
        return [{"type": "text", "text": "No images retrieved."}]

    if len(images) > max_images_per_batch:
        images_to_process = images[:max_images_per_batch]
        remaining_count = len(images) - max_images_per_batch
        limit_msg = (
            f"IMPORTANT: Processed first {max_images_per_batch} images. "
            f"{remaining_count} remaining. Call 'visit_img' again if needed."
        )

    try:
        batch = visit_images(images_to_process)
        results = batch.get("results", []) if isinstance(batch, dict) else []
    except Exception as e:
        return [{"type": "text", "text": f"visit_img failed: {e}"}]

    for item, res in zip(images_to_process, results):
        url = item.get("url")
        caption = item.get("caption", "Unknown Image")

        content_list.append({
            "type": "text",
            "text": f"\n---\nImage: {caption}\nSource: {url}"
        })

        if isinstance(res, dict) and res.get("status") == "success":
            media_type = res.get("media_type", "image/jpeg")
            data = res.get("data", "")
            if data:
                content_list.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{media_type};base64,{data}"}
                })
            else:
                content_list.append({
                    "type": "text",
                    "text": "\n[Image inaccessible or invalid URL]"
                })
        else:
            content_list.append({
                "type": "text",
                "text": "\n[Image inaccessible or invalid URL]"
            })

    if not content_list:
        content_list.append({"type": "text", "text": "No images retrieved."})

    if limit_msg:
        content_list.append({"type": "text", "text": f"\n{limit_msg}"})

    return content_list


image_webp = "https://res.cloudinary.com/demo/image/upload/sample.webp"
image_bmp = "https://people.math.sc.edu/Burkardt/data/bmp/lena.bmp"
image_tif = "https://people.math.sc.edu/Burkardt/data/tif/autumn.tif"
image_gif = "https://www.bmwmotorcycles.com/etc.clientlibs/mnm/mnmnsc/clientlibs/global/resources/images/Loader-r1200gs.gif"
image_svg = "https://www.w3.org/Icons/SVG/svg-logo.svg"
image_jpg = "https://img2.doubanio.com/view/subject/l/public/s6789071.jpg"


if __name__ == "__main__":
    # 测试图片列表
    test_images = [
        # {"url": image_webp, "caption": "WebP 测试图片"},
        # {"url": image_bmp, "caption": "BMP 测试图片"},
        # {"url": image_tif, "caption": "TIFF 测试图片"},
        # {"url": image_gif, "caption": "GIF 测试图片"},
        # {"url": image_svg, "caption": "SVG 测试图片 (应被过滤)"},
        {"url": image_jpg, "caption": "JPG 测试图片"},
    ]
    
    print("=" * 60)
    print("开始测试 visit_images 函数")
    print("=" * 60)
    
    # 测试 visit_images
    batch_result = visit_images(test_images)
    
    for i, result in enumerate(batch_result.get("results", [])):
        print(f"\n--- 图片 {i+1} ---")
        print(f"Caption: {result.get('caption')}")
        print(f"URL: {result.get('original_url')}")
        print(f"Status: {result.get('status')}")
        
        if result.get("status") == "success":
            print(f"Media Type: {result.get('media_type')}")
            data = result.get("data", "")
            print(f"Base64 长度: {len(data)} 字符")
            # 验证 base64 编码的图片类型
            if data:
                decoded = base64.b64decode(data)
                detected_type = _get_image_type(decoded)
                print(f"解码后检测类型: {detected_type}")
        else:
            print(f"Error: {result.get('error_message')}")
    
    print("\n" + "=" * 60)
    print("开始测试 visit_img_tool 函数")
    print("=" * 60)
    
    # 测试 visit_img_tool
    content_list = visit_img_tool(test_images, max_images_per_batch=5)
    
    for i, content in enumerate(content_list):
        print(f"\n--- Content {i+1} ---")
        print(f"Type: {content.get('type')}")
        if content.get("type") == "text":
            print(f"Text: {content.get('text')[:200]}...")  # 只打印前200字符
        elif content.get("type") == "image_url":
            url = content.get("image_url", {}).get("url", "")
            # 提取 media_type
            if url.startswith("data:"):
                media_type = url.split(";")[0].replace("data:", "")
                print(f"Media Type: {media_type}")
                print(f"Data URL 长度: {len(url)} 字符")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)