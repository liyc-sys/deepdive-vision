from __future__ import annotations

import os
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Union
from urllib.parse import urlencode, quote
import httpx
import base64

import requests
import urllib3

# 禁用 SSL 警告（因为使用代理时需要禁用证书验证）
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

AcceptType = Literal["markdown", "json"]
Engine = Literal["google", "bing", "sogou", "quark"]
RetainImages = Literal["none", "all", "alt"]



@dataclass
class ReaderConfig:
    """
    公网地址（你给的）：
      - Search:  https://reader.psmoe.com/glm/s/?q=...
      - Read:    https://reader.psmoe.com/glm/r/<url>
      - Images:  https://reader.psmoe.com/glm/s/serp/images   (POST)
      - Scholar: https://reader.psmoe.com/glm/s/serp/scholar  (POST)
    """
    base_public: str = "https://reader.psmoe.com/glm"
    authorization: str = "anonymous"
    timeout: int = 60
    verify_tls: bool = False  # 若公司代理做了 SSL 拦截，排障可临时设 False


def _make_session(cfg: ReaderConfig, proxies: Optional[Dict[str, str]] = None) -> requests.Session:
    """
    创建 session：默认会自动读取环境变量 http_proxy/https_proxy。
    如果你显式传 proxies，会覆盖环境变量。
    """
    s = requests.Session()
    s.headers.update({"Authorization": cfg.authorization})
    if proxies is not None:
        s.proxies.update(proxies)
        s.trust_env = False  # 显式 proxies 时一般不再读取环境变量
    return s


def search(
    query: str,
    *,
    cfg: ReaderConfig = ReaderConfig(),
    accept: AcceptType = "markdown",
    engine: Engine = "google",
    num: int = 10,
    fallback: bool = True,
    recency: int = 0,
    proxies: Optional[Dict[str, str]] = None,
) -> Union[str, Dict[str, Any]]:
    """
    Searcher 搜索（等价 curl -H "Authorization: anonymous" ".../s/?q=apple"）
    - accept="markdown" -> 返回字符串
    - accept="json"     -> 返回 dict
    """
    if not (1 <= num <= 10):
        raise ValueError("num 目前仅支持 1~10")

    session = _make_session(cfg, proxies=proxies)

    params = {
        "q": query,
        "engine": engine,
        "num": num,
        "fallback": str(fallback).lower(),  # true/false
        "recency": recency,
    }
    url = f"{cfg.base_public}/s/?{urlencode(params)}"

    headers = {"X-Source": 'vlm'}
    if accept == "json":
        headers["Accept"] = "json"

    r = session.get(url, headers=headers, timeout=cfg.timeout, verify=cfg.verify_tls)
    r.raise_for_status()
    return r.json() if accept == "json" else r.text


def read(
    url_to_read: str,
    *,
    cfg: ReaderConfig = ReaderConfig(),
    with_images: bool = True,
    retain_images: RetainImages = "all",
    encode_url_in_path: bool = True,
    proxies: Optional[Dict[str, str]] = None,
) -> str:
    """
    Reader 获取全文（Markdown）
    - with_images=True 时，会请求保留图片（如果后端支持该 header）
    - encode_url_in_path=True：把目标 URL 做 URL-encode，避免 ? # 等字符破坏路径
      若你发现后端不接受 encode，可改成 False
    """
    session = _make_session(cfg, proxies=proxies)

    # 公网 Reader：/r/<url>
    path_part = quote(url_to_read, safe="") if encode_url_in_path else url_to_read
    api = f"https://serp-moe.glm.ai/reader_pro/r/{path_part}"

    headers = {"X-Source": 'vlm'}
    # 你文档里的“图片保留模式”来自 reader_pro，但很多部署也会兼容；不兼容也不会影响拿到正文
    if with_images:
        headers["X-Retain-Images"] = retain_images

    r = session.get(api, headers=headers, timeout=cfg.timeout, verify=cfg.verify_tls)
    r.raise_for_status()
    return r.text


def images_search(
    q: str,
    *,
    cfg: ReaderConfig = ReaderConfig(),
    proxies: Optional[Dict[str, str]] = None,
):  # -> Dict[str, Any]:
    """
    Images Search（POST JSON）
    curl -H "Authorization: anonymous" -X POST --data '{"q":"flower"}' .../s/serp/images
    """
    session = _make_session(cfg, proxies=proxies)
    api = f"{cfg.base_public}/s/serp/images"

    r = session.post(
        api,
        data=json.dumps({"q": q}),
        headers={"Content-Type": "application/json"},
        timeout=cfg.timeout,
        verify=cfg.verify_tls,
    )
    r.raise_for_status()
    # return r.json()
    response_data = r.json()
    # 确保返回中有 'images' 字段，否则返回空列表
    if not response_data or "images" not in response_data:
        return []
    
    # return response_data

    processed_results = []
    for image in response_data["images"]:
        processed_results.append({
            "title": image.get("title"),
            "image_url": image.get("imageUrl"),  # 对应原JSON中的 imageUrl
            "link": image.get("link"),           # 对应的来源网页链接
            "source": image.get("source"),       # 图片来源描述
            # 如果还需要来源网站名称，可以取消下面这行的注释
            # "domain": image.get("domain")
        })
    
    return processed_results[:10]  # 最多返回10条结果


def scholar_search(
    q: str,
    page: int = 1,
    *,
    cfg: ReaderConfig = ReaderConfig(),
    proxies: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Scholar Search（POST JSON）
    curl -H "Authorization: anonymous" -X POST --data '{"q":"llm"}' .../s/serp/scholar
    """
    session = _make_session(cfg, proxies=proxies)
    api = f"{cfg.base_public}/s/serp/scholar"

    r = session.post(
        api,
        data=json.dumps({"q": q, 'page': page}),
        headers={"Content-Type": "application/json"},
        timeout=cfg.timeout,
        verify=cfg.verify_tls,
    )
    r.raise_for_status()
    return r.json()


def lens_search(
    image_url: str,
    *,
    cfg: ReaderConfig = ReaderConfig(),
    proxies: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    """
    Image Lens（以图搜图 / 识图）
    端点：POST  {base_public}/s/serp/lens

    curl：
      curl -H "Authorization: anonymous" -X POST \
        --data '{"url":"https://example.com/a.jpg"}' \
        https://reader.psmoe.com/glm/s/serp/lens

    """
    session = _make_session(cfg, proxies=proxies)
    api = f"{cfg.base_public}/s/serp/lens"

    payload = {"url": image_url}

    r = session.post(
        api,
        data=json.dumps(payload),
        headers={"Content-Type": "application/json"},
        timeout=cfg.timeout,
        verify=cfg.verify_tls,
    )
    r.raise_for_status()

    raw = r.json()
    items = raw.get("organic") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    # return items[:1]

    cleaned: List[Dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        title = it.get("title")
        img = it.get("imageUrl")
        link = it.get("link")
        source = it.get("source")
        if isinstance(title, str) and isinstance(img, str) and isinstance(link, str) and isinstance(source, str):
            cleaned.append({"title": title, "imageUrl": img, "link": link, "source": source})
    return cleaned[:10]  # 最多返回10条结果

def _encode_image_bytes(image_bytes: bytes) -> str:
    """
    将图片字节数据编码为 base64 字符串

    Args:
        image_bytes (bytes): 图片的字节数据
    """
    return base64.b64encode(image_bytes).decode("utf-8")

def len_search_with_url(
    img_url: str,
    *,
    api_key=None,
):
    if api_key is None:
        api_key = os.getenv("VISION_API_KEY", "AIzaSyCkfpgp2OCkimy7ae84H2RJ6lv-71iMNfo")
    """
    基于图片 URL 的异步图像搜索，查找与给定图像相似的其他图像

    使用 Google Vision API 的 WEB_DETECTION 功能，可以找到：
    - 完全匹配的图像 (fullMatchingImages)
    - 部分匹配的图像 (partialMatchingImages)
    - 包含匹配图像的网页 (pagesWithMatchingImages)

    Args:
        img_url (str): 要搜索的图片的 URL
        bbox (list[int]): Bounding box coordinates in thousandths. (Optional)
            - Format: [x1, y1, x2, y2], each in 0-999.

    Returns:
        Dict[str, Any]: 搜索结果字典，包含以下字段：
            - full_matching_images (List[Dict])
            - partial_matching_images (List[Dict])
            - visually_similar_images (List[Dict])
            - pages_with_matching_images (List[Dict])
            - web_entities (List[Dict])
            - best_guess_labels (List[Dict])
    """

    try:
        # Validate parameters
        if not img_url:
            raise ValueError("Image URL is required")

        # 下载图片内容
        headers_get = {
            "User-Agent": "vlm-mcp-search/1.0",
            "Accept": "image/*,*/*;q=0.8",
        }
        resp = httpx.get(img_url, headers=headers_get, timeout=30)
        resp.raise_for_status()
        image_bytes = resp.content
        image_content = _encode_image_bytes(image_bytes)

        # 构建 Vision API 请求体
        request_body = {
            "requests": [
                {
                    "image": {"content": image_content},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 5}],
                }
            ]
        }

        # 构建 API 请求 URL
        url = os.getenv("VISION_API_URL", "https://oneapi2.psmoe.com/vision-googleapis/v1/images:annotate")

        # 设置请求头，包含认证信息
        headers = {
            "Content-Type": "application/json",
            # "X-goog-api-key": self.api_key,
        }

        params={'key': api_key}
        # 发送同步 POST 请求到 Vision API
        response = httpx.post(url, headers=headers, json=request_body,params=params, timeout=60)
        res = response.json()
        responses = res.get("responses")
        if not responses or len(responses) == 0:
            raise Exception("Vision API search failed: top-level responses empty")
        res = responses[0]
        # 便于阅读的 JSON 输出
        print(json.dumps(res, ensure_ascii=False, indent=2))
        result = {}
        search_res = res.get("webDetection",{})
        return search_res['pagesWithMatchingImages']
        
        
        result_images = []
        # 优先级：fullMatching -> partialMatching -> visuallySimilar
        # 要求：full 最多 1 张；partial 最多 2 张；visual 最多 3 张（若不足则返回现有数量）
        full = search_res.get("fullMatchingImages", []) or []
        partial = search_res.get("partialMatchingImages", []) or []
        visual = search_res.get("visuallySimilarImages", []) or []

        if isinstance(full, list) and len(full) > 0:
            # 返回至多一张
            result_images = full[:1]
        elif isinstance(partial, list) and len(partial) > 0:
            # 返回至多两张
            result_images = partial[:2]
        elif isinstance(visual, list) and len(visual) > 0:
            # 返回至多三张（若不足则返回全部可用）
            result_images = visual[:3]
        else:
            return []

        return result_images
    
        # return search_res
        web_entities = search_res.get("webEntities", [])
        pages_with_matching_images = search_res.get("pagesWithMatchingImages", [])
        best_guess_labels = search_res.get("bestGuessLabels", [])
        if len(pages_with_matching_images) > 0:
            result["pages_with_matching_images"] = pages_with_matching_images
        if len(web_entities) > 0:
            result["web_entities"] = web_entities[:3]
        if len(best_guess_labels) > 0:
            result["best_guess_labels"] = best_guess_labels[:3]
        return result
    except Exception as e:
        print(f"Error during lens search with URL: {e}")
        return {}


def append_combined_results(
    len_search_result: Dict[str, Any] | List[Any],
    lens_search_result: List[Dict[str, Any]],
    *,
    output_path: str = "lens_results.jsonl",
) -> None:
    """
    将 len_search_with_url（dict）与 lens_search（list）结果组合成 JSON，追加写入文件。

    Args:
        len_search_result: 来自 len_search_with_url 的结果（通常是 dict 或 list）。
        lens_search_result: 来自 lens_search 的结果列表。
        output_path: 追加写入的目标文件，默认为当前目录下的 lens_results.jsonl。
    """

    record = {
        "len_search_with_url": len_search_result,
        "lens_search": lens_search_result,
    }

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")



if __name__ == "__main__":
    # 你已 export http_proxy/https_proxy 的情况下，这里无需传 proxies
    cfg = ReaderConfig(authorization="anonymous", verify_tls=False)

    # 1) 搜索（markdown）
    # md = search("apple", cfg=cfg, accept="markdown")
    # print(md[:400], "\n")

    # 2) 搜索（json）
    # js = search("\\\"biographical portrait\\\" \\\"pages 285\\\" 1990", cfg=cfg, accept="json", num=5)
    # print(json.dumps(js, ensure_ascii=False, indent=2))

    # 3) Read（带图）
    # article_md = read("https://www.bing.com/search?q=%E4%B8%8A%E6%B5%B7%E5%BE%90%E6%B1%87%E9%95%BF%E6%A1%A5%E6%88%BF%E4%BB%B7", cfg=cfg, with_images=True)
    # print(article_md[:5000], "\n")

    # 4) 搜图
    # imgs = images_search("flower", cfg=cfg)
    # print(json.dumps(imgs, ensure_ascii=False, indent=2))

    # 5) Scholar
    papers = scholar_search("RAG evaluation metrics 2024 benchmark", cfg=cfg)
    breakpoint()
    print(papers)
    
    # res = lens_search(
    #     "https://i.nekoai.one/upload/3927dce4-4e27-47af-a6cb-98cfcb59d251-test.jpg",
    #     cfg=cfg,
    # )
    # print(res['organic'][:10])

    # 6) Lens_with_url
    # img_url = "https://images.ctfassets.net/pl05rcmbdryr/7jzGYun5MPZ8j9vyL9QMET/1f0190a77d9ef8f0a15c18122fff2830/shutterstock_1390386575.jpg"
    # img_url = "https://z-cdn-media.chatglm.cn/files/19b4a1cd-9002-4d37-bfaf-574060142e29.jpg?auth_key=1768294709-0e9ee412ce0f4827a4b20f317fc173b1-0-2909b72ddf485664abe7f5ee8f5f7bff"
    # img_url = "https://z-cdn-media.chatglm.cn/files/19b4a1cd-9002-4d37-bfaf-574060142e29.jpg?auth_key=1768294709-0e9ee412ce0f4827a4b20f317fc173b1-0-2909b72ddf485664abe7f5ee8f5f7bff"
    # res_len = len_search_with_url(
    #     img_url,
    # )
    # print(json.dumps(res_len, ensure_ascii=False, indent=2))

    print("----------------------------")

    # res_lens = lens_search(
    #     img_url,  # "https://i.nekoai.one/upload/3927dce4-4e27-47af-a6cb-98cfcb59d251-test.jpg",
    #     cfg=cfg,
    # )
    # # print(res_lens)
    # print(json.dumps(res_lens[:5], ensure_ascii=False, indent=2))

    # 组合两个结果并追加写入文件
    # append_combined_results(res_len, res_lens, output_path="lens_results.jsonl")
    # print("Appended combined results to lens_results.jsonl")
