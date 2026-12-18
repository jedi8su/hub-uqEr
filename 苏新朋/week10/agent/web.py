"""
联网能力：网页搜索与正文抓取。

设计取舍（为什么不用某个搜索 SDK）：
  1. 演示项目不应该强制学生去申请第二把 key，所以优先用**无需鉴权**的
     Bing RSS 接口；
  2. 单一来源会挂，所以按 Bing RSS → DuckDuckGo HTML → DuckDuckGo
     Instant Answer 三级降级，任一级拿到结果就返回；
  3. 抓取侧只做「HTML → 纯文本」，不引入浏览器渲染：成本和复杂度都不值得，
     遇到必须执行 JS 的站点，如实返回抓到多少算多少。

安全边界：URL 来自模型，属于不可信输入，所以抓取前要挡掉内网地址
（localhost / 私有网段 / 链路本地地址），避免被诱导去访问本机服务。
"""

import html
import ipaddress
import re
import socket
import time
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import requests

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

# 单次搜索结果条数上限：给模型看的上下文越长，越容易把无关内容当成依据
MAX_RESULTS = 8
# 抓取正文的默认长度：约 4000 字符已能覆盖一篇文章的核心段落
DEFAULT_FETCH_CHARS = 4000
# 最多读取 3MB 原始字节，防止一个超大页面把进程拖住
MAX_RAW_BYTES = 3_000_000


def _new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": UA,
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    })
    return s


def _strip_tags(fragment: str) -> str:
    """把摘要里的 <strong> 等标签去掉，并还原 &amp; 这类实体。"""
    text = re.sub(r"<[^>]+>", " ", fragment or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


# ---------------------------------------------------------------- 搜索

def _search_bing_rss(session: requests.Session, query: str, count: int) -> list[dict]:
    """Bing 的 RSS 输出：无需 key，返回结构稳定的 XML。"""
    import xml.etree.ElementTree as ET

    for host in ("https://www.bing.com/search", "https://cn.bing.com/search"):
        try:
            resp = session.get(
                host,
                params={"q": query, "format": "rss", "count": count, "setlang": "zh-CN"},
                timeout=12,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception:
            continue

        items = []
        for item in root.findall(".//item"):
            title = _strip_tags(item.findtext("title") or "")
            url = (item.findtext("link") or "").strip()
            snippet = _strip_tags(item.findtext("description") or "")
            if title and url:
                items.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source": "bing",
                })
            if len(items) >= count:
                break
        if items:
            return items
    return []


def _unwrap_ddg(url: str) -> str:
    """DDG 的结果链接常包一层 /l/?uddg=...，还原成真实地址。"""
    if url.startswith("//"):
        url = "https:" + url
    if "duckduckgo.com/l/" in url:
        qs = parse_qs(urlparse(url).query)
        if qs.get("uddg"):
            return unquote(qs["uddg"][0])
    return url


def _search_ddg_html(session: requests.Session, query: str, count: int) -> list[dict]:
    """DuckDuckGo 的无 JS 页面，正则解析。结构会变，所以整段包在 try 里。"""
    try:
        resp = session.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query, "kl": "cn-zh"},
            timeout=12,
        )
        resp.raise_for_status()
    except Exception:
        return []

    body = resp.text
    links = re.findall(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        body, re.S | re.I,
    )
    snippets = re.findall(
        r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
        body, re.S | re.I,
    )

    items = []
    for i, (url, title) in enumerate(links):
        real_url = _unwrap_ddg(html.unescape(url))
        title = _strip_tags(title)
        if not title or not real_url.startswith("http") or "duckduckgo.com/y.js" in real_url:
            continue
        items.append({
            "title": title,
            "url": real_url,
            "snippet": _strip_tags(snippets[i]) if i < len(snippets) else "",
            "source": "duckduckgo",
        })
        if len(items) >= count:
            break
    return items


def _search_ddg_api(session: requests.Session, query: str, count: int) -> list[dict]:
    """Instant Answer 是兜底中的兜底：只覆盖有词条的查询，但接口很稳。"""
    try:
        resp = session.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return []

    items = []
    if data.get("AbstractText"):
        items.append({
            "title": data.get("Heading") or query,
            "url": data.get("AbstractURL") or "",
            "snippet": data["AbstractText"],
            "source": "ddg-api",
        })

    def walk(topics):
        for t in topics:
            if isinstance(t, dict) and t.get("Topics"):
                walk(t["Topics"])
            elif isinstance(t, dict) and t.get("Text") and t.get("FirstURL"):
                items.append({
                    "title": t["Text"][:60],
                    "url": t["FirstURL"],
                    "snippet": t["Text"],
                    "source": "ddg-api",
                })

    walk(data.get("RelatedTopics") or [])
    return items[:count]


def web_search(query: str, count: int = 5) -> dict:
    """
    联网搜索，返回结构化结果。

    返回 {"ok", "query", "engine", "results", "latency_ms"}。
    三级来源依次尝试；全部失败时 ok=False，让 Agent 明确知道「这次没搜到」，
    而不是拿到一个空列表还以为「世界上没有这个东西」。
    """
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "query 为空", "results": [], "latency_ms": 0}

    count = max(1, min(int(count or 5), MAX_RESULTS))
    started = time.perf_counter()
    session = _new_session()
    errors = []

    for engine, fn in (
        ("bing", _search_bing_rss),
        ("duckduckgo", _search_ddg_html),
        ("ddg-api", _search_ddg_api),
    ):
        try:
            results = fn(session, query, count)
        except Exception as e:  # 单个来源异常不影响继续降级
            errors.append(f"{engine}: {type(e).__name__}: {e}")
            continue
        if results:
            # 按 URL 去重：同一篇文章常被多个来源重复收录
            seen, uniq = set(), []
            for r in results:
                if r["url"] not in seen:
                    seen.add(r["url"])
                    uniq.append(r)
            return {
                "ok": True,
                "query": query,
                "engine": engine,
                "results": uniq,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        errors.append(f"{engine}: 无结果")

    return {
        "ok": False,
        "query": query,
        "results": [],
        "error": "所有搜索来源均失败；" + "；".join(errors),
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


# ---------------------------------------------------------------- 抓取

class _TextExtractor(HTMLParser):
    """把 HTML 转成可读文本：丢掉脚本样式，块级标签转换行。"""

    SKIP = {"script", "style", "noscript", "svg", "template", "iframe"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "blockquote", "pre", "table", "ul", "ol", "hr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth == 0 and data:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v\u00a0]+", " ", raw)
        lines = [line.strip() for line in raw.split("\n")]
        # 连续空行压成一个，避免正文里出现大段空洞
        out, blank = [], False
        for line in lines:
            if line:
                out.append(line)
                blank = False
            elif not blank:
                out.append("")
                blank = True
        return "\n".join(out).strip()


def _decode(raw: bytes, content_type: str) -> str:
    """按 响应头 → meta charset → utf-8 → gb18030 的顺序猜编码。"""
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I)
    candidates = [m.group(1)] if m else []
    meta = re.search(rb'<meta[^>]+charset=["\']?([\w-]+)', raw[:4096], re.I)
    if meta:
        candidates.append(meta.group(1).decode("ascii", "ignore"))
    candidates += ["utf-8", "gb18030"]

    for enc in candidates:
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _assert_public_url(url: str) -> None:
    """
    URL 来自模型，必须当不可信输入处理：
    挡掉非 http(s)、本机/内网地址，防止一次「抓网页」变成对内网服务的探测。
    """
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("只支持 http/https 链接")
    host = p.hostname or ""
    if not host:
        raise ValueError("URL 缺少主机名")
    if host.lower() in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("不允许访问本机或内网地址")

    # 域名要解析后逐个检查，否则 127.0.0.1.nip.io 这类域名能绕过字面量判断
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"域名解析失败：{host}") from e

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"不允许访问内网地址：{ip}")


def fetch_url(url: str, max_chars: int = DEFAULT_FETCH_CHARS) -> dict:
    """
    抓取网页并转成纯文本。

    返回 {"ok", "url", "title", "text", "truncated", "latency_ms"}。
    """
    started = time.perf_counter()
    url = (url or "").strip()
    try:
        _assert_public_url(url)
    except ValueError as e:
        return {"ok": False, "url": url, "error": str(e), "latency_ms": 0}

    max_chars = max(500, min(int(max_chars or DEFAULT_FETCH_CHARS), 20000))
    session = _new_session()

    try:
        with session.get(url, timeout=(8, 25), stream=True, allow_redirects=True) as resp:
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()

            if "application/pdf" in ctype:
                return {
                    "ok": False, "url": url,
                    "error": "该链接是 PDF，本工具不解析 PDF；请换一个 HTML 页面或直接引用搜索摘要",
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                }

            raw = b""
            for chunk in resp.iter_content(65536):
                raw += chunk
                if len(raw) >= MAX_RAW_BYTES:
                    break
            encoding = resp.encoding
    except requests.RequestException as e:
        return {
            "ok": False, "url": url,
            "error": f"抓取失败：{type(e).__name__}: {e}",
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    if "json" in ctype:
        text = raw.decode("utf-8", errors="replace")
        title = ""
    else:
        page = _decode(raw, ctype)
        title_match = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
        title = _strip_tags(title_match.group(1)) if title_match else ""
        parser = _TextExtractor()
        try:
            parser.feed(page)
        except Exception:
            pass
        text = parser.text()

    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars].rstrip() + f"\n\n[已截断，原文约 {len(text)} 字符]"

    return {
        "ok": True,
        "url": url,
        "title": title,
        "text": text,
        "truncated": truncated,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }
