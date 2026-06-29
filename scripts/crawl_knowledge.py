#!/usr/bin/env python3
"""爬取并清洗心理学公开资料，输出为 Markdown 知识文件。

支持：
- 从 URL 列表抓取网页正文
- 从本地 TXT/HTML 导入
- 文本清洗（去 HTML、空白规范化、去重行）
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from html import unescape
from pathlib import Path
from urllib.parse import urlparse

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_URLS = [
    # 公开心理健康科普资源（示例种子，可自行扩展 urls.txt）
    "https://www.who.int/zh/news-room/fact-sheets/detail/mental-health-strengthening-our-response",
]


def clean_text(raw: str) -> str:
    text = unescape(raw)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "\n", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if len(ln) > 20]
    # 简单去重
    seen: set[str] = set()
    unique: list[str] = []
    for ln in lines:
        key = ln[:80]
        if key not in seen:
            seen.add(key)
            unique.append(ln)
    return "\n\n".join(unique)


def fetch_url(url: str, timeout: float = 30.0) -> str:
    headers = {"User-Agent": "PsyCounselingBot/1.0 (Educational Research)"}
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        return clean_text(resp.text)


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/").replace("/", "_") or "index"
    digest = hashlib.md5(url.encode()).hexdigest()[:8]
    return f"{path}_{digest}"[:60]


def save_markdown(content: str, out_dir: Path, name: str, category: str, source_url: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.md"
    header = f"# {name}\n\n> 来源: {source_url}\n\n"
    out_path.write_text(header + content, encoding="utf-8")
    return out_path


def import_local_file(path: Path, out_dir: Path, category: str) -> Path:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    cleaned = clean_text(raw) if "<" in raw[:500] else raw.strip()
    name = path.stem
    return save_markdown(cleaned, out_dir / category, name, category, f"file://{path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="爬取/导入心理学资料")
    parser.add_argument("--urls-file", type=Path, help="每行一个 URL")
    parser.add_argument("--local-dir", type=Path, help="导入本地 txt/html 目录")
    parser.add_argument("--category", default="crawled", help="输出子目录分类")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "knowledge")
    args = parser.parse_args()

    urls: list[str] = []
    if args.urls_file and args.urls_file.exists():
        urls = [ln.strip() for ln in args.urls_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    elif not args.local_dir:
        urls = DEFAULT_URLS

    saved: list[Path] = []
    for url in urls:
        try:
            print(f"抓取: {url}")
            content = fetch_url(url)
            if len(content) < 100:
                print(f"  跳过（内容过短）")
                continue
            path = save_markdown(content, args.out / args.category, slug_from_url(url), args.category, url)
            saved.append(path)
            print(f"  已保存: {path}")
        except Exception as exc:
            print(f"  失败: {exc}")

    if args.local_dir and args.local_dir.exists():
        for fp in args.local_dir.rglob("*"):
            if fp.suffix.lower() in (".txt", ".html", ".htm", ".md"):
                try:
                    path = import_local_file(fp, args.out, args.category)
                    saved.append(path)
                    print(f"导入: {path}")
                except Exception as exc:
                    print(f"  失败 {fp}: {exc}")

    print(f"\n共输出 {len(saved)} 个文件到 {args.out}")
    if saved:
        print("请运行: python scripts/build_knowledge_base.py --reset")


if __name__ == "__main__":
    main()
