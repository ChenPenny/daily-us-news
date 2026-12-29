#!/usr/bin/env python3
"""Fetch one recent U.S. news story via RSS, generate an interactive English
learning page with the Gemini API, and update index.html (stdlib only)."""

from __future__ import annotations

import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = ROOT / "index.html"
ANCHOR = "<!-- New daily entries are prepended here -->"
TAIPEI = ZoneInfo("Asia/Taipei")

TOPIC_GROUPS = [
    ("Food & Dining", [
        ("NPR Food", "https://feeds.npr.org/1053/rss.xml"),
        ("The New York Times (Food)", "https://rss.nytimes.com/services/xml/rss/nyt/DiningandWine.xml"),
    ]),
    ("Travel & Transit", [
        ("The New York Times (Travel)", "https://rss.nytimes.com/services/xml/rss/nyt/Travel.xml"),
    ]),
    ("Entertainment & Arts", [
        ("BBC Entertainment & Arts", "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml"),
        ("NPR Movies", "https://feeds.npr.org/1045/rss.xml"),
        ("NPR Arts & Life", "https://feeds.npr.org/1008/rss.xml"),
        ("The New York Times (Movies)", "https://rss.nytimes.com/services/xml/rss/nyt/Movies.xml"),
    ]),
    ("Style & Living", [
        ("The New York Times (Style)", "https://rss.nytimes.com/services/xml/rss/nyt/FashionandStyle.xml"),
        ("The New York Times (Well)", "https://rss.nytimes.com/services/xml/rss/nyt/Well.xml"),
    ]),
    ("Home & Housing", [
        ("The New York Times (Real Estate & Home)", "https://rss.nytimes.com/services/xml/rss/nyt/RealEstate.xml"),
        ("NPR Wellness & Health", "https://feeds.npr.org/1027/rss.xml"),
    ]),
    ("Tech & Everyday Life", [
        ("NPR Technology", "https://feeds.npr.org/1019/rss.xml"),
        ("BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
        ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
    ]),
]

HEAVY_TOPIC_RE = re.compile(
    r"\b(murder|shooting|killed|deadly|lawsuit|indict|senate|congress|president|white house|tariff|war|airstrike|missile|military|copyright office|obituary|dies at|dead at|death)\b",
    flags=re.I,
)


def strip_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_url(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (daily-us-news-english-bot)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def existing_headlines() -> set[str]:
    if not INDEX_PATH.exists():
        return set()
    content = INDEX_PATH.read_text(encoding="utf-8")
    matches = re.findall(r'<h2 class="lesson-en">(.*?)</h2>', content, flags=re.S)
    return {strip_html(m).lower() for m in matches}


def pick_news_item(seen_titles: set[str], date_str: str) -> dict[str, str]:
    # Rotate across 6 lighthearted everyday categories: Food, Travel, Entertainment, Style, Home, Tech.
    try:
        start_idx = dt.date.fromisoformat(date_str).toordinal() % len(TOPIC_GROUPS)
    except ValueError:
        start_idx = 0
    rotated_groups = TOPIC_GROUPS[start_idx:] + TOPIC_GROUPS[:start_idx]
    ordered_feeds = [
        (source_name, feed_url, topic)
        for topic, feeds in rotated_groups
        for source_name, feed_url in feeds
    ]

    fallback_candidates: list[dict[str, str]] = []
    for source_name, feed_url, topic in ordered_feeds:
        try:
            raw = fetch_url(feed_url)
            root = ET.fromstring(raw)
        except Exception as exc:
            print(f"[warn] Failed to fetch {source_name}: {exc}", file=sys.stderr, flush=True)
            continue

        light_candidates: list[dict[str, str]] = []
        for item in root.findall(".//item")[:15]:
            title = strip_html(item.findtext("title") or "")
            desc = strip_html(item.findtext("description") or "")
            link = (item.findtext("link") or "").strip()
            pub_date = strip_html(item.findtext("pubDate") or "")
            if not title or not link or len(desc) < 40:
                continue
            if title.lower() in seen_titles:
                continue
            entry = {
                "source": source_name,
                "topic": topic,
                "title": title,
                "description": desc,
                "link": link,
                "pub_date": pub_date,
            }
            if HEAVY_TOPIC_RE.search(f"{title} {desc}"):
                fallback_candidates.append(entry)
                continue
            light_candidates.append(entry)
            if len(light_candidates) >= 5:
                break

        if light_candidates:
            return light_candidates[0]

    if fallback_candidates:
        return fallback_candidates[0]
    raise RuntimeError("Could not find any fresh everyday/lifestyle/tech news item from RSS feeds.")


def discover_models(api_key: str) -> list[str]:
    preferred_env = os.environ.get("GEMINI_MODEL", "").strip()
    candidates: list[str] = []
    if preferred_env:
        candidates.append(preferred_env)

    # Query available models dynamically so deprecated model IDs never break the job.
    try:
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
            headers={"x-goog-api-key": api_key},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        usable: list[str] = []
        skip_tokens = (
            "image", "tts", "audio", "embedding", "live", "veo", "imagen",
            "robotics", "computer-use", "deep-research", "banana", "transcribe",
            "learnlm", "gemma",
        )
        for m in payload.get("models", []):
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = (m.get("name") or "").replace("models/", "").strip()
            low = name.lower()
            if not low.startswith("gemini-") or any(t in low for t in skip_tokens):
                continue
            usable.append(name)

        def rank(name: str) -> tuple[int, int, float, str]:
            low = name.lower()
            # Prefer fast stable flash-lite first, then flash, then newer versions
            is_lite = 0 if "flash-lite" in low else (1 if "flash" in low else 2)
            is_preview = 1 if ("preview" in low or "exp" in low) else 0
            ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
            ver_num = float(ver_match.group(1)) if ver_match else 0.0
            return (is_lite, is_preview, -ver_num, name)

        usable.sort(key=rank)
        candidates.extend(usable[:8])
        print(f"[info] Discovered candidate models: {candidates}", flush=True)
    except Exception as exc:
        print(f"[warn] Could not list models dynamically: {exc}", file=sys.stderr, flush=True)

    # Static fallbacks
    for fallback in ("gemini-flash-lite-latest", "gemini-flash-latest"):
        if fallback not in candidates:
            candidates.append(fallback)
    return list(dict.fromkeys(candidates))


def call_gemini(api_key: str, prompt: str) -> dict:
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.4,
                "responseMimeType": "application/json",
            },
        }
    ).encode("utf-8")

    models = discover_models(api_key)
    last_err: Exception | None = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            print(f"[info] Trying model: {model}", flush=True)
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            parts = body["candidates"][0]["content"].get("parts", [])
            text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
            text = "\n".join(text_parts).strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
            parsed = json.loads(text)
            print(f"[info] Generated lesson using model: {model}", flush=True)
            return parsed
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = exc
            print(f"[warn] Model {model} failed: HTTP {exc.code} {exc.reason} | {err_body}", file=sys.stderr, flush=True)
        except Exception as exc:
            last_err = exc
            print(f"[warn] Model {model} failed: {exc}", file=sys.stderr, flush=True)

    raise RuntimeError(f"All Gemini API models failed. Last error: {last_err}")


def build_prompt(item: dict[str, str], date_str: str) -> str:
    topic = item.get("topic", "Lifestyle")
    return f"""
You are an expert English teacher creating a friendly, engaging daily {topic} English lesson for Traditional Chinese (繁體中文) learners (practical B1–B2/C1 everyday English).

Use ONLY the facts provided in this news item (do NOT fabricate quotes, statistics, or events not supported by the headline/description; keep the summary faithful, lighthearted, and easy to read):
- Date: {date_str}
- Topic: {topic}
- Source: {item["source"]}
- Published: {item["pub_date"]}
- Headline: {item["title"]}
- Summary/Description: {item["description"]}
- URL: {item["link"]}

Choose 5 practical, everyday vocabulary words that learners can realistically use in daily life (food, clothing, housing, transportation, travel, entertainment, wellness, or everyday tech). Keep tone warm, clear, and approachable.

Return ONLY valid JSON with this exact schema:
{{
  "headline_en": "Original or clean English headline",
  "headline_zh": "Natural Traditional Chinese translation of the headline",
  "category": "Short English label, e.g. Food · Dining / Travel · Tips / Entertainment · Movies / Style · Fashion / Home · Living / Tech · Daily Life",
  "digest_en": "One concise, clear English paragraph (4-5 sentences) summarizing the story accurately, naturally incorporating all 5 target vocabulary words (exact base or inflected forms).",
  "digest_zh": "Natural Traditional Chinese translation of digest_en.",
  "bullets": [
    {{"en": "Key point 1 in English", "zh": "重點 1 繁體中文"}},
    {{"en": "Key point 2 in English", "zh": "重點 2 繁體中文"}},
    {{"en": "Key point 3 in English", "zh": "重點 3 繁體中文"}},
    {{"en": "Key point 4 in English", "zh": "重點 4 繁體中文"}}
  ],
  "vocab": [
    {{
      "word": "base word (lowercase)",
      "pos": "n. / v. / adj. / adv.",
      "ipa": "/IPA pronunciation/",
      "zh": "繁體中文釋義",
      "enDef": "Clear English definition",
      "newsEx": "1 example sentence grounded in the news context",
      "newsExZh": "繁體中文翻譯",
      "dailyEx": "1 everyday life example sentence",
      "dailyExZh": "繁體中文翻譯"
    }}
  ],
  "quiz": [
    {{
      "type": "閱讀理解 Reading",
      "q": "Multiple-choice question in English",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": 0,
      "explanation": "清楚的繁體中文解析（提到正確選項字母與原因）"
    }}
  ]
}}

Requirements:
- Exactly 5 items in "vocab" (useful B2–C1 vocabulary words).
- Exactly 8 items in "quiz": 3 "閱讀理解 Reading" questions based on the summary, followed by 5 "單字測驗 Vocabulary" questions covering all 5 vocabulary words (meaning or fill-in-the-blank).
- "answer" must be an integer 0, 1, 2, or 3. Vary correct answer positions evenly.
- All Chinese text MUST be Traditional Chinese (繁體中文), never Simplified Chinese.
""".strip()


def highlight_vocab(digest_en: str, vocab: list[dict]) -> str:
    safe = html.escape(digest_en)
    words = sorted({v["word"].strip() for v in vocab if v.get("word")}, key=len, reverse=True)
    for w in words:
        if not re.match(r"^[A-Za-z\- ]+$", w):
            continue
        pattern = rf"\b({re.escape(w)}(?:s|es|ed|ing|d)?)\b"
        safe = re.sub(pattern, r'<mark class="vocab-hl">\1</mark>', safe, count=1, flags=re.I)
    return safe


def render_lesson_html(date_str: str, item: dict[str, str], data: dict) -> str:
    title_en = html.escape(data["headline_en"])
    title_zh = html.escape(data["headline_zh"])
    category = html.escape(data.get("category") or "U.S. News")
    source_name = html.escape(item["source"])
    source_url = html.escape(item["link"])
    digest_en_html = highlight_vocab(data["digest_en"], data["vocab"])
    digest_zh = html.escape(data["digest_zh"])

    bullets_json = json.dumps(data["bullets"], ensure_ascii=False)
    vocab_json = json.dumps(data["vocab"], ensure_ascii=False)
    quiz_json = json.dumps(data["quiz"], ensure_ascii=False)
    lesson_key = f"daily-us-news-{date_str}"

    # Prevent closing script tag inside embedded JSON
    bullets_json = bullets_json.replace("</", "<\\/")
    vocab_json = vocab_json.replace("</", "<\\/")
    quiz_json = quiz_json.replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{date_str} | 每日美國新聞英文學習</title>
  <link rel="icon" type="image/svg+xml" href="icon.svg" />
  <link rel="icon" type="image/png" href="apple-touch-icon.png" />
  <link rel="apple-touch-icon" sizes="180x180" href="apple-touch-icon.png" />
  <style>
    :root {{
      --bg: #f5f7fb;
      --surface: #ffffff;
      --surface-alt: #eef2f8;
      --text: #1b2434;
      --text-muted: #5a677e;
      --border: #dde4ef;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --primary-soft: #e8f0fe;
      --success: #15803d;
      --success-bg: #e7f6ec;
      --danger: #b91c1c;
      --danger-bg: #fdecec;
      --shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
      --radius: 16px;
    }}
    [data-theme="dark"] {{
      --bg: #0f172a;
      --surface: #1e293b;
      --surface-alt: #273549;
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --border: #334155;
      --primary: #60a5fa;
      --primary-hover: #93c5fd;
      --primary-soft: rgba(96, 165, 250, 0.16);
      --success: #4ade80;
      --success-bg: rgba(34, 197, 94, 0.16);
      --danger: #f87171;
      --danger-bg: rgba(239, 68, 68, 0.16);
      --shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.65;
      transition: background 0.2s ease, color 0.2s ease;
    }}
    .container {{ max-width: 960px; margin: 0 auto; padding: 24px 18px 64px; }}
    .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 20px; }}
    .back-link {{ display: inline-flex; align-items: center; gap: 6px; color: var(--primary); text-decoration: none; font-weight: 600; font-size: 0.95rem; padding: 8px 12px; border-radius: 10px; background: var(--primary-soft); }}
    .back-link:hover {{ opacity: 0.88; }}
    .btn {{ appearance: none; border: 1px solid var(--border); background: var(--surface); color: var(--text); border-radius: 10px; padding: 8px 14px; font-size: 0.92rem; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: all 0.15s ease; }}
    .btn:hover {{ border-color: var(--primary); color: var(--primary); }}
    .btn-primary {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
    [data-theme="dark"] .btn-primary {{ color: #0f172a; }}
    .btn-primary:hover {{ background: var(--primary-hover); color: #fff; }}
    [data-theme="dark"] .btn-primary:hover {{ color: #0f172a; }}
    .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 26px; margin-bottom: 24px; box-shadow: var(--shadow); }}
    .meta-badges {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
    .badge {{ font-size: 0.8rem; font-weight: 700; padding: 4px 10px; border-radius: 999px; background: var(--primary-soft); color: var(--primary); }}
    .badge-neutral {{ background: var(--surface-alt); color: var(--text-muted); }}
    h1 {{ margin: 0 0 8px; font-size: clamp(1.45rem, 3vw, 2rem); line-height: 1.3; letter-spacing: -0.01em; }}
    .zh-headline {{ margin: 0 0 14px; font-size: 1.1rem; color: var(--text-muted); font-weight: 500; }}
    .source-row {{ font-size: 0.9rem; color: var(--text-muted); display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
    .source-row a {{ color: var(--primary); text-decoration: none; font-weight: 600; }}
    .source-row a:hover {{ text-decoration: underline; }}
    .section-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }}
    .section-header h2 {{ margin: 0; font-size: 1.25rem; display: flex; align-items: center; gap: 8px; }}
    .digest-box {{ background: var(--surface-alt); border-left: 4px solid var(--primary); border-radius: 10px; padding: 16px 18px; margin-bottom: 18px; font-size: 1rem; }}
    .bullet-list {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }}
    .bullet-item {{ padding: 12px 14px; border-radius: 12px; border: 1px solid var(--border); background: var(--bg); }}
    .bullet-en {{ margin: 0; font-weight: 500; }}
    .bullet-zh {{ margin: 6px 0 0; font-size: 0.94rem; color: var(--text-muted); }}
    .hide-zh .zh-text {{ display: none; }}
    mark.vocab-hl {{ background: var(--primary-soft); color: var(--primary); font-weight: 700; padding: 1px 5px; border-radius: 5px; }}
    .progress-wrap {{ display: flex; align-items: center; gap: 10px; font-size: 0.9rem; color: var(--text-muted); font-weight: 600; }}
    .progress-bar {{ width: 120px; height: 8px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; }}
    .progress-fill {{ height: 100%; width: 0%; background: var(--success); border-radius: 999px; transition: width 0.25s ease; }}
    .vocab-grid {{ display: grid; gap: 16px; }}
    .flashcard {{ border: 1px solid var(--border); border-radius: 14px; background: var(--bg); overflow: hidden; transition: border-color 0.2s ease; }}
    .flashcard.learned {{ border-color: var(--success); }}
    .flashcard-front, .flashcard-back {{ padding: 18px 20px; cursor: pointer; }}
    .flashcard-front {{ display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }}
    .word-main {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
    .word-title {{ font-size: 1.35rem; font-weight: 800; color: var(--primary); }}
    .word-pos {{ font-size: 0.82rem; font-weight: 700; color: var(--text-muted); background: var(--surface-alt); padding: 2px 8px; border-radius: 6px; }}
    .word-ipa {{ font-family: "Lucida Sans Unicode", "Segoe UI", sans-serif; color: var(--text-muted); font-size: 0.95rem; }}
    .flip-hint {{ font-size: 0.82rem; color: var(--text-muted); margin-top: 4px; }}
    .card-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .flashcard-back {{ display: none; border-top: 1px dashed var(--border); background: var(--surface); cursor: default; }}
    .flashcard.flipped .flashcard-back {{ display: block; }}
    .meaning-row {{ margin-bottom: 12px; }}
    .meaning-zh {{ font-size: 1.12rem; font-weight: 700; margin: 0 0 4px; }}
    .meaning-en {{ font-size: 0.94rem; color: var(--text-muted); margin: 0; }}
    .example-box {{ background: var(--surface-alt); border-radius: 10px; padding: 12px 14px; margin-top: 10px; }}
    .example-label {{ font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--primary); display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }}
    .example-en {{ margin: 0; font-weight: 500; }}
    .example-zh {{ margin: 4px 0 0; font-size: 0.9rem; color: var(--text-muted); }}
    .icon-btn {{ border: none; background: var(--primary-soft); color: var(--primary); border-radius: 8px; padding: 5px 10px; font-size: 0.82rem; font-weight: 700; cursor: pointer; touch-action: manipulation; }}
    .speed-control {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.84rem; font-weight: 600; color: var(--text-muted); background: var(--surface-alt); border: 1px solid var(--border); border-radius: 8px; padding: 3px 8px; }}
    .speed-select {{ appearance: none; border: none; background: transparent; color: var(--primary); font-size: 0.84rem; font-weight: 700; cursor: pointer; padding: 2px 4px; }}
    .speed-select:focus {{ outline: none; }}
    .icon-btn:hover {{ opacity: 0.85; }}
    .learn-toggle {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.86rem; font-weight: 600; cursor: pointer; padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); user-select: none; }}
    .flashcard.learned .learn-toggle {{ background: var(--success-bg); color: var(--success); border-color: var(--success); }}
    .quiz-item {{ padding: 18px; border: 1px solid var(--border); border-radius: 14px; background: var(--bg); margin-bottom: 16px; }}
    .quiz-meta {{ font-size: 0.78rem; font-weight: 700; color: var(--primary); margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.03em; }}
    .quiz-q {{ margin: 0 0 14px; font-weight: 700; font-size: 1.02rem; }}
    .options {{ display: grid; gap: 8px; }}
    .option-btn {{ width: 100%; text-align: left; padding: 11px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface); color: var(--text); font-size: 0.96rem; cursor: pointer; transition: all 0.15s ease; }}
    .option-btn:hover:not(:disabled) {{ border-color: var(--primary); background: var(--primary-soft); }}
    .option-btn.correct {{ border-color: var(--success); background: var(--success-bg); color: var(--success); font-weight: 700; }}
    .option-btn.wrong {{ border-color: var(--danger); background: var(--danger-bg); color: var(--danger); font-weight: 700; }}
    .option-btn:disabled {{ cursor: default; }}
    .explanation {{ display: none; margin-top: 12px; padding: 12px 14px; border-radius: 10px; font-size: 0.92rem; background: var(--surface); border-left: 4px solid var(--primary); }}
    .explanation.show {{ display: block; }}
    .explanation.is-correct {{ border-left-color: var(--success); }}
    .explanation.is-wrong {{ border-left-color: var(--danger); }}
    .score-banner {{ display: none; margin-top: 18px; padding: 20px; border-radius: 14px; background: var(--primary-soft); border: 1px solid var(--primary); text-align: center; }}
    .score-banner.show {{ display: block; }}
    .score-num {{ font-size: 2rem; font-weight: 800; color: var(--primary); margin: 4px 0; }}
    footer {{ text-align: center; font-size: 0.85rem; color: var(--text-muted); margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="container">
    <nav class="topbar">
      <a class="back-link" href="index.html">← 課程總覽（Archive）</a>
      <button class="btn" id="themeToggle" type="button">🌙 深色模式</button>
    </nav>

    <header class="card">
      <div class="meta-badges">
        <span class="badge">{date_str}</span>
        <span class="badge badge-neutral">{category}</span>
        <span class="badge badge-neutral">B2–C1 English</span>
      </div>
      <h1>{title_en}</h1>
      <p class="zh-headline">{title_zh}</p>
      <div class="source-row">
        <span>來源：{source_name}（{date_str}）</span>
        <a href="{source_url}" target="_blank" rel="noopener noreferrer">閱讀原文 ↗</a>
        <button class="icon-btn" id="speakDigestBtn" type="button">🔊 朗讀英文摘要</button>
        <label class="speed-control">聲音
          <select class="speed-select voice-select" aria-label="朗讀聲音性別">
            <option value="female" selected>女聲</option>
            <option value="male">男聲</option>
          </select>
        </label>
        <label class="speed-control">語速
          <select class="speed-select rate-select" aria-label="朗讀語速">
            <option value="0.6">0.6x 超慢</option>
            <option value="0.75">0.75x 慢速</option>
            <option value="0.9" selected>0.9x 微慢</option>
            <option value="1">1.0x 正常</option>
            <option value="1.15">1.15x 微快</option>
            <option value="1.3">1.3x 快速</option>
          </select>
        </label>
      </div>
    </header>

    <section class="card" id="summarySection">
      <div class="section-header">
        <h2>📰 新聞重點摘要（Key Summary）</h2>
        <button class="btn" id="toggleZhBtn" type="button">🙈 隱藏中文翻譯</button>
      </div>
      <div class="digest-box" id="digestEn">{digest_en_html}</div>
      <p class="bullet-zh zh-text" style="margin: -10px 0 18px 4px;">{digest_zh}</p>
      <ul class="bullet-list" id="summaryBullets"></ul>
    </section>

    <section class="card">
      <div class="section-header">
        <h2>📚 五個必學單字卡（Vocabulary Flashcards）</h2>
        <div class="progress-wrap">
          <label class="speed-control">聲音
            <select class="speed-select voice-select" aria-label="單字朗讀聲音性別">
              <option value="female" selected>女聲</option>
              <option value="male">男聲</option>
            </select>
          </label>
          <label class="speed-control">語速
            <select class="speed-select rate-select" aria-label="單字朗讀語速">
              <option value="0.6">0.6x</option>
              <option value="0.75">0.75x</option>
              <option value="0.9" selected>0.9x</option>
              <option value="1">1.0x</option>
              <option value="1.15">1.15x</option>
              <option value="1.3">1.3x</option>
            </select>
          </label>
          <span id="learnedText">已學會 0 / 5</span>
          <div class="progress-bar"><div class="progress-fill" id="learnedBar"></div></div>
        </div>
      </div>
      <p style="margin: 0 0 16px; color: var(--text-muted); font-size: 0.93rem;">
        點擊任一單字卡即可翻面查看解釋與例句；點擊 🔊 可使用瀏覽器語音朗讀美式發音（en-US，iPhone 請確認未開啟靜音模式）。
      </p>
      <div class="vocab-grid" id="vocabGrid"></div>
    </section>

    <section class="card">
      <div class="section-header">
        <h2>✍️ 互動隨堂測驗（Comprehension & Vocab Quiz）</h2>
        <div style="display:flex; gap:8px; align-items:center;">
          <span class="badge badge-neutral" id="quizProgress">已完成 0 / 8</span>
          <button class="btn" id="retryQuizBtn" type="button">🔄 重新作答</button>
        </div>
      </div>
      <div id="quizContainer"></div>
      <div class="score-banner" id="scoreBanner">
        <div style="font-weight:700;">測驗完成！</div>
        <div class="score-num" id="scoreText">0 / 8</div>
        <div id="scoreMsg" style="color: var(--text-muted); margin-bottom: 12px;"></div>
        <button class="btn btn-primary" id="retryQuizBtnBottom" type="button">再挑戰一次</button>
      </div>
    </section>

    <footer>每日美國新聞英文學習 · Daily US News English Learning App · 自動由雲端產生</footer>
  </div>

  <script>
    const LESSON_KEY = {json.dumps(lesson_key)};
    const BULLETS = {bullets_json};
    const VOCAB = {vocab_json};
    const QUIZ = {quiz_json};

    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));

    const themeToggle = document.getElementById("themeToggle");
    function applyTheme(theme) {{
      document.documentElement.setAttribute("data-theme", theme);
      themeToggle.textContent = theme === "dark" ? "☀️ 淺色模式" : "🌙 深色模式";
      localStorage.setItem("daily-us-news-theme", theme);
    }}
    applyTheme(localStorage.getItem("daily-us-news-theme") || (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
    themeToggle.addEventListener("click", () => applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"));

    let activeUtterance = null;
    let activeSpeakBtn = null;
    const GENDER_KEY = "daily-us-news-voice-gender";
    const FEMALE_RE = /samantha|ava|allison|nicky|zoe|susan|karen|moira|tessa|victoria|kate|serena|aria|jenny|zira|hazel|libby|sonia|natasha|fiona|veena|sara|emma|michelle|joanna|ivy|kendra|kimberly|salli|google us english|female/i;
    const MALE_RE = /alex|aaron|daniel|evan|nathan|tom|oliver|fred|gordon|lee|rishi|david|mark|guy|christopher|ryan|thomas|george|james|andrew|brian|eric|jacob|arthur|matthew|joey|justin|kevin|male/i;
    function getVoiceGender() {{
      const g = localStorage.getItem(GENDER_KEY);
      return g === "male" ? "male" : "female";
    }}
    function pickEnglishVoice(gender) {{
      if (!("speechSynthesis" in window)) return null;
      const voices = window.speechSynthesis.getVoices() || [];
      if (!voices.length) return null;
      const want = gender === "male" ? "male" : "female";
      const wantRe = want === "male" ? MALE_RE : FEMALE_RE;
      const avoidRe = want === "male" ? FEMALE_RE : MALE_RE;
      const enUS = voices.filter((v) => /^en[-_]US$/i.test(v.lang));
      const anyEn = voices.filter((v) => /^en([-_]|$)/i.test(v.lang));
      const pick = (list) =>
        list.find((v) => wantRe.test(v.name) && v.localService) ||
        list.find((v) => wantRe.test(v.name)) ||
        null;
      return (
        pick(enUS) ||
        pick(anyEn) ||
        enUS.find((v) => !avoidRe.test(v.name)) ||
        anyEn.find((v) => !avoidRe.test(v.name)) ||
        enUS[0] ||
        anyEn[0] ||
        null
      );
    }}
    if ("speechSynthesis" in window) {{
      pickEnglishVoice(getVoiceGender());
      if (typeof window.speechSynthesis.addEventListener === "function") {{
        window.speechSynthesis.addEventListener("voiceschanged", () => pickEnglishVoice(getVoiceGender()));
      }} else {{
        window.speechSynthesis.onvoiceschanged = () => pickEnglishVoice(getVoiceGender());
      }}
    }}
    const voiceSelects = Array.from(document.querySelectorAll(".voice-select"));
    function applyVoiceGender(gender) {{
      const val = gender === "male" ? "male" : "female";
      localStorage.setItem(GENDER_KEY, val);
      voiceSelects.forEach((sel) => {{ sel.value = val; }});
    }}
    applyVoiceGender(getVoiceGender());
    voiceSelects.forEach((sel) => sel.addEventListener("change", (e) => applyVoiceGender(e.target.value)));
    function resetSpeakBtn() {{
      if (activeSpeakBtn && activeSpeakBtn.dataset.origLabel) {{
        activeSpeakBtn.textContent = activeSpeakBtn.dataset.origLabel;
      }}
      activeSpeakBtn = null;
    }}
    const RATE_KEY = "daily-us-news-rate";
    const speedSelects = Array.from(document.querySelectorAll(".rate-select"));
    function getSpeechRate() {{
      const val = parseFloat(localStorage.getItem(RATE_KEY) || "0.9");
      return Number.isFinite(val) ? Math.min(1.5, Math.max(0.5, val)) : 0.9;
    }}
    function applySpeechRate(rate) {{
      const val = String(rate);
      localStorage.setItem(RATE_KEY, val);
      speedSelects.forEach((sel) => {{ sel.value = val; }});
    }}
    applySpeechRate(getSpeechRate());
    speedSelects.forEach((sel) => sel.addEventListener("change", (e) => applySpeechRate(e.target.value)));

    function speak(text, btn) {{
      if (!("speechSynthesis" in window) || typeof SpeechSynthesisUtterance === "undefined") {{
        alert("此瀏覽器不支援語音朗讀功能。");
        return;
      }}
      const clean = String(text || "").trim();
      if (!clean) return;
      const synth = window.speechSynthesis;
      if (synth.paused) {{
        try {{ synth.resume(); }} catch (_) {{}}
      }}
      if (synth.speaking || synth.pending) {{
        try {{ synth.cancel(); }} catch (_) {{}}
      }}
      resetSpeakBtn();
      const u = new SpeechSynthesisUtterance(clean);
      u.lang = "en-US";
      u.rate = getSpeechRate();
      u.volume = 1;
      const voice = pickEnglishVoice(getVoiceGender());
      if (voice) u.voice = voice;
      activeUtterance = u;
      if (btn) {{
        if (!btn.dataset.origLabel) btn.dataset.origLabel = btn.textContent;
        activeSpeakBtn = btn;
        btn.textContent = "⏳";
      }}
      u.onstart = () => {{ if (activeSpeakBtn === btn && btn) btn.textContent = "🔊 播放中"; }};
      u.onend = () => {{ if (activeUtterance === u) {{ activeUtterance = null; resetSpeakBtn(); }} }};
      u.onerror = () => {{ if (activeUtterance === u) {{ activeUtterance = null; resetSpeakBtn(); }} }};
      synth.speak(u);
      setTimeout(() => {{ if (activeUtterance === u && !synth.speaking && !synth.pending) {{ activeUtterance = null; resetSpeakBtn(); }} }}, 6000);
    }}
    const speakDigestBtn = document.getElementById("speakDigestBtn");
    speakDigestBtn.addEventListener("click", () => speak(document.getElementById("digestEn").innerText, speakDigestBtn));

    const summarySection = document.getElementById("summarySection");
    const toggleZhBtn = document.getElementById("toggleZhBtn");
    toggleZhBtn.addEventListener("click", () => {{
      const hidden = summarySection.classList.toggle("hide-zh");
      toggleZhBtn.textContent = hidden ? "👁️ 顯示中文翻譯" : "🙈 隱藏中文翻譯";
    }});

    const bulletsEl = document.getElementById("summaryBullets");
    BULLETS.forEach((b) => {{
      const li = document.createElement("li");
      li.className = "bullet-item";
      li.innerHTML = `<p class="bullet-en">${{esc(b.en)}}</p><p class="bullet-zh zh-text">${{esc(b.zh)}}</p>`;
      bulletsEl.appendChild(li);
    }});

    let learnedSet = new Set(JSON.parse(localStorage.getItem(LESSON_KEY + "-learned") || "[]"));
    function updateLearnedUI() {{
      const count = learnedSet.size;
      document.getElementById("learnedText").textContent = `已學會 ${{count}} / ${{VOCAB.length}}`;
      document.getElementById("learnedBar").style.width = `${{(count / Math.max(1, VOCAB.length)) * 100}}%`;
    }}
    function saveLearned() {{
      localStorage.setItem(LESSON_KEY + "-learned", JSON.stringify([...learnedSet]));
      updateLearnedUI();
    }}

    const vocabGrid = document.getElementById("vocabGrid");
    VOCAB.forEach((v) => {{
      const card = document.createElement("div");
      card.className = "flashcard" + (learnedSet.has(v.word) ? " learned" : "");
      card.innerHTML = `
        <div class="flashcard-front" role="button" tabindex="0" aria-expanded="false">
          <div>
            <div class="word-main">
              <span class="word-title">${{esc(v.word)}}</span>
              <span class="word-pos">${{esc(v.pos)}}</span>
              <span class="word-ipa">${{esc(v.ipa)}}</span>
            </div>
            <div class="flip-hint">點擊展開中文解釋與例句</div>
          </div>
          <div class="card-actions">
            <button class="icon-btn speak-word-btn" type="button">🔊 發音</button>
            <label class="learn-toggle"><input type="checkbox" ${{learnedSet.has(v.word) ? "checked" : ""}} />已學會</label>
          </div>
        </div>
        <div class="flashcard-back">
          <div class="meaning-row">
            <p class="meaning-zh">${{esc(v.zh)}}</p>
            <p class="meaning-en">${{esc(v.enDef)}}</p>
          </div>
          <div class="example-box">
            <div class="example-label"><span>News Example · 新聞情境例句</span><button class="icon-btn speak-news-btn" type="button">🔊</button></div>
            <p class="example-en">${{esc(v.newsEx)}}</p>
            <p class="example-zh">${{esc(v.newsExZh)}}</p>
          </div>
          <div class="example-box">
            <div class="example-label"><span>Daily Example · 日常生活例句</span><button class="icon-btn speak-daily-btn" type="button">🔊</button></div>
            <p class="example-en">${{esc(v.dailyEx)}}</p>
            <p class="example-zh">${{esc(v.dailyExZh)}}</p>
          </div>
        </div>`;
      const front = card.querySelector(".flashcard-front");
      const flip = () => {{
        const open = card.classList.toggle("flipped");
        front.setAttribute("aria-expanded", String(open));
        front.querySelector(".flip-hint").textContent = open ? "點擊收合卡片" : "點擊展開中文解釋與例句";
      }};
      front.addEventListener("click", (e) => {{ if (!e.target.closest(".card-actions")) flip(); }});
      front.addEventListener("keydown", (e) => {{ if ((e.key === "Enter" || e.key === " ") && !e.target.closest(".card-actions")) {{ e.preventDefault(); flip(); }} }});
      const speakWordBtn = card.querySelector(".speak-word-btn");
      const speakNewsBtn = card.querySelector(".speak-news-btn");
      const speakDailyBtn = card.querySelector(".speak-daily-btn");
      speakWordBtn.addEventListener("click", (e) => {{ e.stopPropagation(); speak(v.word, speakWordBtn); }});
      speakNewsBtn.addEventListener("click", () => speak(v.newsEx, speakNewsBtn));
      speakDailyBtn.addEventListener("click", () => speak(v.dailyEx, speakDailyBtn));
      const cb = card.querySelector("input[type='checkbox']");
      cb.addEventListener("change", () => {{
        if (cb.checked) {{ learnedSet.add(v.word); card.classList.add("learned"); }}
        else {{ learnedSet.delete(v.word); card.classList.remove("learned"); }}
        saveLearned();
      }});
      vocabGrid.appendChild(card);
    }});
    updateLearnedUI();

    const quizContainer = document.getElementById("quizContainer");
    const quizProgress = document.getElementById("quizProgress");
    const scoreBanner = document.getElementById("scoreBanner");
    const scoreText = document.getElementById("scoreText");
    const scoreMsg = document.getElementById("scoreMsg");
    let answered = 0, correct = 0;

    function renderQuiz() {{
      answered = 0; correct = 0;
      quizContainer.innerHTML = "";
      scoreBanner.classList.remove("show");
      quizProgress.textContent = `已完成 0 / ${{QUIZ.length}}`;
      const letters = ["A", "B", "C", "D"];
      QUIZ.forEach((item, idx) => {{
        const box = document.createElement("div");
        box.className = "quiz-item";
        box.innerHTML = `<div class="quiz-meta">Q${{idx + 1}} · ${{esc(item.type)}}</div><p class="quiz-q">${{esc(item.q)}}</p><div class="options"></div><div class="explanation"></div>`;
        const optsEl = box.querySelector(".options");
        const expEl = box.querySelector(".explanation");
        item.options.forEach((opt, optIdx) => {{
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "option-btn";
          btn.textContent = `${{letters[optIdx]}}. ${{opt}}`;
          btn.addEventListener("click", () => {{
            const all = optsEl.querySelectorAll(".option-btn");
            all.forEach((b) => (b.disabled = true));
            if (optIdx === item.answer) {{
              btn.classList.add("correct"); correct++;
              expEl.className = "explanation show is-correct";
              expEl.innerHTML = `<strong>✅ 答對了！</strong> ${{esc(item.explanation)}}`;
            }} else {{
              btn.classList.add("wrong"); all[item.answer].classList.add("correct");
              expEl.className = "explanation show is-wrong";
              expEl.innerHTML = `<strong>❌ 答錯了。</strong> ${{esc(item.explanation)}}`;
            }}
            answered++;
            quizProgress.textContent = `已完成 ${{answered}} / ${{QUIZ.length}}`;
            if (answered === QUIZ.length) {{
              const pct = Math.round((correct / QUIZ.length) * 100);
              scoreText.textContent = `${{correct}} / ${{QUIZ.length}} (${{pct}}%)`;
              scoreMsg.textContent = pct === 100 ? "太強了！滿分通關！" : pct >= 75 ? "表現很棒！再複習答錯的單字就更穩了。" : "不錯的開始！重新看過摘要與單字卡後再挑戰一次吧。";
              scoreBanner.classList.add("show");
            }}
          }});
          optsEl.appendChild(btn);
        }});
        quizContainer.appendChild(box);
      }});
    }}
    document.getElementById("retryQuizBtn").addEventListener("click", renderQuiz);
    document.getElementById("retryQuizBtnBottom").addEventListener("click", () => {{ renderQuiz(); quizContainer.scrollIntoView({{ behavior: "smooth", block: "start" }}); }});
    renderQuiz();
  </script>
</body>
</html>
"""


def update_index(date_str: str, headline_en: str, headline_zh: str) -> None:
    content = INDEX_PATH.read_text(encoding="utf-8")
    href = f'{date_str}.html'
    card = (
        f'      <a class="lesson-card" href="{href}">\n'
        f'        <span class="date-badge">{date_str}</span>\n'
        f'        <h2 class="lesson-en">{html.escape(headline_en)}</h2>\n'
        f'        <p class="lesson-zh">{html.escape(headline_zh)}</p>\n'
        f'      </a>'
    )
    if f'href="{href}"' in content:
        content = re.sub(
            rf'\s*<a class="lesson-card" href="{re.escape(href)}">.*?</a>',
            "\n" + card,
            content,
            flags=re.S,
        )
    elif ANCHOR in content:
        content = content.replace(ANCHOR, f"{ANCHOR}\n{card}", 1)
    else:
        raise RuntimeError(f"Could not find anchor comment in {INDEX_PATH}")
    INDEX_PATH.write_text(content, encoding="utf-8")


SITE_BASE_URL = "https://chenpenny.github.io/daily-us-news"


def wait_for_live_url(url: str, max_wait: int = 120) -> None:
    """Wait briefly for GitHub Pages to serve the new lesson so taps don't hit 404."""
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "daily-us-news-bot"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(10)


def parse_lesson_summary(date_str: str) -> tuple[str, str, list[dict]] | None:
    page_path = ROOT / f"{date_str}.html"
    if not page_path.exists():
        print(f"[warn] {page_path.name} not found; skipping notification.", flush=True)
        return None
    page = page_path.read_text(encoding="utf-8")
    h1_m = re.search(r"<h1>(.*?)</h1>", page, flags=re.S)
    zh_m = re.search(r'<p class="zh-headline">(.*?)</p>', page, flags=re.S)
    vocab_m = re.search(r"const VOCAB = (\[.*?\]);", page, flags=re.S)
    headline_en = strip_html(h1_m.group(1)) if h1_m else f"Daily Lesson {date_str}"
    headline_zh = strip_html(zh_m.group(1)) if zh_m else ""
    vocab_items: list[dict] = []
    if vocab_m:
        try:
            vocab_items = json.loads(vocab_m.group(1).replace("<\\/", "</"))
        except Exception as exc:
            print(f"[warn] Could not parse vocab for notification: {exc}", file=sys.stderr, flush=True)
    return headline_en, headline_zh, vocab_items


def send_worker_push_notification(date_str: str, headline_en: str, headline_zh: str, vocab_items: list[dict]) -> None:
    worker_url = os.environ.get("PUSH_WORKER_URL", "").strip().rstrip("/")
    send_secret = os.environ.get("PUSH_SEND_SECRET", "").strip()
    if not worker_url or not send_secret:
        print("[info] Cloudflare Worker push secrets not set; skipping Web Push.", flush=True)
        return

    lesson_url = f"{SITE_BASE_URL}/{date_str}.html"
    words_preview = ", ".join(v["word"] for v in vocab_items[:5] if v.get("word"))
    body_lines = [headline_zh, headline_en] if (headline_zh and headline_en) else [headline_zh or headline_en]
    if words_preview:
        body_lines.append(f"單字：{words_preview}")

    payload = json.dumps(
        {
            "title": f"📖 每日英文新聞（{date_str}）",
            "body": "\n".join(body_lines),
            "url": lesson_url,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{worker_url}/send",
        data=payload,
        headers={
            "Authorization": f"Bearer {send_secret}",
            "Content-Type": "application/json",
            "User-Agent": "daily-us-news-github-actions",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp_body = resp.read().decode("utf-8", errors="replace")[:300]
            print(f"[done] Cloudflare Worker push result: HTTP {resp.status} | {resp_body}", flush=True)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        print(f"[warn] Cloudflare Worker push failed: HTTP {exc.code} | {body}", file=sys.stderr, flush=True)
        raise


def send_telegram_notification(date_str: str, headline_en: str, headline_zh: str, vocab_items: list[dict]) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    raw_chat_ids = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not raw_chat_ids:
        print("[info] Telegram secrets not set; skipping Telegram notification.", flush=True)
        return

    vocab_lines = [
        f"• <b>{html.escape(v['word'])}</b> ({html.escape(v.get('pos', ''))}) — {html.escape(v.get('zh', ''))}"
        for v in vocab_items[:5]
    ]
    lesson_url = f"{SITE_BASE_URL}/{date_str}.html"
    parts = [
        f"📖 <b>每日英文新聞（{date_str}）</b>",
        "",
        f"<b>{html.escape(headline_en)}</b>",
    ]
    if headline_zh:
        parts.append(html.escape(headline_zh))
    if vocab_lines:
        parts.append("")
        parts.append("📚 今日 5 個單字：")
        parts.extend(vocab_lines)
    parts.append("")
    parts.append(f'👉 <a href="{lesson_url}">點此開始學習與測驗</a>')
    parts.append(f'🗂 <a href="{SITE_BASE_URL}/">課程總覽</a>')
    message = "\n".join(parts)

    chat_ids = [c.strip() for c in raw_chat_ids.split(",") if c.strip()]
    api_url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chat_id in chat_ids:
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
                "disable_web_page_preview": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                if resp.status == 200:
                    print(f"[done] Sent Telegram notification to {chat_id}", flush=True)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            print(f"[warn] Telegram send failed for {chat_id}: HTTP {exc.code} | {body}", file=sys.stderr, flush=True)
            raise
        except Exception as exc:
            print(f"[warn] Telegram send failed for {chat_id}: {exc}", file=sys.stderr, flush=True)
            raise


def send_notifications(date_str: str) -> None:
    parsed = parse_lesson_summary(date_str)
    if not parsed:
        return
    headline_en, headline_zh, vocab_items = parsed
    has_worker = bool(os.environ.get("PUSH_WORKER_URL", "").strip() and os.environ.get("PUSH_SEND_SECRET", "").strip())
    has_telegram = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    if has_worker or has_telegram:
        wait_for_live_url(f"{SITE_BASE_URL}/{date_str}.html")
    send_worker_push_notification(date_str, headline_en, headline_zh, vocab_items)
    send_telegram_notification(date_str, headline_en, headline_zh, vocab_items)


def main() -> None:
    date_str = os.environ.get("LESSON_DATE", "").strip() or dt.datetime.now(TAIPEI).strftime("%Y-%m-%d")
    if "--notify" in sys.argv[1:]:
        send_notifications(date_str)
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: GEMINI_API_KEY environment variable is not set.")

    out_path = ROOT / f"{date_str}.html"
    force = os.environ.get("FORCE_REGENERATE", "").strip() == "1"

    if out_path.exists() and not force:
        print(f"[info] {out_path.name} already exists; skipping (set FORCE_REGENERATE=1 to overwrite).")
        return

    seen = existing_headlines()
    item = pick_news_item(seen, date_str)
    print(f"[info] Picked {item.get('topic', '')} news from {item['source']}: {item['title']}", flush=True)

    data = call_gemini(api_key, build_prompt(item, date_str))
    page_html = render_lesson_html(date_str, item, data)
    out_path.write_text(page_html, encoding="utf-8")
    update_index(date_str, data["headline_en"], data["headline_zh"])
    print(f"[done] Wrote {out_path.name} and updated index.html")


if __name__ == "__main__":
    main()
