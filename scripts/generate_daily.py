#!/usr/bin/env python3
"""Fetch one recent lighthearted English news story via RSS, generate lesson JSON
with the Gemini API, and embed it into the single-file index.html (stdlib only)."""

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
DATA_PATTERN = re.compile(
    r'(<!-- LESSONS_DATA_START -->\s*<script id="lessons-data" type="application/json">)(.*?)(</script>\s*<!-- LESSONS_DATA_END -->)',
    flags=re.S,
)
TAIPEI = ZoneInfo("Asia/Taipei")
SITE_BASE_URL = "https://chenpenny.github.io/daily-us-news"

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


def load_lessons() -> list[dict]:
    content = INDEX_PATH.read_text(encoding="utf-8")
    m = DATA_PATTERN.search(content)
    if not m:
        raise RuntimeError(f"Could not find LESSONS_DATA markers in {INDEX_PATH}")
    raw = m.group(2).strip().replace("<\\/", "</")
    return json.loads(raw) if raw else []


def save_lessons(lessons: list[dict]) -> None:
    # Keep newest dates first
    lessons.sort(key=lambda l: l.get("date", ""), reverse=True)
    content = INDEX_PATH.read_text(encoding="utf-8")
    if not DATA_PATTERN.search(content):
        raise RuntimeError(f"Could not find LESSONS_DATA markers in {INDEX_PATH}")
    safe_json = json.dumps(lessons, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    updated = DATA_PATTERN.sub(lambda m: f"{m.group(1)}{safe_json}{m.group(3)}", content, count=1)
    INDEX_PATH.write_text(updated, encoding="utf-8")


def pick_news_item(seen_titles: set[str], date_str: str) -> dict[str, str]:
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
- Exactly 5 items in "vocab".
- Exactly 8 items in "quiz": 3 "閱讀理解 Reading" questions based on the summary, followed by 5 "單字測驗 Vocabulary" questions covering all 5 vocabulary words.
- "answer" must be an integer 0, 1, 2, or 3. Vary correct answer positions evenly.
- All Chinese text MUST be Traditional Chinese (繁體中文), never Simplified Chinese.
""".strip()


def wait_for_live_url(url: str, max_wait: int = 120) -> None:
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


def send_worker_push_notification(lesson: dict) -> None:
    worker_url = os.environ.get("PUSH_WORKER_URL", "").strip().rstrip("/")
    send_secret = os.environ.get("PUSH_SEND_SECRET", "").strip()
    if not worker_url or not send_secret:
        print("[info] Cloudflare Worker push secrets not set; skipping Web Push.", flush=True)
        return

    date_str = lesson["date"]
    headline_en = lesson.get("headline_en", "")
    headline_zh = lesson.get("headline_zh", "")
    words_preview = ", ".join(v["word"] for v in (lesson.get("vocab") or [])[:5] if v.get("word"))
    body_lines = [headline_zh, headline_en] if (headline_zh and headline_en) else [headline_zh or headline_en]
    if words_preview:
        body_lines.append(f"單字：{words_preview}")

    payload = json.dumps(
        {
            "title": f"📖 每日英文新聞（{date_str}）",
            "body": "\n".join(body_lines),
            "url": f"{SITE_BASE_URL}/#{date_str}",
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


def send_telegram_notification(lesson: dict) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    raw_chat_ids = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not raw_chat_ids:
        print("[info] Telegram secrets not set; skipping Telegram notification.", flush=True)
        return

    date_str = lesson["date"]
    headline_en = lesson.get("headline_en", "")
    headline_zh = lesson.get("headline_zh", "")
    vocab_lines = [
        f"• <b>{html.escape(v['word'])}</b> ({html.escape(v.get('pos', ''))}) — {html.escape(v.get('zh', ''))}"
        for v in (lesson.get("vocab") or [])[:5]
    ]
    lesson_url = f"{SITE_BASE_URL}/#{date_str}"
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
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 200:
                print(f"[done] Sent Telegram notification to {chat_id}", flush=True)


def send_notifications(date_str: str) -> None:
    lessons = load_lessons()
    lesson = next((l for l in lessons if l.get("date") == date_str), None)
    if not lesson:
        print(f"[warn] Lesson {date_str} not found in index.html; skipping notification.", flush=True)
        return
    has_worker = bool(os.environ.get("PUSH_WORKER_URL", "").strip() and os.environ.get("PUSH_SEND_SECRET", "").strip())
    has_telegram = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
    if has_worker or has_telegram:
        wait_for_live_url(f"{SITE_BASE_URL}/")
    send_worker_push_notification(lesson)
    send_telegram_notification(lesson)


def main() -> None:
    date_str = os.environ.get("LESSON_DATE", "").strip() or dt.datetime.now(TAIPEI).strftime("%Y-%m-%d")
    if "--notify" in sys.argv[1:]:
        send_notifications(date_str)
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ERROR: GEMINI_API_KEY environment variable is not set.")

    lessons = load_lessons()
    force = os.environ.get("FORCE_REGENERATE", "").strip() == "1"
    if any(l.get("date") == date_str for l in lessons) and not force:
        print(f"[info] Lesson {date_str} already exists in index.html; skipping (set FORCE_REGENERATE=1 to overwrite).")
        return

    seen = {(l.get("headline_en") or "").strip().lower() for l in lessons}
    item = pick_news_item(seen, date_str)
    print(f"[info] Picked {item.get('topic', '')} news from {item['source']}: {item['title']}", flush=True)

    data = call_gemini(api_key, build_prompt(item, date_str))
    new_lesson = {
        "date": date_str,
        "category": data.get("category") or item.get("topic") or "Lifestyle",
        "headline_en": data["headline_en"],
        "headline_zh": data["headline_zh"],
        "source_name": item["source"],
        "source_url": item["link"],
        "digest_en": data["digest_en"],
        "digest_zh": data["digest_zh"],
        "bullets": data["bullets"],
        "vocab": data["vocab"],
        "quiz": data["quiz"],
    }
    lessons = [l for l in lessons if l.get("date") != date_str]
    lessons.insert(0, new_lesson)
    save_lessons(lessons)
    print(f"[done] Saved lesson {date_str} into index.html (total: {len(lessons)})", flush=True)


if __name__ == "__main__":
    main()
