import html
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional

import requests
from groq import Groq
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, ConfigDict, Field


class BulletLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_sub_arrow: bool = Field(description="True for '→' sub-points, False for main '•' bullets")
    label: str = Field(description="Short Telugu/English label before colon, e.g., 'తేదీ', 'ముఖ్యాంశం', 'ప్రారంభం', or empty string")
    value: str = Field(description="Concise Telugu + key English term text for this bullet")
    highlight_phrase: str = Field(description="Exact short phrase inside value to highlight in yellow/pink, or empty string")


class TopicSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Bilingual Telugu + English topic heading, e.g., 'ప్రపంచ సింహాల దినోత్సవం - World Lion Day'")
    image_search_query: str = Field(description="2-3 simple English nouns for finding a clean topic icon/photo on Wikimedia, e.g., 'lion wildlife', 'space rocket', 'medal trophy'")
    bullets: List[BulletLine] = Field(description="3 to 4 crisp exam-oriented bullets/sub-bullets")
    one_liner_key: str = Field(description="Short topic keyword for Quick Recall box at bottom")
    one_liner_value: str = Field(description="Short 4-6 word key answer for Quick Recall box")


class DailySheetPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: List[TopicSection] = Field(description="Exactly 5 most important exam-relevant current affairs topics")
    instagram_caption: str = Field(description="Engaging Telugu + English Instagram caption with hashtags")


def get_latest_video_id(channel_id: str) -> tuple[str, str]:
    rss_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    resp = requests.get(rss_url, timeout=20)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "yt": "http://www.youtube.com/xml/schemas/2015",
    }
    entries = root.findall("atom:entry", ns)
    if not entries:
        raise RuntimeError("No videos found in channel RSS feed.")

    for entry in entries:
        title = entry.find("atom:title", ns).text or ""
        link = entry.find("atom:link", ns).attrib.get("href", "")
        if "current affairs" in title.lower() and "/shorts/" not in link:
            return entry.find("yt:videoId", ns).text, title

    for entry in entries:
        link = entry.find("atom:link", ns).attrib.get("href", "")
        if "/shorts/" not in link:
            return entry.find("yt:videoId", ns).text, entry.find("atom:title", ns).text

    return entries[0].find("yt:videoId", ns).text, entries[0].find("atom:title", ns).text


def fetch_transcript_text(video_id: str) -> str:
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    resp = requests.get(
        "https://api.supadata.ai/v1/transcript",
        params={"url": video_url, "text": "true"},
        headers={"x-api-key": os.environ["SUPADATA_API_KEY"]},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data.get("content", "")
    if not content:
        raise RuntimeError(f"Empty transcript returned for video {video_id}: {data}")
    return content


def fetch_wikimedia_thumbnail(query: str) -> Optional[str]:
    """Fetch a clean free thumbnail URL from Wikimedia Commons for the topic."""
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap|drawing {query}",
                "gsrnamespace": 6,
                "gsrlimit": 3,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 300,
                "format": "json",
            },
            headers={"User-Agent": "DailyCurrentAffairsBot/1.0"},
            timeout=10,
        )
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            info = page.get("imageinfo", [{}])[0]
            thumb = info.get("thumburl") or info.get("url")
            if thumb and not thumb.lower().endswith(".tif"):
                return thumb
    except Exception:
        pass
    return None


def pick_available_groq_model(client: Groq) -> str:
    available = [m.id for m in client.models.list().data]
    preferred = [
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "llama-3.1-8b-instant",
    ]
    for model_id in preferred:
        if model_id in available:
            return model_id
    for model_id in available:
        if not any(skip in model_id.lower() for skip in ("whisper", "guard", "tts", "orpheus")):
            return model_id
    raise RuntimeError(f"No suitable text model found in: {available}")


def generate_telugu_sheet(transcript_text: str, video_title: str) -> DailySheetPayload:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    model_id = pick_available_groq_model(client)
    print(f"Using Groq model: {model_id}")

    prompt = f"""
    You are creating aesthetic handwritten-style Telugu + English competitive exam study notes (for TSPSC, APPSC, SSC, RRB) matching a neat single-page study sheet.
    Analyze this transcript ("{video_title}") and extract the 5 most important current affairs topics.

    Style Rules:
    1. Mix clear natural Telugu explanations with important English proper nouns/schemes/themes (e.g., "ప్రపంచ సింహాల దినోత్సవం - World Lion Day").
    2. Each topic must have 3-4 short, structured bullets using labels like "తేదీ", "ముఖ్యాంశం", "ప్రారంభం", "ఉద్దేశం", "Theme", or "స్థానం".
    3. Pick a short exact phrase inside each bullet (`highlight_phrase`) to highlight (numbers, dates, awards, locations).
    4. Provide a 2-word English `image_search_query` for each topic's small illustration.
    5. Return ONLY valid JSON matching this exact schema:
    {{
      "topics": [
        {{
          "title": "Telugu + English Heading",
          "image_search_query": "two english nouns",
          "bullets": [
            {{
              "is_sub_arrow": false,
              "label": "తేదీ",
              "value": "డిసెంబర్ 10",
              "highlight_phrase": "డిసెంబర్ 10"
            }}
          ],
          "one_liner_key": "Short topic key",
          "one_liner_value": "Short answer"
        }}
      ],
      "instagram_caption": "Engaging Telugu + English Instagram caption with hashtags"
    }}

    Transcript:
    {transcript_text[:10000]}
    """

    kwargs = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You output structured Telugu + English competitive exam study notes in strict JSON."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 4096,
        "temperature": 0.3,
    }
    if "gpt-oss" in model_id or "qwen3" in model_id:
        kwargs["reasoning_effort"] = "low"

    response = client.chat.completions.create(**kwargs)
    return DailySheetPayload.model_validate_json(response.choices[0].message.content)


def format_highlighted_value(value: str, highlight: str, idx: int) -> str:
    escaped_val = html.escape(value)
    if not highlight:
        return escaped_val
    escaped_hl = html.escape(highlight)
    if escaped_hl not in escaped_val:
        return escaped_val
    hl_class = ["hl-yellow", "hl-pink", "hl-blue"][idx % 3]
    return escaped_val.replace(escaped_hl, f'<span class="{hl_class}">{escaped_hl}</span>', 1)


def render_sheet(sheet: DailySheetPayload, page_handle: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    template_str = Path("template.html").read_text(encoding="utf-8")

    ist = timezone(timedelta(hours=5, minutes=30))
    date_str = datetime.now(ist).strftime("%d %b %Y").upper()

    topics_html = ""
    recall_html = ""

    for idx, topic in enumerate(sheet.topics, start=1):
        bullets_html = ""
        for b_idx, b in enumerate(topic.bullets):
            prefix = '<span class="arrow-mark">→</span>' if b.is_sub_arrow else '<span class="bullet-dot">•</span>'
            label_cls = "label-maroon" if b_idx % 2 == 0 else "label-green"
            label_part = f'<span class="{label_cls}">{html.escape(b.label)} : </span>' if b.label else ""
            val_part = format_highlighted_value(b.value, b.highlight_phrase, idx + b_idx)
            bullets_html += f'<li class="bullet-item">{prefix}{label_part}{val_part}</li>'

        thumb_url = fetch_wikimedia_thumbnail(topic.image_search_query)
        art_html = f'<div class="topic-art"><img src="{html.escape(thumb_url)}" alt="" /></div>' if thumb_url else ""

        topics_html += f"""
        <div class="topic-block">
          <div class="topic-text">
            <div class="topic-title"><span class="num-circle">{idx}</span><span>{html.escape(topic.title)}</span></div>
            <ul class="bullet-list">{bullets_html}</ul>
          </div>
          {art_html}
        </div>
        """

        recall_html += f"""
        <li class="recall-item">* <span class="recall-key">{html.escape(topic.one_liner_key)}</span> : <span class="recall-val">{html.escape(topic.one_liner_value)}</span></li>
        """

    filled_html = (
        template_str.replace("{{DATE_STR}}", date_str)
        .replace("{{TOPICS_HTML}}", topics_html)
        .replace("{{RECALL_HTML}}", recall_html)
        .replace("{{PAGE_HANDLE}}", html.escape(page_handle))
    )

    temp_html = out_dir / "daily_sheet.html"
    temp_html.write_text(filled_html, encoding="utf-8")

    png_path = out_dir / "daily_current_affairs_sheet.png"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=2)
        page.goto(temp_html.resolve().as_uri(), wait_until="networkidle")
        page.screenshot(path=str(png_path))
        browser.close()

    return png_path


def send_to_telegram(image_path: Path, caption: str) -> None:
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    base_url = f"https://api.telegram.org/bot{bot_token}"

    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/sendDocument",
            data={"chat_id": chat_id, "caption": image_path.name},
            files={"document": f},
            timeout=30,
        )
        resp.raise_for_status()

    requests.post(
        f"{base_url}/sendMessage",
        data={"chat_id": chat_id, "text": f"📋 Instagram Caption:\n\n{caption}"},
        timeout=20,
    ).raise_for_status()


def main():
    channel_id = os.environ["YOUTUBE_CHANNEL_ID"]
    page_handle = os.environ.get("INSTAGRAM_HANDLE", "@tspsc_decoded")

    video_id, title = get_latest_video_id(channel_id)
    print(f"Processing latest video: {title} ({video_id})")

    transcript = fetch_transcript_text(video_id)
    sheet = generate_telugu_sheet(transcript, title)
    png_path = render_sheet(sheet, page_handle, Path("output"))
    send_to_telegram(png_path, sheet.instagram_caption)
    print("Done! Study sheet delivered to Telegram.")


if __name__ == "__main__":
    main()
