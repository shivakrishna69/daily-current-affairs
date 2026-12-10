import html
import os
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
    label: str = Field(description="Short Telugu label before colon, e.g., 'తేదీ', 'ముఖ్యాంశం', 'ప్రారంభం', 'ఉద్దేశం', 'స్థానం', or empty string")
    value: str = Field(description="Natural Telugu sentence with key English proper nouns")
    highlight_phrase: str = Field(description="Exact short phrase inside value to highlight with marker, or empty string")


class TopicSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Telugu-first heading followed by English term, e.g., 'ప్రపంచ సింహాల దినోత్సవం - World Lion Day'")
    illustration_keyword: str = Field(description="Simple 1-2 word English object/icon name for vector illustration search, e.g., 'lion', 'smartphone', 'trophy', 'globe', 'medicine'")
    fallback_emoji: str = Field(description="Single distinct emoji matching ONLY this specific topic")
    bullets: List[BulletLine] = Field(description="3 to 4 crisp exam-oriented bullets/sub-bullets")
    one_liner_key: str = Field(description="Actual short Telugu topic name for Quick Recall box")
    one_liner_value: str = Field(description="Short 3-6 word Telugu/English answer for Quick Recall box")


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


def fetch_clean_illustration(keyword: str, used_urls: set) -> Optional[str]:
    """Fetch a clean SVG/PNG vector illustration (not a photo) from Wikimedia Commons."""
    for search_prefix in (f"filetype:drawing {keyword} icon", f"filetype:drawing {keyword}"):
        try:
            resp = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": search_prefix,
                    "gsrnamespace": 6,
                    "gsrlimit": 5,
                    "prop": "imageinfo",
                    "iiprop": "url",
                    "iiurlwidth": 280,
                    "format": "json",
                },
                headers={"User-Agent": "DailyCurrentAffairsNotesBot/1.0"},
                timeout=10,
            )
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                title = page.get("title", "").lower()
                if any(bad in title for bad in ("logo", "flag", "map", "seal", "coat_of_arms", "diagram")):
                    continue
                info = page.get("imageinfo", [{}])[0]
                thumb = info.get("thumburl") or info.get("url")
                if thumb and thumb not in used_urls and thumb.lower().endswith((".png", ".svg.png")):
                    used_urls.add(thumb)
                    return thumb
        except Exception:
            continue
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
    You are a Telugu competitive-exam student writing neat handwritten current affairs notes in your notebook for TSPSC, APPSC, SSC, and RRB exams.
    Analyze this transcript ("{video_title}") and extract the 5 most important current affairs topics.

    Strict Style Rules:
    1. Write headings with **Telugu FIRST**, followed by the English name: e.g., "అంతర్జాతీయ అవినీతి వ్యతిరేక దినోత్సవం - International Anti-Corruption Day".
    2. Write bullet explanations predominantly in natural, simple Telugu (75% Telugu, 25% English key terms/names).
    3. Use Telugu labels like "తేదీ", "ముఖ్యాంశం", "ప్రారంభం", "ఉద్దేశం", "స్థానం", or "థీమ్".
    4. Pick a short exact phrase inside each bullet (`highlight_phrase`) to highlight with a marker (dates, numbers, ranks, locations).
    5. For EACH of the 5 topics, choose a DIFFERENT, concrete 1-word `illustration_keyword` (e.g., "handcuffs", "smartphone", "whatsapp", "trophy", "hospital") AND a DIFFERENT `fallback_emoji` matching that exact topic. Never repeat the same keyword or emoji across topics.
    6. In `one_liner_key`, put the actual Telugu topic name.
    7. Return ONLY valid JSON matching this exact schema:
    {{
      "topics": [
        {{
          "title": "Telugu Heading - English Name",
          "illustration_keyword": "concrete english object noun",
          "fallback_emoji": "distinct emoji",
          "bullets": [
            {{
              "is_sub_arrow": false,
              "label": "తేదీ",
              "value": "డిసెంబర్ 9న నిర్వహిస్తారు",
              "highlight_phrase": "డిసెంబర్ 9"
            }}
          ],
          "one_liner_key": "అంతర్జాతీయ అవినీతి వ్యతిరేక దినోత్సవం",
          "one_liner_value": "డిసెంబర్ 9"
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
            {"role": "system", "content": "You output authentic Telugu-first competitive exam notebook notes in strict JSON."},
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
    used_urls = set()
    backup_emojis = ["🛡️", "📱", "🏆", "🌍", "📚"]
    used_emojis = set()
    total = len(sheet.topics)

    for idx, topic in enumerate(sheet.topics, start=1):
        bullets_html = ""
        for b_idx, b in enumerate(topic.bullets):
            prefix = '<span class="arrow-mark">→</span>' if b.is_sub_arrow else '<span class="bullet-dot">•</span>'
            label_cls = "label-maroon" if b_idx % 2 == 0 else "label-green"
            label_part = f'<span class="{label_cls}">{html.escape(b.label)} : </span>' if b.label else ""
            val_part = format_highlighted_value(b.value, b.highlight_phrase, idx + b_idx)
            bullets_html += f'<li class="bullet-item">{prefix}{label_part}{val_part}</li>'

        art_url = fetch_clean_illustration(topic.illustration_keyword, used_urls)
        if art_url:
            art_inner = f'<img src="{html.escape(art_url)}" alt="" />'
        else:
            emoji = topic.fallback_emoji if topic.fallback_emoji not in used_emojis else backup_emojis[(idx - 1) % len(backup_emojis)]
            used_emojis.add(emoji)
            art_inner = f'<span class="fallback-emoji">{html.escape(emoji)}</span>'

        divider_svg = ""
        if idx < total:
            divider_svg = """
            <svg class="divider-svg" viewBox="0 0 900 8" preserveAspectRatio="none">
              <path d="M0,4 Q225,1 450,4 T900,4" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
            </svg>
            """

        topics_html += f"""
        <div>
          <div class="topic-block">
            <div class="topic-text">
              <div class="topic-title"><span class="num-hand">{idx}.</span><span>{html.escape(topic.title)}</span></div>
              <ul class="bullet-list">{bullets_html}</ul>
            </div>
            <div class="topic-art">{art_inner}</div>
          </div>
          {divider_svg}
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
