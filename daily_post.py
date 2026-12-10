import html
import os
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional

import requests
from groq import Groq
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, ConfigDict, Field


class NoteBullet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_sub_arrow: bool = Field(description="True for indented '→' sub-points, False for main '•' bullets")
    label: str = Field(description="Short Telugu label before colon, e.g., 'తేదీ', 'ముఖ్యాంశం', 'ప్రారంభం', 'ఉద్దేశం', 'స్థానం', or empty string")
    value: str = Field(description="Detailed exam-ready Telugu + key English term text")
    highlight_phrase: str = Field(description="Exact short phrase inside value to highlight with pastel marker (dates, numbers, ranks, locations), or empty string")


class TopicCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Telugu-first heading + English term, e.g., 'జోజిల్లా స్వరంగ మార్గం (Zojila Tunnel)'")
    sketch_prompt: str = Field(
        description="Detailed English prompt for a hand-drawn colored pencil and watercolor illustration of this exact topic on a pure solid white background, no text"
    )
    bullets: List[NoteBullet] = Field(description="3 to 4 rich, exam-complete bullets including nested '→' sub-points")


class IllustratedSheetPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: List[TopicCard] = Field(description="Exactly 5 complete, exam-rich current affairs topics")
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


def generate_illustrated_notes(transcript_text: str, video_title: str) -> IllustratedSheetPayload:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    model_id = pick_available_groq_model(client)
    print(f"Using Groq model: {model_id}")

    prompt = f"""
    You are a top TSPSC/APPSC educator creating illustrated handwritten current affairs notes (matching @tspsc_decoded's signature style).
    Analyze this transcript ("{video_title}") and extract the 5 most important current affairs topics with complete, exam-ready facts.

    Strict Content & Visual Rules:
    1. Title: Write Telugu heading FIRST, followed by English term in brackets or after a dash (e.g., "జోజిల్లా స్వరంగ మార్గం (Zojila Tunnel)").
    2. Completeness: Every topic MUST have 3 to 4 rich, detailed bullets (including `→` sub-points where helpful) covering who/what/where/when/numbers/ranks so the notes feel thorough and complete.
    3. Highlights: Pick a short exact phrase (`highlight_phrase`) inside each bullet to highlight with pastel marker (e.g., dates, km/crore numbers, ranks, locations, scheme names).
    4. Custom Watercolor Illustration (`sketch_prompt`): For EACH of the 5 topics, write a clear English visual description for a hand-drawn colored pencil and watercolor illustration isolated on a pure solid white background, NO text/words in the image (e.g., "hand drawn watercolor and colored pencil sketch of a mountain tunnel highway through snowy peaks, isolated on pure white background, no text").
    5. Return ONLY valid JSON matching this exact schema:
    {{
      "topics": [
        {{
          "title": "Telugu Heading (English Term)",
          "sketch_prompt": "hand drawn watercolor sketch of ..., isolated on pure white background, no text",
          "bullets": [
            {{
              "is_sub_arrow": false,
              "label": "తేదీ",
              "value": "డిసెంబర్ 9, 2026 న నిర్వహించారు",
              "highlight_phrase": "డిసెంబర్ 9, 2026"
            }}
          ]
        }}
      ],
      "instagram_caption": "Engaging Telugu + English Instagram caption with hashtags"
    }}

    Transcript:
    {transcript_text[:11000]}
    """

    kwargs = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You output complete, exam-rich Telugu + English illustrated notebook notes in strict JSON."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 5000,
        "temperature": 0.3,
    }
    if "gpt-oss" in model_id or "qwen3" in model_id:
        kwargs["reasoning_effort"] = "low"

    response = client.chat.completions.create(**kwargs)
    return IllustratedSheetPayload.model_validate_json(response.choices[0].message.content)


def generate_topic_sketch(sketch_prompt: str, idx: int, out_dir: Path) -> Optional[str]:
    """Generate a custom watercolor/colored-pencil sketch on pure white background and save locally."""
    full_prompt = f"{sketch_prompt}, hand drawn colored pencil and watercolor notebook illustration, isolated on pure solid white background, clean edges, no text, no letters, no watermark"
    encoded = urllib.parse.quote(full_prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=400&height=360&seed={100 + idx * 17}&nologo=true"

    img_path = out_dir / f"sketch_{idx}.jpg"
    try:
        resp = requests.get(url, timeout=45)
        if resp.status_code == 200 and len(resp.content) > 2000:
            img_path.write_bytes(resp.content)
            return img_path.resolve().as_uri()
    except Exception as e:
        print(f"Sketch generation warning for topic {idx}: {e}")
    return None


def format_pastel_highlight(value: str, highlight: str, color_idx: int) -> str:
    escaped_val = html.escape(value)
    if not highlight:
        return escaped_val
    escaped_hl = html.escape(highlight)
    if escaped_hl not in escaped_val:
        return escaped_val
    hl_cls = ["hl-yellow", "hl-pink", "hl-blue", "hl-green"][color_idx % 4]
    return escaped_val.replace(escaped_hl, f'<span class="{hl_cls}">{escaped_hl}</span>', 1)


def render_sheet(sheet: IllustratedSheetPayload, page_handle: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    template_str = Path("template.html").read_text(encoding="utf-8")

    ist = timezone(timedelta(hours=5, minutes=30))
    date_str = datetime.now(ist).strftime("%d %b %Y").upper()

    title_colors = ["title-blue", "title-purple", "title-green", "title-orange", "title-maroon"]
    divider_colors = ["#10b981", "#f43f5e", "#f59e0b", "#6366f1", "#14b8a6"]

    topics_html = ""
    total = len(sheet.topics)

    for idx, topic in enumerate(sheet.topics, start=1):
        t_color = title_colors[(idx - 1) % len(title_colors)]
        d_color = divider_colors[(idx - 1) % len(divider_colors)]

        bullets_html = ""
        for b_idx, b in enumerate(topic.bullets):
            val_part = format_pastel_highlight(b.value, b.highlight_phrase, idx + b_idx)
            label_part = f'<span class="label-bold">{html.escape(b.label)} : </span>' if b.label else ""
            if b.is_sub_arrow:
                bullets_html += f'<li class="sub-item"><span class="arrow-mark">→</span>{label_part}{val_part}</li>'
            else:
                bullets_html += f'<li class="bullet-item"><span class="dot-mark">•</span>{label_part}{val_part}</li>'

        sketch_uri = generate_topic_sketch(topic.sketch_prompt, idx, out_dir)
        sketch_html = f'<div class="topic-sketch"><img src="{sketch_uri}" alt="" /></div>' if sketch_uri else ""

        divider_svg = ""
        if idx < total:
            divider_svg = f"""
            <svg class="wavy-divider" viewBox="0 0 900 10" preserveAspectRatio="none">
              <path d="M0,5 Q15,0 30,5 T60,5 T90,5 T120,5 T150,5 T180,5 T210,5 T240,5 T270,5 T300,5 T330,5 T360,5 T390,5 T420,5 T450,5 T480,5 T510,5 T540,5 T570,5 T600,5 T630,5 T660,5 T690,5 T720,5 T750,5 T780,5 T810,5 T840,5 T870,5 T900,5" fill="none" stroke="{d_color}" stroke-width="2.2" stroke-linecap="round"/>
            </svg>
            """

        topics_html += f"""
        <div class="topic-wrapper">
          <div class="topic-row">
            <div class="topic-content">
              <div class="topic-header">
                <span class="num-circle">{idx}</span>
                <div class="topic-title {t_color}">{html.escape(topic.title)}</div>
              </div>
              <ul class="bullet-list">{bullets_html}</ul>
            </div>
            {sketch_html}
          </div>
          {divider_svg}
        </div>
        """

    filled_html = (
        template_str.replace("{{DATE_STR}}", date_str)
        .replace("{{TOPICS_HTML}}", topics_html)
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
    sheet = generate_illustrated_notes(transcript, title)
    png_path = render_sheet(sheet, page_handle, Path("output"))
    send_to_telegram(png_path, sheet.instagram_caption)
    print("Done! Illustrated study sheet delivered to Telegram.")


if __name__ == "__main__":
    main()
