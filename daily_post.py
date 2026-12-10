import html
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List

import requests
from groq import Groq
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, ConfigDict, Field


class CurrentAffairPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = Field(
        description="Short Telugu category tag, e.g., జాతీయం, అంతర్జాతీయం, సైన్స్ & టెక్, క్రీడలు, అవార్డులు"
    )
    headline: str = Field(description="Crisp 1-line Telugu headline of the news")
    explanation: str = Field(
        description="2-3 short, exam-focused sentences in natural, easy-to-read Telugu"
    )


class DailyNotesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    points: List[CurrentAffairPoint] = Field(
        description="Exactly 6 most important exam-relevant current affairs points"
    )
    instagram_caption: str = Field(
        description="Engaging Telugu + English Instagram caption with relevant hashtags"
    )


def get_latest_video_id(channel_id: str) -> tuple[str, str]:
    """Find the most recent 'Current Affairs' video from the channel's RSS feed."""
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
            video_id = entry.find("yt:videoId", ns).text
            return video_id, title

    for entry in entries:
        link = entry.find("atom:link", ns).attrib.get("href", "")
        if "/shorts/" not in link:
            return entry.find("yt:videoId", ns).text, entry.find("atom:title", ns).text

    return entries[0].find("yt:videoId", ns).text, entries[0].find("atom:title", ns).text


def fetch_transcript_text(video_id: str) -> str:
    """Fetch transcript via Supadata API to bypass GitHub Actions datacenter IP blocks."""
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
    """Inspect active models on your Groq account and pick the best supported chat model."""
    available = [m.id for m in client.models.list().data]
    print(f"Available Groq models on account: {available}")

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

    # Fallback: pick any non-whisper, non-guard model enabled on the account
    for model_id in available:
        if not any(skip in model_id.lower() for skip in ("whisper", "guard", "tts", "orpheus")):
            return model_id

    raise RuntimeError(f"No suitable text generation model found in: {available}")


def generate_telugu_notes(transcript_text: str, video_title: str) -> DailyNotesPayload:
    """Use Groq API to summarize and translate transcript into structured Telugu study notes."""
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    model_id = pick_available_groq_model(client)
    print(f"Using Groq model: {model_id}")

    prompt = f"""
    You are an expert competitive-exam current affairs educator for Telangana & Andhra Pradesh (TSPSC, APPSC, SSC, RRB).
    Analyze the following YouTube video transcript ("{video_title}") and extract the 6 most important current affairs points.

    Rules:
    1. Write everything in clear, natural, grammatically accurate Telugu (avoid awkward literal machine translations).
    2. Keep each explanation concise (35–50 words) so it fits cleanly inside a handwritten-style study card.
    3. Include key dates, names, awards, schemes, or places accurately.
    4. Return ONLY valid JSON matching this exact structure:
    {{
      "points": [
        {{
          "category": "జాతీయం",
          "headline": "1-line Telugu headline",
          "explanation": "2-3 short exam-focused sentences in Telugu"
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
            {
                "role": "system",
                "content": "You output accurate, exam-ready Telugu current affairs study notes in strict JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 4096,
        "temperature": 0.3,
    }

    # Keep reasoning minimal on reasoning models so output tokens aren't exhausted
    if "gpt-oss" in model_id or "qwen3" in model_id:
        kwargs["reasoning_effort"] = "low"

    response = client.chat.completions.create(**kwargs)
    return DailyNotesPayload.model_validate_json(response.choices[0].message.content)


def render_slides(notes: DailyNotesPayload, page_handle: str, out_dir: Path) -> List[Path]:
    """Render 3 points per slide into 1080x1350 PNG images using Playwright."""
    out_dir.mkdir(parents=True, exist_ok=True)
    template_str = Path("template.html").read_text(encoding="utf-8")

    ist = timezone(timedelta(hours=5, minutes=30))
    date_str = datetime.now(ist).strftime("%d %b %Y")

    chunks = [notes.points[i : i + 3] for i in range(0, len(notes.points), 3)]
    total_slides = len(chunks)
    rendered_paths: List[Path] = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1080, "height": 1350}, device_scale_factor=2)

        for idx, chunk in enumerate(chunks, start=1):
            cards_html = ""
            for pt in chunk:
                cards_html += f"""
                <div class="note-card">
                  <div class="tag">#{html.escape(pt.category)}</div>
                  <div class="headline">✦ {html.escape(pt.headline)}</div>
                  <div class="details">{html.escape(pt.explanation)}</div>
                </div>
                """

            filled_html = (
                template_str.replace("{{DATE_STR}}", date_str)
                .replace("{{SLIDE_NUM}}", str(idx))
                .replace("{{TOTAL_SLIDES}}", str(total_slides))
                .replace("{{CARDS_HTML}}", cards_html)
                .replace("{{PAGE_HANDLE}}", html.escape(page_handle))
            )

            temp_html = out_dir / f"slide_{idx}.html"
            temp_html.write_text(filled_html, encoding="utf-8")

            page.goto(temp_html.resolve().as_uri(), wait_until="networkidle")
            png_path = out_dir / f"current_affairs_slide_{idx}.png"
            page.screenshot(path=str(png_path))
            rendered_paths.append(png_path)

        browser.close()

    return rendered_paths


def send_to_telegram(image_paths: List[Path], caption: str) -> None:
    """Send rendered PNG slides and Instagram caption to Telegram."""
    bot_token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    base_url = f"https://api.telegram.org/bot{bot_token}"

    for img in image_paths:
        with open(img, "rb") as f:
            resp = requests.post(
                f"{base_url}/sendDocument",
                data={"chat_id": chat_id, "caption": img.name},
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
    page_handle = os.environ.get("INSTAGRAM_HANDLE", "@daily_current_affairs")

    video_id, title = get_latest_video_id(channel_id)
    print(f"Processing latest video: {title} ({video_id})")

    transcript = fetch_transcript_text(video_id)
    notes = generate_telugu_notes(transcript, title)
    slides = render_slides(notes, page_handle, Path("output"))
    send_to_telegram(slides, notes.instagram_caption)
    print("Done! Slides delivered to Telegram.")


if __name__ == "__main__":
    main()
