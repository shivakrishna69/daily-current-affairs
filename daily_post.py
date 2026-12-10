import html
import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List

import requests
from groq import Groq
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi


class CurrentAffairPoint(BaseModel):
    category: str = Field(description="Short Telugu category tag, e.g., జాతీయం, అంతర్జాతీయం, సైన్స్ & టెక్, క్రీడలు, అవార్డులు")
    headline: str = Field(description="Crisp 1-line Telugu headline of the news")
    explanation: str = Field(description="2-3 short, exam-focused sentences in natural, easy-to-read Telugu")


class DailyNotesPayload(BaseModel):
    points: List[CurrentAffairPoint] = Field(description="Exactly 6 most important exam-relevant current affairs points")
    instagram_caption: str = Field(description="Engaging Telugu + English Instagram caption with relevant hashtags")


def get_latest_video_id(channel_id: str) -> tuple[str, str]:
    rss_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    resp = requests.get(rss_url, timeout=20)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "yt": "http://www.youtube.com/xml/schemas/2015",
    }
    entry = root.find("atom:entry", ns)
    if entry is None:
        raise RuntimeError("No videos found in channel RSS feed.")

    video_id = entry.find("yt:videoId", ns).text
    title = entry.find("atom:title", ns).text
    return video_id, title


def fetch_transcript_text(video_id: str) -> str:
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.list(video_id)

    try:
        transcript = transcript_list.find_transcript(["te", "en", "hi", "en-IN"])
    except Exception:
        transcript = next(iter(transcript_list))

    fetched = transcript.fetch()
    return " ".join(snippet.text for snippet in fetched)


def generate_telugu_notes(transcript_text: str, video_title: str) -> DailyNotesPayload:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    prompt = f"""
    You are an expert competitive-exam current affairs educator for Telangana & Andhra Pradesh (TSPSC, APPSC, SSC, RRB).
    Analyze the following YouTube video transcript ("{video_title}") and extract the 6 most important current affairs points.

    Rules:
    1. Write everything in clear, natural, grammatically accurate Telugu (avoid awkward literal machine translations).
    2. Keep each explanation concise (35–50 words) so it fits cleanly inside a handwritten-style study card.
    3. Include key dates, names, awards, schemes, or places accurately.

    Transcript:
    {transcript_text[:35000]}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "You output accurate, exam-ready Telugu current affairs study notes in strict JSON."},
            {"role": "user", "content": prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "daily_notes",
                "strict": True,
                "schema": DailyNotesPayload.model_json_schema(),
            },
        },
        temperature=0.3,
    )
    return DailyNotesPayload.model_validate_json(response.choices[0].message.content)


def render_slides(notes: DailyNotesPayload, page_handle: str, out_dir: Path) -> List[Path]:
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

