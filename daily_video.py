import html
import os
import subprocess
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional

import edge_tts
import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from groq import Groq
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, ConfigDict, Field


class VideoBullet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(description="Short Telugu label before colon, e.g., 'తేదీ', 'ముఖ్యాంశం', 'ప్రారంభం', 'ఉద్దేశం'")
    value: str = Field(description="Concise Telugu + English exam point for the slide")
    highlight_phrase: str = Field(description="Exact short phrase inside value to highlight, or empty string")


class VideoTopic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Telugu-first heading + English term, e.g., 'జోజిల్లా స్వరంగ మార్గం (Zojila Tunnel)'")
    sketch_prompt: str = Field(description="English visual description for a hand-drawn watercolor sketch on pure white background, no text")
    bullets: List[VideoBullet] = Field(description="3 to 4 crisp bullet points displayed on screen")
    telugu_narration: str = Field(
        description="Natural, conversational Telugu teacher narration (4-5 sentences, ~25 seconds) reading the headline and explaining all key exam facts clearly"
    )


class DailyVideoScript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intro_narration: str = Field(description="Energetic 2-sentence Telugu welcome introducing today's top 5 current affairs for TSPSC, APPSC, SSC & RRB exams")
    topics: List[VideoTopic] = Field(description="Exactly 5 hot current affairs topics")
    outro_narration: str = Field(description="Short 2-sentence Telugu closing asking viewers to like, share, and subscribe for daily exam notes")
    youtube_title: str = Field(description="Catchy Telugu + English YouTube title under 90 chars, e.g., '10 Dec 2026 Daily Current Affairs in Telugu | TSPSC, APPSC, SSC, RRB'")
    youtube_description: str = Field(description="SEO-friendly Telugu + English YouTube description summarizing the 5 topics")
    youtube_tags: List[str] = Field(description="10 to 15 relevant Telugu & English exam tags")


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
    for entry in entries:
        title = entry.find("atom:title", ns).text or ""
        link = entry.find("atom:link", ns).attrib.get("href", "")
        if "current affairs" in title.lower() and "/shorts/" not in link:
            return entry.find("yt:videoId", ns).text, title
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
    return resp.json()["content"]


def pick_available_groq_model(client: Groq) -> str:
    available = [m.id for m in client.models.list().data]
    for model_id in (
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ):
        if model_id in available:
            return model_id
    return available[0]


def generate_video_script(transcript_text: str, source_title: str, date_str: str) -> DailyVideoScript:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    model_id = pick_available_groq_model(client)

    prompt = f"""
    You are a popular male Telugu competitive-exam educator (TSPSC, APPSC, SSC, RRB) recording a daily YouTube current affairs explainer video for {date_str}.
    Analyze this transcript ("{source_title}") and select the 5 HOTTEST exam-relevant current affairs topics.

    Rules:
    1. Write `telugu_narration` in warm, clear, natural spoken Telugu (like a teacher explaining to students). Avoid symbols like '*', '#', or '→' in `telugu_narration` so the text-to-speech engine reads it smoothly. Spell out numbers clearly in Telugu or standard digits.
    2. Keep `bullets` crisp (3-4 per slide) with Telugu labels ('తేదీ', 'ముఖ్యాంశం', 'ప్రారంభం', 'ఉద్దేశం') and exact `highlight_phrase` values.
    3. Write a concrete English `sketch_prompt` for each topic's watercolor illustration on a pure white background, no text.
    4. Return ONLY valid JSON matching this schema:
    {{
      "intro_narration": "Telugu welcome...",
      "topics": [
        {{
          "title": "Telugu Heading (English Term)",
          "sketch_prompt": "hand drawn watercolor sketch of ..., pure white background, no text",
          "bullets": [
            {{"label": "తేదీ", "value": "...", "highlight_phrase": "..."}}
          ],
          "telugu_narration": "Spoken Telugu explanation..."
        }}
      ],
      "outro_narration": "Telugu closing...",
      "youtube_title": "{date_str} Daily Current Affairs in Telugu | TSPSC, APPSC, SSC, RRB",
      "youtube_description": "Summary...",
      "youtube_tags": ["Telugu Current Affairs", "TSPSC", "APPSC"]
    }}

    Transcript:
    {transcript_text[:11000]}
    """

    kwargs = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You generate structured Telugu educational video scripts and slide data in strict JSON."},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": 5500,
        "temperature": 0.35,
    }
    if "gpt-oss" in model_id or "qwen3" in model_id:
        kwargs["reasoning_effort"] = "low"

    resp = client.chat.completions.create(**kwargs)
    return DailyVideoScript.model_validate_json(resp.choices[0].message.content)


def synthesize_male_telugu_tts(text: str, out_mp3: Path) -> float:
    """Generate natural Male Telugu voiceover using Microsoft Edge Neural voice te-IN-MohanNeural."""
    communicate = edge_tts.Communicate(text, voice="te-IN-MohanNeural", rate="+5%")
    communicate.save_sync(str(out_mp3))

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(out_mp3),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())


def download_sketch(sketch_prompt: str, idx: int, work_dir: Path) -> Optional[str]:
    full_prompt = f"{sketch_prompt}, hand drawn colored pencil and watercolor notebook illustration, isolated on pure solid white background, no text, no letters"
    url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(full_prompt)}?width=480&height=480&seed={200 + idx * 13}&nologo=true"
    img_path = work_dir / f"v_sketch_{idx}.jpg"
    try:
        r = requests.get(url, timeout=45)
        if r.status_code == 200 and len(r.content) > 2000:
            img_path.write_bytes(r.content)
            return img_path.resolve().as_uri()
    except Exception:
        pass
    return None


def render_slide_png(
    template_str: str,
    date_str: str,
    slide_tag: str,
    num_str: str,
    title: str,
    bullets: List[VideoBullet],
    sketch_uri: Optional[str],
    page_handle: str,
    out_png: Path,
    browser_page,
) -> None:
    bullets_html = ""
    hl_classes = ["hl-yellow", "hl-pink", "hl-blue"]
    for idx, b in enumerate(bullets):
        val = html.escape(b.value)
        if b.highlight_phrase and html.escape(b.highlight_phrase) in val:
            hl = html.escape(b.highlight_phrase)
            val = val.replace(hl, f'<span class="{hl_classes[idx % 3]}">{hl}</span>', 1)
        label_part = f'<span class="label-bold">{html.escape(b.label)} : </span>' if b.label else ""
        bullets_html += f'<li class="bullet-item"><span class="dot-mark">•</span>{label_part}{val}</li>'

    sketch_html = f'<img src="{sketch_uri}" alt="" />' if sketch_uri else ""

    filled = (
        template_str.replace("{{DATE_STR}}", date_str)
        .replace("{{SLIDE_TAG}}", html.escape(slide_tag))
        .replace("{{NUM_STR}}", html.escape(num_str))
        .replace("{{TOPIC_TITLE}}", html.escape(title))
        .replace("{{BULLETS_HTML}}", bullets_html)
        .replace("{{SKETCH_HTML}}", sketch_html)
        .replace("{{PAGE_HANDLE}}", html.escape(page_handle))
    )

    html_file = out_png.with_suffix(".html")
    html_file.write_text(filled, encoding="utf-8")
    browser_page.goto(html_file.resolve().as_uri(), wait_until="networkidle")
    browser_page.screenshot(path=str(out_png))


def build_segment_clip(png_path: Path, mp3_path: Path, duration: float, out_mp4: Path) -> None:
    """Create a 1920x1080 H.264 clip with gentle zoom motion matched to audio duration."""
    total_dur = duration + 0.4
    fps = 30
    frames = int(total_dur * fps)
    vf = (
        f"scale=2040:1148,"
        f"zoompan=z='min(zoom+0.0004,1.06)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1920x1080:fps={fps},"
        f"format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-i", str(png_path),
            "-i", str(mp3_path),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{total_dur:.2f}",
            str(out_mp4),
        ],
        check=True,
    )


def format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def upload_to_youtube(video_path: Path, title: str, description: str, tags: List[str]) -> str:
    """Auto-upload MP4 to YouTube using OAuth2 Refresh Token."""
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_UPLOAD_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YT_UPLOAD_CLIENT_ID"],
        client_secret=os.environ["YT_UPLOAD_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    creds.refresh(Request())

    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:98],
            "description": description,
            "tags": tags[:15],
            "categoryId": "27",  # 27 = Education
            "defaultLanguage": "te",
            "defaultAudioLanguage": "te",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()

    video_id = response["id"]
    return f"https://www.youtube.com/watch?v={video_id}"


def main():
    channel_id = os.environ["YOUTUBE_CHANNEL_ID"]
    page_handle = os.environ.get("INSTAGRAM_HANDLE", "@tspsc_decoded")
    work_dir = Path("video_output")
    work_dir.mkdir(parents=True, exist_ok=True)

    ist = timezone(timedelta(hours=5, minutes=30))
    date_str = datetime.now(ist).strftime("%d %b %Y").upper()

    source_vid, source_title = get_latest_video_id(channel_id)
    print(f"Generating explainer video from: {source_title} ({source_vid})")

    transcript = fetch_transcript_text(source_vid)
    script = generate_video_script(transcript, source_title, date_str)

    template_str = Path("video_slide_template.html").read_text(encoding="utf-8")
    segment_clips: List[Path] = []
    chapters: List[str] = ["00:00 పరిచయం (Introduction)"]
    elapsed = 0.0

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)

        # 1. Intro Slide
        intro_mp3 = work_dir / "seg_0_intro.mp3"
        intro_png = work_dir / "seg_0_intro.png"
        intro_mp4 = work_dir / "seg_0_intro.mp4"
        intro_dur = synthesize_male_telugu_tts(script.intro_narration, intro_mp3)
        intro_bullets = [
            VideoBullet(label=f"Topic {i}", value=t.title, highlight_phrase="")
            for i, t in enumerate(script.topics, start=1)
        ]
        render_slide_png(
            template_str, date_str, "Overview", "★",
            f"{date_str} – టాప్ 5 కరెంట్ అఫైర్స్", intro_bullets, None, page_handle, intro_png, page
        )
        build_segment_clip(intro_png, intro_mp3, intro_dur, intro_mp4)
        segment_clips.append(intro_mp4)
        elapsed += intro_dur + 0.4

        # 2. Five Hot Topic Explainer Slides
        for idx, topic in enumerate(script.topics, start=1):
            chapters.append(f"{format_timestamp(elapsed)} {topic.title}")
            t_mp3 = work_dir / f"seg_{idx}.mp3"
            t_png = work_dir / f"seg_{idx}.png"
            t_mp4 = work_dir / f"seg_{idx}.mp4"

            dur = synthesize_male_telugu_tts(topic.telugu_narration, t_mp3)
            sketch_uri = download_sketch(topic.sketch_prompt, idx, work_dir)
            render_slide_png(
                template_str, date_str, f"{idx} / {len(script.topics)}", str(idx),
                topic.title, topic.bullets, sketch_uri, page_handle, t_png, page
            )
            build_segment_clip(t_png, t_mp3, dur, t_mp4)
            segment_clips.append(t_mp4)
            elapsed += dur + 0.4

        # 3. Outro Slide
        outro_mp3 = work_dir / "seg_outro.mp3"
        outro_png = work_dir / "seg_outro.png"
        outro_mp4 = work_dir / "seg_outro.mp4"
        outro_dur = synthesize_male_telugu_tts(script.outro_narration, outro_mp3)
        outro_bullets = [
            VideoBullet(label="Daily PDF & Notes", value="Telegram & Instagram లో డైలీ నోట్స్ పొందండి", highlight_phrase="డైలీ నోట్స్"),
            VideoBullet(label="Exams Covered", value="TSPSC Group-1, 2, 3, 4 • APPSC • SSC • RRB", highlight_phrase="TSPSC"),
        ]
        render_slide_png(
            template_str, date_str, "Summary", "✓",
            "ధన్యవాదాలు! ప్రతిరోజూ కరెంట్ అఫైర్స్ కోసం Subscribe చేయండి", outro_bullets, None, page_handle, outro_png, page
        )
        build_segment_clip(outro_png, outro_mp3, outro_dur, outro_mp4)
        segment_clips.append(outro_mp4)

        browser.close()

    # Concatenate all clips into final MP4
    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{c.resolve()}'" for c in segment_clips), encoding="utf-8")
    final_mp4 = work_dir / "daily_current_affairs_explainer.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(final_mp4)],
        check=True,
    )

    full_description = (
        f"{script.youtube_description}\n\n"
        f"📌 Chapters:\n" + "\n".join(chapters) + "\n\n"
        f"#TeluguCurrentAffairs #TSPSC #APPSC #DailyCurrentAffairs"
    )

    youtube_url = upload_to_youtube(final_mp4, script.youtube_title, full_description, script.youtube_tags)
    print(f"Uploaded to YouTube: {youtube_url}")

    # Notify Telegram with the published YouTube link
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if bot_token and chat_id:
        requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            data={"chat_id": chat_id, "text": f"🎬 Daily Telugu Explainer Video Published!\n\n{script.youtube_title}\n{youtube_url}"},
            timeout=20,
        )


if __name__ == "__main__":
    main()
