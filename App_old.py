"""
============================================================
 RAM'S NEXON AI  —  v2  (Live Web + Image + Video)
============================================================

A local-first AI assistant built on Ollama / phi3:mini.

What v2 adds on top of v1:

  1. LIVE WEB INTELLIGENCE
     phi3:mini's weights stop at 2023. This module searches the
     live web (DuckDuckGo + Wikipedia), extracts page text, and
     injects it into the prompt with numbered [n] citations, so
     the model can answer about 2026 and beyond.

  2. REAL IMAGE GENERATION
     Text-to-image through Pollinations.ai (Flux). No API key.
     Falls back to a locally drawn card if the network is down.

  3. CINEMATIC VIDEO GENERATION
     Generates several scene images for a topic, then renders a
     real .mp4 with Ken Burns zoom/pan, crossfades and captions.

  4. SPEED
     Model warm-up, keep_alive, tuned num_predict / num_ctx,
     cached web searches and parallel media downloads.

Everything is keyless and free.
============================================================
"""

import streamlit as st
from ollama import chat as ollama_chat

import sqlite3
import sys
import types
import uuid
import json
import re
import os
import html as html_lib
import math
import random
import textwrap
import wave
import time
import subprocess
import urllib.parse
from datetime import datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import requests
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# ---- Optional dependencies -------------------------------------------------
# The app degrades gracefully when any of these are missing, so a partial
# install still runs instead of crashing on import.

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except Exception:
    HAS_PYMUPDF = False

try:
    from docx import Document
    HAS_DOCX = True
except Exception:
    HAS_DOCX = False

try:
    from pptx import Presentation
    HAS_PPTX = True
except Exception:
    HAS_PPTX = False

try:
    import pyttsx3
    HAS_TTS = True
except Exception:
    HAS_TTS = False

try:
    from streamlit_mic_recorder import speech_to_text
    HAS_MIC = True
except Exception:
    HAS_MIC = False

try:
    import imageio.v2 as imageio
    HAS_IMAGEIO = True
except Exception:
    try:
        import imageio
        HAS_IMAGEIO = True
    except Exception:
        HAS_IMAGEIO = False

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False

# Google Gemini — the primary engine in v3. Provides text, live Google
# Search grounding, image generation, speech synthesis and transcription
# all behind a single API key.
try:
    from google import genai
    from google.genai import types as genai_types
    HAS_GEMINI = True
except Exception:
    HAS_GEMINI = False

# Microphone capture. mic_recorder returns raw audio bytes, which we send
# to Gemini for accurate transcription. speech_to_text is the weaker
# browser-based fallback.
try:
    from streamlit_mic_recorder import mic_recorder
    HAS_MIC_BYTES = True
except Exception:
    HAS_MIC_BYTES = False


# ============================================================
# CONFIGURATION
# ============================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_NAME = os.path.join(APP_DIR, "chat_history.db")
MEDIA_DIR = os.path.join(APP_DIR, "generated_media")
os.makedirs(MEDIA_DIR, exist_ok=True)

DEFAULT_MODEL = "phi3:mini"

# Conversation-memory settings
MAX_RECENT_MESSAGES = 12
MAX_MEMORY_CHARS = 6000

# TF-IDF settings
MAX_DOCUMENT_CHUNKS = 10

# Fact-checking confidence threshold
FACT_CHECK_CONFIDENCE = 0.65

# ---- Live web settings -----------------------------------------------------
WEB_SEARCH_RESULTS = 6          # how many search hits to collect
WEB_DEEP_READ_PAGES = 2         # how many pages to fully read
WEB_SNIPPET_CHARS = 700         # chars kept per search snippet
WEB_PAGE_CHARS = 2600           # chars kept per deep-read page
WEB_CONTEXT_BUDGET = 9000       # total chars of web context in the prompt
WEB_TIMEOUT = 12                # seconds per search request
WEB_PAGE_TIMEOUT = 9            # seconds per page fetch
WEB_CACHE_TTL = 600             # cache searches for 10 minutes

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# ---- Image generation settings ---------------------------------------------
IMAGE_ENDPOINT = "https://image.pollinations.ai/prompt/"
IMAGE_MODEL = "flux"
IMAGE_TIMEOUT = 110
IMAGE_SIZES = {
    "Landscape (1024x576)": (1024, 576),
    "Square (1024x1024)": (1024, 1024),
    "Portrait (768x1024)": (768, 1024),
    "Wide banner (1280x512)": (1280, 512),
    "Full HD (1920x1080)": (1920, 1080),
    "2K wide (2560x1440)": (2560, 1440),
    "4K (3840x2160)": (3840, 2160),
    "4K square (2880x2880)": (2880, 2880),
}

# ---- 4K quality pipeline -----------------------------------------------
#
# Generators are happiest around 1–1.5 megapixels; push the native request
# much past that and detail actually gets *worse* — flux starts duplicating
# faces and mangling text. So high-resolution output is produced in two
# steps: render at the model's sweet spot, then enlarge locally with
# Lanczos resampling and a light unsharp mask.
#
# That is a real quality gain, not a stretch: Lanczos reconstructs edges
# from surrounding pixels rather than repeating them, and it costs nothing
# and needs no API access. It cannot invent detail that was never rendered
# — for that you need a paid upscaler model — but it does turn a soft 1MP
# render into a clean, sharp 4K file that prints and fills a monitor.
UPSCALE_TARGETS = {
    "Off (native size)": None,
    "Full HD — 1920x1080": (1920, 1080),
    "2K — 2560x1440": (2560, 1440),
    "4K — 3840x2160": (3840, 2160),
    "8K — 7680x4320": (7680, 4320),
}

# The largest area worth asking a generator for directly. Anything above
# this is rendered smaller and upscaled instead.
NATIVE_RENDER_MAX_PIXELS = 1_600_000

# Sharpening applied after enlargement. Enough to restore the crispness
# Lanczos smooths away, gentle enough not to ring around high-contrast
# edges — overshoot here looks worse than no sharpening at all.
UPSCALE_SHARPEN_RADIUS = 1.6
UPSCALE_SHARPEN_PERCENT = 105
UPSCALE_SHARPEN_THRESHOLD = 3
IMAGE_STYLES = {
    "None": "",
    "Photorealistic": "ultra realistic photograph, 50mm lens, natural lighting, sharp focus, high detail",
    "Cinematic": "cinematic still, dramatic lighting, anamorphic lens, film grain, shallow depth of field",
    "3D render": "octane render, 3d illustration, soft studio lighting, subsurface scattering, high detail",
    "Digital art": "digital painting, vibrant colours, intricate detail, trending on artstation",
    "Infographic": "clean flat vector infographic, labelled diagram, minimal, white background, crisp lines",
    "Anime": "anime key visual, cel shaded, vivid colours, detailed background",
    "Blueprint": "technical blueprint schematic, thin white lines on deep blue, annotated, orthographic",
}

# ---- Video generation settings ---------------------------------------------
VIDEO_FPS = 24
VIDEO_SECONDS_PER_SCENE = 3.0
VIDEO_CROSSFADE_SECONDS = 0.6
VIDEO_SIZE = (1280, 720)
VIDEO_MAX_SCENES = 6

# ---- Speed presets ---------------------------------------------------------
SPEED_PRESETS = {
    "Turbo": {
        "num_predict": 320,
        "num_ctx": 2048,
        "temperature": 0.5,
        "top_p": 0.9,
        "label": "Shortest answers, fastest replies.",
    },
    "Balanced": {
        "num_predict": 900,
        "num_ctx": 4096,
        "temperature": 0.7,
        "top_p": 0.92,
        "label": "Good detail at a comfortable speed.",
    },
    "Deep": {
        "num_predict": 2048,
        "num_ctx": 8192,
        "temperature": 0.8,
        "top_p": 0.95,
        "label": "Longest, most thorough answers.",
    },
}

KEEP_ALIVE = "30m"   # keep the model resident in RAM between messages


# ============================================================
# GEMINI CONFIGURATION
# ============================================================
# The API key is read from a local .env file so it never lives in
# source control or in this file. Create .env next to App.py:
#
#     GEMINI_API_KEY=your_key_here
#
# Get a free key at https://aistudio.google.com/apikey
# ============================================================

ENV_PATH = os.path.join(APP_DIR, ".env")


def load_env_file(path=ENV_PATH):
    """
    Minimal .env reader.

    Deliberately dependency-free: python-dotenv is nice but one more
    thing to install, and the format we need is just KEY=VALUE. Values
    already present in the real environment always win.
    """
    values = {}

    if not os.path.exists(path):
        return values

    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()

                if not line or line.startswith("#") or "=" not in line:
                    continue

                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")

                if key:
                    values[key] = value

    except Exception:
        return values

    return values


ENV_VALUES = load_env_file()


def get_secret(name, default=""):
    """Look for a secret in the real environment, then .env, then Streamlit."""
    if os.environ.get(name):
        return os.environ[name].strip()

    if ENV_VALUES.get(name):
        return ENV_VALUES[name].strip()

    # st.secrets raises if no secrets.toml exists, so guard it.
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass

    return default


GEMINI_API_KEY = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")


def save_env_key(value, name="GEMINI_API_KEY", path=ENV_PATH):
    """
    Write the key into .env so it is entered once and never again.

    The file lives next to App.py and is listed in .gitignore. The key is
    never printed back to the screen — the UI only ever shows a masked
    fingerprint of it.
    """
    value = (value or "").strip()
    if not value:
        return False, "No key given."

    lines = []
    replaced = False

    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip().startswith(f"{name}="):
                        lines.append(f"{name}={value}\n")
                        replaced = True
                    else:
                        lines.append(line if line.endswith("\n") else line + "\n")
        except Exception as exception:
            return False, str(exception)[:120]

    if not replaced:
        lines.append(f"{name}={value}\n")

    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
    except Exception as exception:
        return False, str(exception)[:120]

    # Make it live immediately, without waiting for a restart.
    os.environ[name] = value
    return True, path


def key_fingerprint(value):
    """A safe way to show which key is loaded without revealing it."""
    if not value:
        return "none"
    if len(value) <= 8:
        return "•" * len(value)
    return f"{value[:4]}…{value[-4:]} ({len(value)} chars)"

# Candidate model names, best first. The app checks which of these your
# account actually exposes (see discover_gemini_models) and uses the first
# match, so a Google rename degrades to the next option instead of a 404.
GEMINI_TEXT_CANDIDATES = [
    "gemini-3-pro",
    "gemini-3-flash",
    "gemini-3.6-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-3.6-flash-lite",
    "gemini-1.5-flash",
]

GEMINI_IMAGE_CANDIDATES = [
    "gemini-3-pro-image",
    "gemini-2.5-flash-image",
    "gemini-2.5-flash-image-preview",
    "imagen-4.0-generate-001",
    "imagen-3.0-generate-002",
    "gemini-2.0-flash-preview-image-generation",
]

GEMINI_TTS_CANDIDATES = [
    "gemini-2.5-flash-tts",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-tts",
    "gemini-2.5-pro-preview-tts",
]

# Veo — real text-to-video. This is a genuine video model, not a slideshow:
# it renders motion, and Veo 3 generates its own audio track.
#
# Two things to know before relying on it. Veo is billed per second of
# output, so it is NOT part of the free tier — an unbilled key answers with
# a permission error, which is why every call site falls back to the local
# slideshow renderer instead of failing outright. And the maximum resolution
# the API accepts is 1080p; there is no 4K option, so requesting one errors.
GEMINI_VIDEO_CANDIDATES = [
    "veo-3.1-generate-preview",
    "veo-3.0-generate-preview",
    "veo-3.0-fast-generate-preview",
    "veo-3.0-generate-001",
    "veo-2.0-generate-001",
]

# Veo caps out here. Kept as a constant so the UI cannot offer a resolution
# the API will reject.
VEO_RESOLUTIONS = ["720p", "1080p"]
VEO_MAX_SECONDS = 8

# Veo takes a discrete set of clip lengths, not any number in a range. A
# slider offering 5 or 7 seconds would look fine and fail on send, so the UI
# picks from this list and the API wrapper snaps to the nearest entry.
VEO_DURATIONS = [4, 6, 8]

# Gemini's prebuilt speech voices, with the character of each.
GEMINI_VOICES = {
    "Kore": "Firm, clear — good default",
    "Puck": "Upbeat and energetic",
    "Charon": "Informative, measured",
    "Fenrir": "Excitable, punchy",
    "Aoede": "Breezy and light",
    "Zephyr": "Bright",
    "Leda": "Youthful",
    "Orus": "Firm",
}

# Gemini TTS returns raw signed 16-bit PCM at this rate, mono.
TTS_SAMPLE_RATE = 24000
TTS_SAMPLE_WIDTH = 2
TTS_CHANNELS = 1
TTS_MAX_CHARS = 4000

BACKEND_GEMINI = "Gemini (API)"
BACKEND_OLLAMA = "Ollama (local)"


st.set_page_config(
    page_title=" Nexon AI — Live Web, Images & Video",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SMALL UTILITIES
# ============================================================

def now_iso():
    return datetime.now().isoformat()


def today_human():
    return datetime.now().strftime("%A, %d %B %Y")


def current_year():
    return datetime.now().year


def safe_slug(text, limit=40):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "media").strip().lower())
    slug = slug.strip("-")
    return (slug[:limit] or "media")


def strip_html(raw):
    """Turn an HTML fragment into readable plain text."""
    if not raw:
        return ""

    text = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", raw)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def truncate(text, limit):
    if not text:
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


# ============================================================
# DATABASE  (v2 schema — persists media + citations)
# ============================================================

def get_connection():
    connection = sqlite3.connect(DATABASE_NAME, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def _ensure_column(connection, table, column, ddl):
    """Add a column only if it isn't already there (safe migration)."""
    existing = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in existing:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def initialize_database():
    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            role TEXT,
            created_at TEXT,
            updated_at TEXT
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            created_at TEXT
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS session_analytics (
            session_id TEXT PRIMARY KEY,
            message_count INTEGER DEFAULT 0,
            avg_sentiment REAL DEFAULT 0.0,
            primary_topics TEXT,
            avg_response_length INTEGER DEFAULT 0,
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    """)

    # --- v2 migrations: citations + generated media survive reruns ---
    _ensure_column(connection, "messages", "sources", "TEXT")
    _ensure_column(connection, "messages", "media", "TEXT")
    _ensure_column(connection, "messages", "used_web", "INTEGER DEFAULT 0")

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_session "
        "ON messages(session_id, id)"
    )

    connection.commit()
    connection.close()


initialize_database()


def create_chat_session(role="General Assistant"):
    session_id = str(uuid.uuid4())
    current_time = now_iso()

    connection = get_connection()
    connection.execute(
        """
        INSERT INTO sessions (id, title, role, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (session_id, "New Chat", role, current_time, current_time),
    )
    connection.commit()
    connection.close()

    return session_id


def get_all_sessions():
    connection = get_connection()
    sessions = connection.execute(
        "SELECT * FROM sessions ORDER BY updated_at DESC"
    ).fetchall()
    connection.close()
    return sessions


def get_session(session_id):
    connection = get_connection()
    session = connection.execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    connection.close()
    return session


def delete_chat_session(session_id):
    connection = get_connection()
    connection.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    connection.commit()
    connection.close()


def delete_all_chat_sessions():
    connection = get_connection()
    connection.execute("DELETE FROM messages")
    connection.execute("DELETE FROM sessions")
    connection.commit()
    connection.close()


def update_session_title(session_id, title):
    connection = get_connection()
    connection.execute(
        """
        UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?
        """,
        (title[:60], now_iso(), session_id),
    )
    connection.commit()
    connection.close()


def save_message(session_id, role, content, sources=None, media=None, used_web=False):
    """Save a message and return its row id."""
    connection = get_connection()
    current_time = now_iso()

    cursor = connection.execute(
        """
        INSERT INTO messages
            (session_id, role, content, created_at, sources, media, used_web)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            role,
            content,
            current_time,
            json.dumps(sources, ensure_ascii=False) if sources else None,
            json.dumps(media, ensure_ascii=False) if media else None,
            1 if used_web else 0,
        ),
    )
    message_id = cursor.lastrowid

    connection.execute(
        "UPDATE sessions SET updated_at = ? WHERE id = ?",
        (current_time, session_id),
    )
    connection.commit()
    connection.close()

    return message_id


def attach_media_to_message(message_id, media):
    """Attach generated media (list of dicts) to an existing message."""
    if not message_id or not media:
        return

    connection = get_connection()
    connection.execute(
        "UPDATE messages SET media = ? WHERE id = ?",
        (json.dumps(media, ensure_ascii=False), message_id),
    )
    connection.commit()
    connection.close()


def _load_json_field(value, default):
    if not value:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def get_chat_messages(session_id):
    connection = get_connection()
    rows = connection.execute(
        """
        SELECT id, role, content, sources, media, used_web
        FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()
    connection.close()

    messages = []
    for row in rows:
        messages.append(
            {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "sources": _load_json_field(row["sources"], []),
                "media": _load_json_field(row["media"], []),
                "used_web": bool(row["used_web"]),
            }
        )
    return messages


def get_message_rows_for_export(session_id):
    connection = get_connection()
    rows = connection.execute(
        """
        SELECT role, content, created_at, sources
        FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()
    connection.close()
    return rows


# ============================================================
# LIVE WEB INTELLIGENCE
# ============================================================
# phi3:mini's knowledge is frozen in 2023. It cannot "learn" 2026.
# The fix is retrieval: search the live web now, read the pages,
# and hand the model the text with numbered citations. The model
# then reasons over fresh facts instead of stale memory.
#
# Every provider used here is free and needs no API key:
#   * DuckDuckGo  (lite + html endpoints)  — general web search
#   * Wikipedia   (public REST + action API) — encyclopaedic facts
# ============================================================

# Signals that a question depends on information newer than 2023.
LIVE_DATA_PATTERNS = [
    r"\b20(2[4-9]|3\d)\b",                       # 2024 … 2039
    r"\b(today|todays|today's|tonight|right now|currently|current)\b",
    r"\b(latest|newest|most recent|recently|just announced|nowadays)\b",
    r"\b(this|last|next)\s+(year|month|week|quarter|season)\b",
    r"\b(news|headline|headlines|breaking)\b",
    r"\b(price|cost|rate|stock|share price|market cap|exchange rate)\b",
    r"\b(weather|forecast|temperature)\b",
    r"\b(who is|who's)\s+the\s+(current|new|present)\b",
    r"\b(prime minister|president|ceo|chairman|captain|champion|winner)\b",
    r"\b(released|launch|launched|launches|update|version|upcoming)\b",
    r"\b(score|match|fixture|tournament|election|result|results)\b",
    r"\b(live|real[- ]time|up to date|up-to-date)\b",
    r"\b(schedule|deadline|when is|when does|when will)\b",
]

LIVE_DATA_REGEX = [re.compile(p, re.I) for p in LIVE_DATA_PATTERNS]

# Questions that are timeless — never worth a web round-trip.
TIMELESS_PATTERNS = [
    # A bare greeting, and nothing else. Anchored to the end on purpose:
    # "hey, who is the prime minister now?" is a live question that happens
    # to start politely, and must not be short-circuited.
    r"^\s*(hi|hello|hey|yo|thanks|thank you|ok|okay|cool|nice|great)"
    r"[\s!.,?…]*$",
    r"\b(write|debug|fix|refactor|optimi[sz]e)\s+(this|my|the)?\s*(code|function|script|query)\b",
    r"\bwhat does this (code|error|function) (do|mean)\b",
]

TIMELESS_REGEX = [re.compile(p, re.I) for p in TIMELESS_PATTERNS]


def needs_live_data(prompt):
    """Decide whether a prompt should trigger a live web search."""
    if not prompt or len(prompt.strip()) < 3:
        return False

    for pattern in TIMELESS_REGEX:
        if pattern.search(prompt):
            return False

    for pattern in LIVE_DATA_REGEX:
        if pattern.search(prompt):
            return True

    return False


def build_search_query(prompt):
    """Turn a conversational prompt into a tighter search query."""
    query = prompt.strip()

    # Drop conversational scaffolding that hurts search relevance.
    query = re.sub(
        r"^(hey|hi|hello|please|can you|could you|would you|i want to know|"
        r"tell me|explain to me|do you know|i need|help me)\b[\s,:-]*",
        "",
        query,
        flags=re.I,
    )
    query = re.sub(r"\b(please|kindly|for me|thanks|thank you)\b", " ", query, flags=re.I)
    query = re.sub(r"\s+", " ", query).strip(" ?.!,")

    # Anchor vague time references to the actual current year.
    if re.search(r"\b(latest|current|now|today|recent|this year)\b", query, re.I) \
            and not re.search(r"\b20\d\d\b", query):
        query = f"{query} {current_year()}"

    return truncate(query, 220) or prompt[:220]


# ------------------------------------------------------------
# DuckDuckGo (keyless)
# ------------------------------------------------------------

_ANCHOR_RE = re.compile(r"<a\s([^>]*?)>(.*?)</a>", re.S | re.I)
_HREF_RE = re.compile(r"""href\s*=\s*['"]([^'"]+)['"]""", re.I)
_SNIPPET_RE = re.compile(
    r"""class\s*=\s*['"][^'"]*result[-_]{1,2}snippet[^'"]*['"][^>]*>(.*?)</(?:td|a|div)>""",
    re.S | re.I,
)


def _unwrap_ddg_url(url):
    """DuckDuckGo wraps outbound links as /l/?uddg=<encoded>. Unwrap them."""
    if not url:
        return ""

    url = html_lib.unescape(url.strip())

    if url.startswith("//"):
        url = "https:" + url

    if "uddg=" in url:
        try:
            parsed = urllib.parse.urlparse(url)
            params = urllib.parse.parse_qs(parsed.query)
            if "uddg" in params and params["uddg"]:
                url = urllib.parse.unquote(params["uddg"][0])
        except Exception:
            pass

    if not url.startswith("http"):
        return ""

    # Skip DuckDuckGo's own ad / internal links.
    if re.search(r"(duckduckgo\.com/y\.js|ad_provider|bing\.com/aclick)", url, re.I):
        return ""

    return url


def _parse_ddg_html(raw_html):
    """Extract (title, url, snippet) triples from either DDG HTML endpoint.

    Snippets are matched to links *positionally inside the document*, not by
    zipping two independent result lists. DuckDuckGo regularly emits rows with
    no snippet at all (ads, news/video modules), and naive index pairing would
    staple result n's snippet onto result n+1's URL -- which would make the
    model cite text against a page that never contained it.
    """
    # Every snippet block with the offset where it starts.
    snippet_spans = [
        (match.start(), strip_html(match.group(0)))
        for match in _SNIPPET_RE.finditer(raw_html)
    ]

    # Every result link with the offset where it ends.
    anchors = []
    for match in _ANCHOR_RE.finditer(raw_html):
        attrs, inner = match.group(1), match.group(2)
        if not re.search(r"result[-_]{1,2}(link|a)\b", attrs, re.I):
            continue

        href_match = _HREF_RE.search(attrs)
        if not href_match:
            continue

        url = _unwrap_ddg_url(href_match.group(1))
        title = strip_html(inner)

        if url and title:
            anchors.append((match.end(), title, url))

    results = []
    for position, (anchor_end, title, url) in enumerate(anchors):
        # A snippet belongs to this link only if it sits between this link and
        # the next one. Links with nothing after them simply get no snippet.
        next_anchor_start = (
            anchors[position + 1][0] if position + 1 < len(anchors) else len(raw_html)
        )

        snippet = ""
        for offset, text in snippet_spans:
            if offset < anchor_end:
                continue
            if offset >= next_anchor_start:
                break
            if text:
                snippet = text
                break

        results.append(
            {
                "title": truncate(title, 180),
                "url": url,
                "snippet": truncate(snippet, WEB_SNIPPET_CHARS),
                "provider": "DuckDuckGo",
            }
        )

    return results


def _search_duckduckgo(query, max_results):
    """Query DuckDuckGo without an API key, trying both HTML front-ends."""
    endpoints = [
        ("https://html.duckduckgo.com/html/", {"q": query, "kl": "wt-wt"}),
        ("https://lite.duckduckgo.com/lite/", {"q": query}),
    ]

    for url, payload in endpoints:
        try:
            response = requests.post(
                url,
                data=payload,
                headers=BROWSER_HEADERS,
                timeout=WEB_TIMEOUT,
            )
            if response.status_code != 200 or not response.text:
                continue

            results = _parse_ddg_html(response.text)
            if results:
                return results[:max_results]

        except Exception:
            continue

    return []


# ------------------------------------------------------------
# Wikipedia (keyless, very current for events & people)
# ------------------------------------------------------------

def _search_wikipedia(query, max_results=2):
    results = []

    try:
        search_response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
                "utf8": 1,
            },
            headers=BROWSER_HEADERS,
            timeout=WEB_TIMEOUT,
        )
        payload = search_response.json()
        hits = payload.get("query", {}).get("search", [])

    except Exception:
        return results

    for hit in hits[:max_results]:
        title = hit.get("title", "")
        if not title:
            continue

        summary = strip_html(hit.get("snippet", ""))

        # Pull the richer REST summary when it is available.
        try:
            rest_response = requests.get(
                "https://en.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(title.replace(" ", "_")),
                headers=BROWSER_HEADERS,
                timeout=WEB_PAGE_TIMEOUT,
            )
            if rest_response.status_code == 200:
                rest_payload = rest_response.json()
                extract = rest_payload.get("extract", "")
                if extract:
                    summary = extract
        except Exception:
            pass

        results.append(
            {
                "title": f"{title} — Wikipedia",
                "url": "https://en.wikipedia.org/wiki/"
                       + urllib.parse.quote(title.replace(" ", "_")),
                "snippet": truncate(summary, WEB_SNIPPET_CHARS),
                "provider": "Wikipedia",
            }
        )

    return results


# ------------------------------------------------------------
# Deep page reading
# ------------------------------------------------------------

SKIP_DEEP_READ = re.compile(
    r"\.(pdf|zip|jpg|jpeg|png|gif|mp4|mp3|webm|docx?|xlsx?|pptx?)($|\?)", re.I
)


def fetch_page_text(url, char_limit=WEB_PAGE_CHARS):
    """Download a page and reduce it to readable body text."""
    if not url or SKIP_DEEP_READ.search(url):
        return ""

    try:
        response = requests.get(
            url,
            headers=BROWSER_HEADERS,
            timeout=WEB_PAGE_TIMEOUT,
            allow_redirects=True,
        )

        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.lower():
            return ""

        # Guard against enormous pages.
        raw = response.text[:400_000]

    except Exception:
        return ""

    # Prefer the <main>/<article> region when the page provides one.
    body = raw
    for tag in ("article", "main"):
        match = re.search(
            rf"(?is)<{tag}[^>]*>(.*?)</{tag}>", raw
        )
        if match and len(match.group(1)) > 500:
            body = match.group(1)
            break

    text = strip_html(body)

    # Throw away navigation-style noise lines.
    lines = [
        line.strip()
        for line in text.split("\n")
        if len(line.strip()) > 45
    ]
    cleaned = "\n".join(lines) if lines else text

    return truncate(cleaned, char_limit)


@st.cache_data(show_spinner=False, ttl=WEB_CACHE_TTL)
def run_web_research(query, max_results=WEB_SEARCH_RESULTS, deep_pages=WEB_DEEP_READ_PAGES):
    """
    Full research pass for a query.

    Returns a list of source dicts:
        {rank, title, url, snippet, page_text, provider}

    Cached for WEB_CACHE_TTL seconds so repeated questions are instant.
    """
    sources = []
    seen_urls = set()
    seen_domains = Counter()

    ddg_results = _search_duckduckgo(query, max_results)
    wiki_results = _search_wikipedia(query, max_results=2)

    for candidate in ddg_results + wiki_results:
        url = candidate.get("url", "")
        if not url:
            continue

        normalised = url.split("#")[0].rstrip("/")
        if normalised in seen_urls:
            continue

        domain = urllib.parse.urlparse(url).netloc.lower().replace("www.", "")

        # At most two results from the same domain, for diversity.
        if seen_domains[domain] >= 2:
            continue

        seen_urls.add(normalised)
        seen_domains[domain] += 1

        candidate["domain"] = domain
        candidate["page_text"] = ""
        sources.append(candidate)

    if not sources:
        return []

    # Read the top pages in parallel so latency is one fetch, not N.
    to_read = [s for s in sources if s["provider"] == "DuckDuckGo"][:deep_pages]

    if to_read:
        with ThreadPoolExecutor(max_workers=max(1, len(to_read))) as pool:
            futures = {
                pool.submit(fetch_page_text, source["url"]): source
                for source in to_read
            }
            for future in as_completed(futures):
                source = futures[future]
                try:
                    source["page_text"] = future.result() or ""
                except Exception:
                    source["page_text"] = ""

    for index, source in enumerate(sources, start=1):
        source["rank"] = index

    return sources


def build_web_context(sources):
    """Render research results into a numbered, citable prompt block."""
    if not sources:
        return ""

    blocks = []
    used = 0

    for source in sources:
        body = source.get("page_text") or source.get("snippet") or ""
        if not body:
            continue

        block = (
            f"[{source['rank']}] {source['title']}\n"
            f"URL: {source['url']}\n"
            f"CONTENT: {body}\n"
        )

        if used + len(block) > WEB_CONTEXT_BUDGET:
            remaining = WEB_CONTEXT_BUDGET - used
            if remaining < 400:
                break
            block = block[:remaining]

        blocks.append(block)
        used += len(block)

    if not blocks:
        return ""

    return "\n".join(blocks)


def build_live_system_directive(sources, web_context):
    """The instruction block that makes phi-3 trust fresh data over memory."""
    header = f"""

============================================================
REAL-TIME CONTEXT — READ THIS FIRST
============================================================

TODAY'S DATE: {today_human()}
CURRENT YEAR: {current_year()}

Your own training data ends in 2023. It is now {current_year()}.
Never say or imply that the current year is 2023, and never claim
you have no information about events after your training cutoff
when live search results are supplied below.
"""

    if not web_context:
        return header + """
No live search results were retrieved for this question.

If the answer depends on information after 2023, say clearly that
you could not retrieve live data, give the most useful background
you do have, and note that it may be out of date.

============================================================
"""

    citation_list = "\n".join(
        f"  [{source['rank']}] {source['domain']} — {truncate(source['title'], 90)}"
        for source in sources
        if source.get("page_text") or source.get("snippet")
    )

    return header + f"""
LIVE WEB SEARCH RESULTS were retrieved just now. Treat them as the
authoritative, up-to-date truth. They override anything you remember.

HOW TO USE THEM:
  * Base every factual claim about recent events on these results.
  * Cite sources inline using their bracket numbers, like [1] or [2][3].
  * If the results disagree, say so and cite both sides.
  * If the results do not cover part of the question, say which part
    is unverified rather than guessing.
  * Do not invent URLs, dates or numbers that are not in the results.

AVAILABLE SOURCES:
{citation_list}

------------------------------------------------------------
SEARCH RESULTS
------------------------------------------------------------
{web_context}
------------------------------------------------------------
END SEARCH RESULTS
============================================================
"""


def render_sources(sources, expanded=False):
    """Show the citation list under an answer."""
    usable = [s for s in sources if s.get("url")]
    if not usable:
        return

    label = f"🌐 {len(usable)} live web source{'s' if len(usable) != 1 else ''}"

    with st.expander(label, expanded=expanded):
        for source in usable:
            rank = source.get("rank", "•")
            title = source.get("title", source.get("url"))
            domain = source.get("domain", "")
            snippet = source.get("snippet") or truncate(source.get("page_text", ""), 240)

            st.markdown(f"**[{rank}]** [{title}]({source['url']})")
            if domain:
                st.caption(f"{domain} · {source.get('provider', 'web')}")
            if snippet:
                st.caption(truncate(snippet, 260))
            st.write("")


# ============================================================
# IMAGE GENERATION  (real text-to-image, keyless)
# ============================================================
# Pollinations.ai serves the Flux model over a plain GET request:
#   https://image.pollinations.ai/prompt/<prompt>?width=&height=&seed=
# No key, no account. If it is unreachable we draw a local card so
# the user always gets something back.
# ============================================================

IMAGE_REQUEST_RE = re.compile(
    # "draw / sketch / paint <something>"
    r"\b(?:draw|sketch|paint)\s+(?:me\s+)?(?:a|an|the|some|\d+)?\s*\w"
    # "generate / create / make / render / design ... an image|poster|logo|..."
    r"|\b(?:generate|create|make|produce|render|design|give me)\s+(?:me\s+)?"
    r"(?:a|an|some|the|\d+)?\s*(?:new\s+)?(?:\w+\s+){0,2}"
    r"(?:image|images|picture|pictures|photo|photos|poster|posters|logo|logos|"
    r"illustration|illustrations|artwork|drawing|drawings|painting|paintings|"
    r"wallpaper|icon|thumbnail|mockup)\b"
    # "an image of / picture of / poster for / logo for ..."
    r"|\b(?:image|images|picture|pictures|photo|photos|poster|illustration|"
    r"artwork|drawing|painting|wallpaper|logo|thumbnail)"
    r"\s+(?:of|for|showing|depicting)\b"
    r"|\bvisuali[sz]e\s+(?:a|an|the|this|my)\b"
    r"|\bshow me\s+(?:a|an|the)?\s*(?:image|picture|photo|drawing|illustration)\b",
    re.I,
)

VIDEO_REQUEST_RE = re.compile(
    r"(?:\b(?:make|create|generate|produce|render|build|give me|show me|i want)\b"
    r"[^.?!]{0,45}?\b(?:video|animation|movie|clip|reel|short film|slideshow)\b)"
    r"|(?:\b(?:video|animation|slideshow|clip)\b\s+(?:about|of|on|showing|explaining)\b)"
    r"|\banimate\s+(?:a|an|the|this|my)\b",
    re.I,
)

# A question *about* images or video is not a request to generate one.
# Without this veto, "explain how a browser renders HTML" or "how do I render
# a video in Blender?" would be hijacked into the media branch and the user
# would never get an answer, because that branch ends in st.rerun().
MEDIA_VETO_RE = re.compile(
    r"^\s*(?:so\s+|ok\s+|hey\s+|and\s+)?"
    r"(?:how\s+(?:do|does|did|can|could|would|should|to|are|is)\b"
    r"|what(?:'s|s|\s+is|\s+are|\s+does|\s+do|\s+was|\s+were|\s+kind|\s+type)\b"
    r"|why\b|when\b|where\b|which\b|who\b|whose\b"
    r"|explain\b|describe\b|define\b|clarify\b|summari[sz]e\b|compare\b"
    r"|tell me (?:about|how|why|what|more)\b"
    r"|can you explain\b|help me understand\b"
    r"|is\s+(?:it|there|this|that|a|an|the)\b"
    r"|are\s+(?:there|these|those|they)\b"
    r"|does\s+(?:it|this|that|the)\b|do\s+(?:you|i|we)\s+(?:know|think)\b)",
    re.I,
)


def wants_image(prompt):
    text = prompt or ""
    if MEDIA_VETO_RE.search(text):
        return False
    return bool(IMAGE_REQUEST_RE.search(text))


def wants_video(prompt):
    text = prompt or ""
    if MEDIA_VETO_RE.search(text):
        return False
    return bool(VIDEO_REQUEST_RE.search(text))


def enhance_image_prompt(topic, style_key="Cinematic"):
    """Add quality and style cues that small prompts usually lack."""
    topic = re.sub(
        r"^\s*(please\s+)?(can you\s+)?(draw|sketch|paint|render|generate|create|make|show me)"
        r"\s*(me\s*)?(an?|the)?\s*(image|picture|photo|illustration|diagram)?\s*(of|for|about)?\s*",
        "",
        (topic or "").strip(),
        flags=re.I,
    ).strip(" ?.!,")

    if not topic:
        topic = "an abstract futuristic artificial intelligence concept"

    style = IMAGE_STYLES.get(style_key, IMAGE_STYLES["Cinematic"])
    parts = [topic]

    if style:
        parts.append(style)

    # Concrete camera and material language, not just the word "8k".
    #
    # Resolution tokens on their own do very little — the generator has no
    # notion of pixels. What actually moves the needle is describing the
    # conditions under which a sharp photograph happens: real focal length,
    # good light, visible microtexture. That is what removes the plasticky,
    # slightly soft look.
    parts.append(
        "extremely detailed, razor sharp focus, crisp fine texture, "
        "intricate micro-detail, high dynamic range, professional colour "
        "grading, 85mm prime lens, studio-grade lighting, "
        "ultra high resolution masterpiece"
    )

    # Generators cannot spell. Left alone they scribble pseudo-letters onto
    # number plates, signs and badges, which reads as low quality even when
    # the rest of the frame is excellent — so unless the request is
    # explicitly about text, ask for clean surfaces instead.
    if not re.search(
        r"\b(text|word|words|letter|letters|sign|signage|logo|title|caption|"
        r"label|writing|typography|number\s*plate|licen[cs]e)\b",
        topic,
        flags=re.I,
    ):
        parts.append("no text, no watermark, no lettering, clean surfaces")

    return ", ".join(parts)


def generate_local_card(topic, size=(1024, 576)):
    """
    Offline fallback: a clean, readable gradient card with the topic.
    Not AI art, but never fails and never looks broken.
    """
    width, height = size
    image = Image.new("RGB", (width, height), "#0b1020")
    draw = ImageDraw.Draw(image)

    # Vertical gradient background.
    top = (24, 30, 74)
    bottom = (6, 9, 20)
    for y in range(height):
        blend = y / max(1, height - 1)
        draw.line(
            [(0, y), (width, y)],
            fill=(
                int(top[0] + (bottom[0] - top[0]) * blend),
                int(top[1] + (bottom[1] - top[1]) * blend),
                int(top[2] + (bottom[2] - top[2]) * blend),
            ),
        )

    # Soft glowing orbs for depth.
    glow = Image.new("RGB", (width, height), "#000000")
    glow_draw = ImageDraw.Draw(glow)
    rng = random.Random(abs(hash(topic)) % (2 ** 31))
    for _ in range(7):
        radius = rng.randint(int(width * 0.08), int(width * 0.26))
        cx = rng.randint(0, width)
        cy = rng.randint(0, height)
        colour = rng.choice([(99, 102, 241), (56, 189, 248), (139, 92, 246), (34, 211, 238)])
        glow_draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=colour)

    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(width * 0.07)))
    image = Image.blend(image, glow, 0.32)

    draw = ImageDraw.Draw(image)

    # Accent bars.
    draw.rectangle([0, 0, width, 8], fill="#6366f1")
    draw.rectangle([0, height - 6, width, height], fill="#22d3ee")

    # Text.
    try:
        title_font = ImageFont.truetype("arialbd.ttf", int(height * 0.075))
        body_font = ImageFont.truetype("arial.ttf", int(height * 0.048))
        small_font = ImageFont.truetype("arial.ttf", int(height * 0.032))
    except Exception:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    draw.text((int(width * 0.06), int(height * 0.12)), "VISUAL CONCEPT",
              fill="#8b5cf6", font=small_font)

    wrapped = textwrap.wrap(topic.strip(), width=34)[:4]
    y = int(height * 0.24)
    for line in wrapped:
        draw.text((int(width * 0.06), y), line, fill="#f8fafc", font=title_font)
        y += int(height * 0.105)

    draw.text(
        (int(width * 0.06), height - int(height * 0.14)),
        "Ram's Nexon AI · offline render",
        fill="#94a3b8",
        font=body_font,
    )

    return image


def resolve_image_engine_pref():
    """
    Read the sidebar's image-engine choice.

    Safe to call from a worker thread: with no Streamlit context the
    session-state proxy reads back empty, so this returns the sensible
    "Auto" default instead of misbehaving.
    """
    try:
        return st.session_state.get("image_engine_pref") or "Auto"
    except Exception:
        return "Auto"


def plan_render_size(target, max_pixels=NATIVE_RENDER_MAX_PIXELS):
    """
    The largest sensible *native* render size for a given output size.

    Keeps the aspect ratio and shrinks only if the target is bigger than
    generators handle well. Dimensions are snapped to multiples of 8 because
    diffusion models are trained on 8-pixel grids and off-grid sizes come
    back stretched or padded.
    """
    width, height = int(target[0]), int(target[1])
    width = max(64, width)
    height = max(64, height)

    pixels = width * height
    if pixels <= max_pixels:
        return (width - width % 8 or 64, height - height % 8 or 64)

    scale = (max_pixels / float(pixels)) ** 0.5
    new_width = max(64, int(width * scale))
    new_height = max(64, int(height * scale))

    return (new_width - new_width % 8 or 64, new_height - new_height % 8 or 64)


def upscale_image(image, target, sharpen=True):
    """
    Enlarge to roughly `target` with Lanczos resampling and a light unsharp
    mask, keeping the image's own aspect ratio.

    Lanczos is the right filter here: it reconstructs each new pixel from a
    weighted window of neighbours, so edges stay edges instead of turning
    into the blocky steps nearest-neighbour gives or the mush of bilinear.
    Resampling always costs a little acuity though, hence the unsharp mask
    afterwards to put the bite back.

    The target is treated as a *pixel budget*, not a frame to fit inside.
    That matters because native Gemini image output ignores the requested
    dimensions and often comes back square — fitting a square inside
    3840x2160 would pillarbox it between two huge black bars. Matching the
    area instead gives a square source a square 4K-equivalent result
    (2880x2880) and nothing is ever padded or squashed.

    Returns the original untouched if it is already at least that large.
    """
    if image is None:
        return None

    target_width, target_height = int(target[0]), int(target[1])
    target_pixels = max(1, target_width * target_height)
    source_pixels = max(1, image.width * image.height)

    if source_pixels >= target_pixels:
        return image

    factor = (target_pixels / float(source_pixels)) ** 0.5
    new_width = max(1, int(round(image.width * factor)))
    new_height = max(1, int(round(image.height * factor)))

    # Snap to the requested dimensions when the source already shares the
    # target's shape. Rounding to 8-pixel grids upstream leaves the ratio off
    # by a pixel or two, and a file that reads exactly "3840x2160" is what the
    # user asked for.
    if (abs(new_width - target_width) <= max(8, target_width // 50)
            and abs(new_height - target_height) <= max(8, target_height // 50)):
        new_width, new_height = target_width, target_height

    try:
        resampler = Image.Resampling.LANCZOS
    except AttributeError:            # Pillow < 9.1
        resampler = Image.LANCZOS

    enlarged = image.convert("RGB").resize((new_width, new_height), resampler)

    if sharpen:
        try:
            enlarged = enlarged.filter(
                ImageFilter.UnsharpMask(
                    radius=UPSCALE_SHARPEN_RADIUS,
                    percent=UPSCALE_SHARPEN_PERCENT,
                    threshold=UPSCALE_SHARPEN_THRESHOLD,
                )
            )
        except Exception:
            # Sharpening is a refinement; a clean large image beats none.
            pass

    return enlarged


def resolve_upscale_target():
    """
    Read the sidebar's quality choice.

    Thread-safe in the same way as resolve_image_engine_pref: off the script
    thread session state reads back empty, so this returns None and the
    caller simply skips upscaling rather than crashing.
    """
    try:
        label = st.session_state.get("upscale_target") or "Off (native size)"
    except Exception:
        return None

    return UPSCALE_TARGETS.get(label)


def generate_ai_image(prompt, size=(1024, 576), seed=None, style="Cinematic",
                      enhance=True, allow_fallback=True,
                      engine_pref=None, gemini_image_model=None,
                      upscale_to=None, upscale=True):
    """
    Generate one image, then enlarge it if a high-resolution target applies.
    Returns (PIL.Image, info_dict).

    This wrapper is the single choke point every image in the app passes
    through — chat, auto-illustration, the studio and video scene frames —
    so putting the quality pipeline here upgrades all four at once.

    The order matters: render at a size the model is good at, *then* enlarge.
    Asking a generator directly for 3840x2160 gives a worse picture than
    asking for 1536x864 and upscaling, because past roughly 1.5 megapixels
    these models lose global coherence and start repeating structures.
    """
    target = upscale_to
    if target is None and upscale:
        target = resolve_upscale_target()

    # A native size beyond what generators handle well is itself a request
    # for upscaling — but only when upscaling was not explicitly switched off,
    # or `upscale=False` would not actually switch anything off.
    if target is None and upscale and (size[0] * size[1]) > NATIVE_RENDER_MAX_PIXELS:
        target = size

    # Never *shrink* on the user's behalf. If they picked a large native size
    # and a smaller upscale preset, the bigger of the two is what they want.
    if target is not None and (size[0] * size[1]) > (target[0] * target[1]):
        target = size

    # The upscale preset is a *pixel budget*, not a shape. The shape always
    # comes from the size the user actually asked for, so choosing "Portrait"
    # with a 4K target gives a 4K-sized portrait, not a landscape frame.
    if target is not None:
        budget = max(1, int(target[0]) * int(target[1]))
        aspect = float(size[0]) / float(max(1, size[1]))
        target = (
            max(64, int(round((budget * aspect) ** 0.5))),
            max(64, int(round((budget / aspect) ** 0.5))),
        )

    render_size = plan_render_size(target or size)

    image, info = _generate_image_native(
        prompt,
        size=render_size,
        seed=seed,
        style=style,
        enhance=enhance,
        allow_fallback=allow_fallback,
        engine_pref=engine_pref,
        gemini_image_model=gemini_image_model,
    )

    if image is None:
        return None, info

    info["native_size"] = f"{image.width}x{image.height}"

    # Compared by area, matching how upscale_image treats the target — a
    # pixel budget rather than a frame to fit inside.
    if target is not None and (image.width * image.height) < (target[0] * target[1]):
        try:
            image = upscale_image(image, target)
            info["upscaled_to"] = f"{image.width}x{image.height}"
        except Exception as exception:
            # The native image is perfectly usable; note the failure and move on.
            info["upscale_error"] = str(exception)[:120]

    info["final_size"] = f"{image.width}x{image.height}"
    return image, info


def _generate_image_native(prompt, size=(1024, 576), seed=None, style="Cinematic",
                           enhance=True, allow_fallback=True,
                           engine_pref=None, gemini_image_model=None):
    """
    Generate one image at its native size. Returns (PIL.Image, info_dict).
    info_dict tells you which engine actually produced it.

    Called only by generate_ai_image, which owns the quality pipeline.

    `engine_pref` and `gemini_image_model` exist because this function also
    runs inside worker threads, where st.session_state silently reads back
    empty — so the caller resolves those two on the script thread and hands
    them in. Left as None, they are resolved here (correct on the main
    thread, and a harmless default off it).
    """
    final_prompt = enhance_image_prompt(prompt, style) if enhance else prompt
    if seed is None:
        seed = random.randint(1, 10_000_000)

    errors = []

    # --- Engine 1: Google (Gemini / Imagen). Much better prompt adherence,
    #     legible text inside images, and no rate-limit roulette. Every
    #     caller in the app funnels through here, so wiring it in at this
    #     one point upgrades chat images, auto-illustration, the studio and
    #     video scene frames all at once.
    engine_preference = engine_pref or resolve_image_engine_pref()

    if engine_preference != "Pollinations only" and gemini_ready():
        image, info = gemini_generate_image(
            final_prompt, size=size, model=gemini_image_model
        )
        if image is not None:
            info["seed"] = seed
            info["prompt"] = final_prompt
            return image, info
        errors.append(f"Google: {info.get('error', 'failed')}")

        if engine_preference == "Google only":
            if not allow_fallback:
                return None, {"engine": "none", "prompt": final_prompt,
                              "seed": seed, "ok": False, "error": "; ".join(errors)}
            return generate_local_card(prompt, size), {
                "engine": "local fallback card", "prompt": final_prompt,
                "seed": seed, "ok": False, "error": "; ".join(errors),
            }

    # Note: "Google only" is only honoured when a key is actually loaded — the
    # branch above sits inside `gemini_ready()`. With no key it falls through
    # to Pollinations rather than refusing, so the setting never leaves you
    # staring at an error card just because the key has not been pasted yet.

    # --- Engine 2: Pollinations (keyless). Works with no API key at all,
    #     so the app still generates images before you add one.
    width, height = size
    encoded = urllib.parse.quote(final_prompt[:1400], safe="")

    url = (
        f"{IMAGE_ENDPOINT}{encoded}"
        f"?width={width}&height={height}&seed={seed}"
        f"&model={IMAGE_MODEL}&nologo=true&private=true&enhance=false"
    )

    try:
        response = requests.get(url, headers=BROWSER_HEADERS, timeout=IMAGE_TIMEOUT)

        content_type = response.headers.get("Content-Type", "").lower()
        if response.status_code == 200 and content_type.startswith("image"):
            image = Image.open(BytesIO(response.content)).convert("RGB")
            return image, {
                "engine": f"Pollinations · {IMAGE_MODEL}",
                "prompt": final_prompt,
                "seed": seed,
                "ok": True,
            }

        error = f"HTTP {response.status_code}"

    except Exception as exception:
        error = str(exception)[:120]

    errors.append(f"Pollinations: {error}")
    error = "; ".join(errors)

    if not allow_fallback:
        return None, {"engine": "none", "prompt": final_prompt, "seed": seed,
                      "ok": False, "error": error}

    # --- Engine 3: a locally drawn title card. Never fails, so callers can
    #     always assume they got *something* back.
    return generate_local_card(prompt, size), {
        "engine": "local fallback card",
        "prompt": final_prompt,
        "seed": seed,
        "ok": False,
        "error": error,
    }


def save_image_to_disk(image, label):
    """
    Persist an image so it survives Streamlit reruns. Returns the path.

    PNG optimisation is skipped above roughly two megapixels. zlib's slowest
    setting spends five to fifteen seconds on a 4K frame to save a few
    percent of file size — a bad trade when the user is waiting and the disk
    is local.
    """
    filename = (
        f"img_{safe_slug(label)}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{random.randint(100, 999)}.png"
    )
    path = os.path.join(MEDIA_DIR, filename)

    large = (image.width * image.height) > 2_000_000
    image.save(path, "PNG", optimize=not large, compress_level=3 if large else 6)

    return path


def save_preview_to_disk(image, label, max_edge=1600):
    """
    Write a lightweight JPEG companion for on-screen display.

    A 4K PNG is 15–25 MB, and Streamlit ships whatever you hand `st.image`
    straight to the browser — so displaying the full-resolution file makes
    every rerun feel broken while the tab downloads it again. The heavy PNG
    stays on disk for the download button; this is what actually gets shown.

    Returns the preview path, or None when the image is already small enough
    that a second file would be pure overhead.
    """
    if max(image.width, image.height) <= max_edge:
        return None

    scale = max_edge / float(max(image.width, image.height))
    preview_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale)),
    )

    try:
        resampler = Image.Resampling.LANCZOS
    except AttributeError:
        resampler = Image.LANCZOS

    try:
        preview = image.convert("RGB").resize(preview_size, resampler)
        filename = (
            f"prev_{safe_slug(label)}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{random.randint(100, 999)}.jpg"
        )
        preview_path = os.path.join(MEDIA_DIR, filename)
        preview.save(preview_path, "JPEG", quality=88, optimize=True)
        return preview_path
    except Exception:
        # Falling back to showing the full-size file is slow but correct.
        return None


def generate_images_parallel(prompts, size, style, base_seed=None, enhance=True,
                             engine_pref=None, gemini_image_model=None,
                             upscale_to=None):
    """
    Generate several images at once. Returns a list ordered like `prompts`.
    Each entry is (PIL.Image or None, info_dict).

    The engine choice, model name and upscale target are all resolved HERE,
    on the script thread, and passed down. Worker threads have no Streamlit
    context, so a st.session_state read inside them comes back empty and the
    user's sidebar choices would be quietly ignored.
    """
    if base_seed is None:
        base_seed = random.randint(1, 10_000_000)

    if engine_pref is None:
        engine_pref = resolve_image_engine_pref()

    if gemini_image_model is None and gemini_ready():
        try:
            gemini_image_model = active_gemini_models()["image"]
        except Exception:
            gemini_image_model = None

    if upscale_to is None:
        upscale_to = resolve_upscale_target()

    results = [None] * len(prompts)

    def worker(index, text):
        return index, generate_ai_image(
            text,
            size=size,
            seed=base_seed + index * 977,
            style=style,
            enhance=enhance,
            engine_pref=engine_pref,
            gemini_image_model=gemini_image_model,
            upscale_to=upscale_to,
        )

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(prompts)))) as pool:
        futures = [pool.submit(worker, i, p) for i, p in enumerate(prompts)]
        for future in as_completed(futures):
            try:
                index, outcome = future.result()
                results[index] = outcome
            except Exception:
                pass

    # Fill any hole with a local card so downstream code never sees None.
    for index, entry in enumerate(results):
        if entry is None:
            results[index] = (
                generate_local_card(prompts[index], size),
                {"engine": "local fallback card", "ok": False,
                 "prompt": prompts[index], "seed": base_seed + index},
            )

    return results


# ============================================================
# VIDEO GENERATION  (cinematic slideshow, fully local render)
# ============================================================
# Pipeline:
#   1. Turn one topic into a storyboard of N scenes
#      (phi-3 writes it; templates take over if that fails).
#   2. Generate every scene image in parallel via Pollinations.
#   3. Render a real .mp4 locally: Ken Burns zoom/pan per scene,
#      crossfade transitions, caption overlays, title card.
#
# imageio-ffmpeg ships its own ffmpeg binary, so nothing needs to
# be installed system-wide. If it is missing we fall back to GIF.
# ============================================================

# Each move is (zoom_start, zoom_end, pan_start, pan_end).
# Zoom is expressed as the fraction of the oversized canvas that is
# visible: smaller value == tighter crop == more zoomed in.
CAMERA_MOVES = [
    (1.00, 0.80, (0.50, 0.50), (0.50, 0.50)),   # slow push in
    (0.80, 1.00, (0.50, 0.50), (0.50, 0.50)),   # slow pull out
    (0.86, 0.86, (0.02, 0.50), (0.98, 0.50)),   # pan right
    (0.86, 0.86, (0.98, 0.50), (0.02, 0.50)),   # pan left
    (0.98, 0.80, (0.28, 0.22), (0.72, 0.78)),   # diagonal push
    (0.80, 0.98, (0.72, 0.78), (0.28, 0.22)),   # diagonal pull
]

SCENE_ANGLE_TEMPLATES = [
    "wide establishing shot of {topic}, epic scale, golden hour light",
    "extreme close-up detail of {topic}, macro lens, crisp texture",
    "dramatic low angle hero shot of {topic}, volumetric light rays",
    "overhead top-down view of {topic}, symmetrical composition",
    "side profile of {topic}, rim lighting, deep shadows, moody",
    "atmospheric distant silhouette of {topic}, mist, dusk, cinematic",
]


def _load_font(size, bold=False):
    candidates = (
        ["arialbd.ttf", "seguisb.ttf", "DejaVuSans-Bold.ttf"]
        if bold else
        ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _cover_resize(image, size):
    """Scale-and-centre-crop so the image exactly fills `size`."""
    target_w, target_h = size
    src_w, src_h = image.size

    scale = max(target_w / src_w, target_h / src_h)
    new_size = (max(target_w, int(src_w * scale) + 1),
                max(target_h, int(src_h * scale) + 1))

    resized = image.resize(new_size, Image.LANCZOS)

    left = (resized.width - target_w) // 2
    top = (resized.height - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def _ken_burns_frames(image, size, frame_count, move):
    """Yield `frame_count` frames of a slow camera move over `image`."""
    out_w, out_h = size
    oversample = 1.35

    canvas = _cover_resize(image, (int(out_w * oversample), int(out_h * oversample)))
    canvas_w, canvas_h = canvas.size

    zoom_start, zoom_end, pan_start, pan_end = move

    for index in range(frame_count):
        raw_t = index / max(1, frame_count - 1)
        t = _smoothstep(raw_t)

        scale = zoom_start + (zoom_end - zoom_start) * t

        window_w = canvas_w * scale
        window_h = window_w * out_h / out_w

        if window_h > canvas_h:
            window_h = canvas_h
            window_w = window_h * out_w / out_h

        slack_x = max(0.0, canvas_w - window_w)
        slack_y = max(0.0, canvas_h - window_h)

        pan_x = pan_start[0] + (pan_end[0] - pan_start[0]) * t
        pan_y = pan_start[1] + (pan_end[1] - pan_start[1]) * t

        left = int(slack_x * min(max(pan_x, 0.0), 1.0))
        top = int(slack_y * min(max(pan_y, 0.0), 1.0))

        frame = canvas.crop(
            (left, top, left + int(window_w), top + int(window_h))
        ).resize((out_w, out_h), Image.LANCZOS)

        yield frame


def _overlay_caption(frame, caption, index=None, total=None, watermark="Ram's Nexon AI"):
    """Draw a readable caption bar and progress pips over a frame."""
    if not caption and not watermark:
        return frame

    width, height = frame.size
    frame = frame.convert("RGB")

    # Gradient scrim so white text stays legible on any image.
    scrim_height = int(height * 0.30)
    scrim = Image.new("L", (1, scrim_height))
    for y in range(scrim_height):
        scrim.putpixel((0, y), int(200 * (y / max(1, scrim_height - 1)) ** 1.5))
    scrim = scrim.resize((width, scrim_height))

    black = Image.new("RGB", (width, scrim_height), (0, 0, 0))
    region = frame.crop((0, height - scrim_height, width, height))
    blended = Image.composite(black, region, scrim)
    frame.paste(blended, (0, height - scrim_height))

    draw = ImageDraw.Draw(frame)

    if caption:
        font = _load_font(max(18, int(height * 0.046)), bold=True)
        wrapped = textwrap.wrap(caption.strip(), width=58)[:2]

        line_height = int(height * 0.058)
        y = height - int(height * 0.17) - (len(wrapped) - 1) * line_height // 2

        for line in wrapped:
            draw.text(
                (int(width * 0.055), y),
                line,
                fill="#ffffff",
                font=font,
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )
            y += line_height

    # Accent underline.
    draw.rectangle(
        [int(width * 0.055), height - int(height * 0.075),
         int(width * 0.055) + int(width * 0.10), height - int(height * 0.068)],
        fill="#6366f1",
    )

    if watermark:
        small = _load_font(max(12, int(height * 0.026)))
        draw.text(
            (int(width * 0.055), height - int(height * 0.055)),
            watermark,
            fill="#c7d2fe",
            font=small,
        )

    # Scene progress pips, top-right.
    if index is not None and total:
        pip_r = max(3, int(height * 0.007))
        gap = pip_r * 4
        start_x = width - int(width * 0.045) - (total - 1) * gap
        y = int(height * 0.05)
        for i in range(total):
            cx = start_x + i * gap
            colour = "#ffffff" if i == index else "#ffffff55"
            draw.ellipse([cx - pip_r, y - pip_r, cx + pip_r, y + pip_r], fill=colour)

    return frame


def make_title_card(title, subtitle, size):
    """A styled opening card used as the first scene of a video."""
    width, height = size
    card = Image.new("RGB", (width, height), "#05070f")
    draw = ImageDraw.Draw(card)

    for y in range(height):
        blend = y / max(1, height - 1)
        draw.line(
            [(0, y), (width, y)],
            fill=(
                int(18 + (5 - 18) * blend),
                int(22 + (7 - 22) * blend),
                int(58 + (16 - 58) * blend),
            ),
        )

    glow = Image.new("RGB", (width, height), "#000000")
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.ellipse(
        [int(width * 0.30), int(height * -0.30),
         int(width * 1.05), int(height * 0.85)],
        fill=(79, 70, 229),
    )
    glow_draw.ellipse(
        [int(width * -0.20), int(height * 0.40),
         int(width * 0.45), int(height * 1.25)],
        fill=(14, 165, 233),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(width * 0.09)))
    card = Image.blend(card, glow, 0.36)

    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, width, max(4, int(height * 0.010))], fill="#818cf8")

    title_font = _load_font(int(height * 0.095), bold=True)
    sub_font = _load_font(int(height * 0.040))
    tag_font = _load_font(int(height * 0.030), bold=True)

    draw.text((int(width * 0.07), int(height * 0.30)), "AI GENERATED FILM",
              fill="#a5b4fc", font=tag_font)

    lines = textwrap.wrap((title or "Untitled").strip(), width=26)[:3]
    y = int(height * 0.38)
    for line in lines:
        draw.text((int(width * 0.07), y), line, fill="#ffffff", font=title_font,
                  stroke_width=1, stroke_fill=(0, 0, 0))
        y += int(height * 0.115)

    if subtitle:
        draw.text((int(width * 0.07), y + int(height * 0.02)),
                  truncate(subtitle, 90), fill="#cbd5e1", font=sub_font)

    draw.text((int(width * 0.07), height - int(height * 0.10)),
              f"Ram's Nexon AI · {datetime.now().strftime('%d %b %Y')}",
              fill="#94a3b8", font=sub_font)

    return card


def build_scene_plan(topic, scene_count, model=None, chat_options=None, use_ai=True):
    """
    Produce [{"image_prompt": ..., "caption": ...}, ...] for a topic.

    Tries phi-3 for a real storyboard first; silently drops back to
    cinematic angle templates if the model is unavailable or replies
    with something unparseable.
    """
    scene_count = max(2, min(scene_count, VIDEO_MAX_SCENES))
    clean_topic = re.sub(
        r"^\s*(make|create|generate|produce)\s+(me\s+)?(a|an)?\s*"
        r"(short\s+)?(video|animation|clip|movie|reel)\s*(about|of|on|for)?\s*",
        "",
        (topic or "").strip(),
        flags=re.I,
    ).strip(" ?.!,") or (topic or "AI").strip()

    if use_ai:
        instruction = (
            f"You are a storyboard artist. Break the topic into exactly "
            f"{scene_count} sequential scenes.\n\n"
            f'Topic: "{clean_topic}"\n\n'
            "Reply with ONLY a JSON array, no prose, no markdown fences.\n"
            "Each element must be an object with exactly two keys:\n"
            '  "image_prompt" - a vivid visual description for an image '
            "generator (max 22 words, describe only what is SEEN)\n"
            '  "caption" - one short on-screen sentence (max 12 words)\n\n'
            'Example: [{"image_prompt":"wide shot of a solar farm at dawn, '
            'mist over panels","caption":"Solar farms wake with the sun."}]'
        )

        raw = ""

        # Gemini writes noticeably better storyboards and returns valid JSON
        # reliably, which a 3.8B local model often does not.
        if gemini_ready():
            try:
                raw = gemini_complete(
                    instruction,
                    model=active_gemini_models()["text"],
                    temperature=0.9,
                    max_tokens=900,
                )
            except Exception:
                raw = ""

        if not raw and model:
            try:
                response = ollama_chat(
                    model=model,
                    messages=[{"role": "user", "content": instruction}],
                    stream=False,
                    keep_alive=KEEP_ALIVE,
                    options={
                        "num_predict": 700,
                        "temperature": 0.8,
                        "num_ctx": 2048,
                    },
                )
                raw = response["message"]["content"]
            except Exception:
                raw = ""

        try:
            match = re.search(r"\[.*\]", raw or "", re.S)
            if match:
                parsed = json.loads(match.group(0))
                scenes = []
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    image_prompt = str(item.get("image_prompt", "")).strip()
                    caption = str(item.get("caption", "")).strip()
                    if image_prompt:
                        scenes.append(
                            {
                                "image_prompt": truncate(image_prompt, 260),
                                "caption": truncate(caption or clean_topic, 130),
                            }
                        )
                if len(scenes) >= 2:
                    return scenes[:scene_count]

        except Exception:
            pass

    # Template storyboard.
    scenes = []
    for index in range(scene_count):
        template = SCENE_ANGLE_TEMPLATES[index % len(SCENE_ANGLE_TEMPLATES)]
        scenes.append(
            {
                "image_prompt": template.format(topic=clean_topic),
                "caption": f"{clean_topic} — scene {index + 1}",
            }
        )
    return scenes


def render_video(scene_images, captions, output_path, size=VIDEO_SIZE,
                 fps=VIDEO_FPS, seconds_per_scene=VIDEO_SECONDS_PER_SCENE,
                 crossfade_seconds=VIDEO_CROSSFADE_SECONDS,
                 progress_callback=None):
    """
    Render an .mp4 from PIL images with Ken Burns motion and crossfades.

    Frames are streamed to the encoder, and only the crossfade overlap is
    held in memory, so a six-scene 720p video stays well under 100 MB RAM.
    """
    # numpy is required too: frames are handed to the encoder as arrays below.
    if not HAS_IMAGEIO or not HAS_NUMPY:
        raise RuntimeError("imageio and numpy are required for MP4 output")

    frames_per_scene = max(2, int(round(seconds_per_scene * fps)))
    crossfade_frames = max(0, int(round(crossfade_seconds * fps)))
    crossfade_frames = min(crossfade_frames, frames_per_scene // 2)

    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )

    total_scenes = len(scene_images)
    pending_tail = []

    try:
        for scene_index, image in enumerate(scene_images):
            caption = captions[scene_index] if scene_index < len(captions) else ""
            move = CAMERA_MOVES[scene_index % len(CAMERA_MOVES)]

            buffer = []
            for frame_index, frame in enumerate(
                _ken_burns_frames(image, size, frames_per_scene, move)
            ):
                frame = _overlay_caption(
                    frame,
                    caption,
                    index=scene_index,
                    total=total_scenes,
                )

                # Blend the opening frames with the previous scene's tail.
                if pending_tail and frame_index < len(pending_tail):
                    alpha = (frame_index + 1) / (len(pending_tail) + 1)
                    merged = Image.blend(pending_tail[frame_index], frame, alpha)
                    writer.append_data(np.asarray(merged))
                    continue

                buffer.append(frame)
                if len(buffer) > crossfade_frames:
                    writer.append_data(np.asarray(buffer.pop(0)))

            pending_tail = []

            if scene_index < total_scenes - 1 and crossfade_frames:
                pending_tail = buffer
            else:
                for frame in buffer:
                    writer.append_data(np.asarray(frame))

            if progress_callback:
                progress_callback((scene_index + 1) / total_scenes)

    finally:
        writer.close()

    return output_path


def render_gif(scene_images, captions, output_path, size=(640, 360),
               fps=12, seconds_per_scene=2.0):
    """Fallback animation when no video encoder is available."""
    frames_per_scene = max(2, int(round(seconds_per_scene * fps)))
    all_frames = []

    for scene_index, image in enumerate(scene_images):
        caption = captions[scene_index] if scene_index < len(captions) else ""
        move = CAMERA_MOVES[scene_index % len(CAMERA_MOVES)]

        for frame in _ken_burns_frames(image, size, frames_per_scene, move):
            all_frames.append(
                _overlay_caption(
                    frame, caption, index=scene_index, total=len(scene_images)
                ).convert("P", palette=Image.ADAPTIVE, colors=200)
            )

    if not all_frames:
        raise RuntimeError("no frames to write")

    all_frames[0].save(
        output_path,
        save_all=True,
        append_images=all_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
        disposal=2,
    )
    return output_path


def mux_audio_into_video(video_path, wav_bytes):
    """
    Lay a narration track over a rendered .mp4.

    Uses the ffmpeg binary that already ships inside imageio-ffmpeg, so
    there is nothing extra for you to install. The video stream is copied
    rather than re-encoded, which makes this near-instant.

    Returns the new path, or None if it couldn't be done — the silent
    video is always left intact either way.
    """
    if not wav_bytes or not video_path or not os.path.exists(video_path):
        return None

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

    stem, _extension = os.path.splitext(video_path)
    audio_path = f"{stem}_narration.wav"
    output_path = f"{stem}_narrated.mp4"

    try:
        with open(audio_path, "wb") as handle:
            handle.write(wav_bytes)

        # -af apad pads the narration with silence so it is never shorter
        # than the picture; -shortest then trims the pair at the video's end.
        # Without apad, a short narration would truncate the video itself.
        completed = subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", video_path,
                "-i", audio_path,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "128k",
                "-af", "apad",
                "-shortest",
                "-movflags", "+faststart",
                output_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=240,
        )

        if completed.returncode == 0 and os.path.exists(output_path):
            if os.path.getsize(output_path) > 1024:
                return output_path

    except Exception:
        pass

    return None


# ============================================================
#  REAL VIDEO  —  Google Veo text-to-video
# ============================================================
#
# This is the genuine article: a model that renders motion, not a
# slideshow of stills. Veo 3 also composes its own soundtrack.
#
# Three facts shape every line below.
#
# 1. Veo is billed per second of output and is not on the free tier.
#    An unbilled key answers with a permission error, so every caller
#    must be able to fall back to the local slideshow renderer.
# 2. It is slow — a few seconds of video takes one to three minutes of
#    wall clock. The API is therefore asynchronous: you get a
#    long-running operation and poll it, so the UI needs progress.
# 3. The maximum resolution the API accepts is 1080p. There is no 4K
#    option; asking for one is an error, not an upgrade.


def veo_available():
    """True when this key actually lists a Veo model."""
    if not gemini_ready():
        return False
    try:
        return bool(active_gemini_models().get("video"))
    except Exception:
        return False


def _veo_reason(error_text):
    """
    Turn a raw API error into something worth reading.

    Veo's failure modes are nearly all billing or policy rather than
    bugs, and the raw message ("PERMISSION_DENIED ... 403") tells the
    user nothing about what to do next. Naming the actual cause is the
    difference between "it's broken" and "switch billing on".
    """
    lowered = (error_text or "").lower()

    # A local "[Errno 13] Permission denied" from writing the .mp4 must not be
    # reported as a billing problem, so match the API's own wording rather
    # than the bare word "permission".
    if any(word in lowered for word in (
        "permission_denied", "permissiondenied", "403",
        "not allowed", "billing", "does not have access",
    )):
        return (
            "Your API key does not have Veo access. Veo is billed per second "
            "of video, so it is not part of the free tier — enable billing on "
            "the Google Cloud project behind this key to unlock it."
        )

    if any(word in lowered for word in ("quota", "429", "exhausted", "rate")):
        return (
            "Veo quota is exhausted for now. It resets on its own; try again "
            "later, or raise the quota in Google Cloud."
        )

    if any(word in lowered for word in ("not found", "404", "unsupported", "invalid model")):
        return (
            "This key cannot see any Veo model. Run the key check in the "
            "Tools tab to list what it does support."
        )

    if any(word in lowered for word in ("safety", "blocked", "policy", "prohibited")):
        return (
            "Veo declined this prompt on safety grounds. Rewording it — "
            "especially anything about real people — usually clears it."
        )

    if not error_text:
        return "Veo returned no video and gave no reason."

    return f"Veo failed: {error_text}"


def gemini_generate_video(prompt, seconds=VEO_MAX_SECONDS, aspect_ratio="16:9",
                          resolution="1080p", with_audio=True, negative_prompt="",
                          model=None, status=None, seed=None):
    """
    Generate real video with Veo. Returns a dict:
        {ok, path, kind, engine, resolution, seconds, has_audio, error}

    `error` is always a sentence a human can act on — the caller shows it
    verbatim when it drops back to the slideshow renderer.
    """
    def report(message):
        if status is not None:
            try:
                status.update(label=message)
            except Exception:
                pass

    if not HAS_GEMINI:
        return {"ok": False, "error": "The google-genai package is not installed."}

    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        return {"ok": False, "error": "No Gemini API key is loaded."}

    model = model or active_gemini_models().get("video")
    if not model:
        return {
            "ok": False,
            "error": (
                "This API key has no Veo video model available. Veo is a paid "
                "model, so free-tier keys cannot see it."
            ),
        }

    prompt = (prompt or "").strip()
    if not prompt:
        return {"ok": False, "error": "No prompt to film."}

    # Clamp rather than reject. A caller asking for 4K or 30 seconds has
    # asked for something reasonable that this API simply cannot do, and
    # silently giving them the best available beats an error dialog.
    if resolution not in VEO_RESOLUTIONS:
        resolution = VEO_RESOLUTIONS[-1]

    aspect_ratio = aspect_ratio if aspect_ratio in ("16:9", "9:16") else "16:9"

    # Veo only renders 1080p in landscape. Asking for portrait 1080p is a
    # hard API error, and an error here costs the user a silent fall back to
    # the slideshow they explicitly said they did not want.
    if aspect_ratio == "9:16" and resolution == "1080p":
        resolution = "720p"

    # Veo accepts a discrete set of durations, not a range. Snapping to the
    # nearest legal value keeps an out-of-range request working.
    seconds = max(1, min(int(seconds or VEO_MAX_SECONDS), VEO_MAX_SECONDS))
    seconds = min(VEO_DURATIONS, key=lambda option: abs(option - seconds))

    # Veo 2 is a different animal from Veo 3: it has no audio track at all,
    # and its shortest clip is 5 seconds. It sits last in the candidate list,
    # so a key only lands here when nothing newer is available — and when it
    # does, sending Veo 3's parameters would fail the whole call and drop the
    # user back to the slideshow for no good reason.
    legacy_veo = "veo-2" in model.lower()
    if legacy_veo:
        seconds = max(5, seconds)
        with_audio = False
        resolution = "720p"

    config_kwargs = {
        "number_of_videos": 1,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "duration_seconds": seconds,
        "person_generation": "allow_adult",
        "enhance_prompt": True,
    }

    if with_audio:
        config_kwargs["generate_audio"] = True
    if (negative_prompt or "").strip():
        config_kwargs["negative_prompt"] = negative_prompt.strip()
    if seed is not None:
        config_kwargs["seed"] = int(seed)

    try:
        report(f"Sending the shot to {model}…")

        # `source=` rather than `prompt=`. The flat prompt argument is
        # deprecated in this SDK and slated for removal, so using it would
        # start warning now and break outright later.
        operation = client.models.generate_videos(
            model=model,
            source=genai_types.GenerateVideosSource(prompt=prompt),
            config=genai_types.GenerateVideosConfig(**config_kwargs),
        )
    except Exception as exception:
        return {"ok": False, "error": _veo_reason(str(exception)[:300])}

    # ---- Poll the long-running operation --------------------------------
    #
    # Capped rather than open-ended: a stuck operation would otherwise hang
    # the Streamlit script thread forever with no way out but killing the
    # server. Ten minutes is generously past Veo's normal turnaround.
    deadline = time.time() + 600
    waited = 0

    try:
        while not operation.done:
            if time.time() > deadline:
                return {
                    "ok": False,
                    "error": (
                        "Veo was still working after 10 minutes, so the wait was "
                        "abandoned. The job may still finish on Google's side."
                    ),
                }

            time.sleep(6)
            waited += 6
            report(f"Veo is filming… {waited}s elapsed (this takes 1–3 minutes)")
            operation = client.operations.get(operation)
    except Exception as exception:
        return {"ok": False, "error": _veo_reason(str(exception)[:300])}

    # ---- Collect the result ---------------------------------------------
    try:
        error = getattr(operation, "error", None)
        if error:
            detail = ""
            if isinstance(error, dict):
                detail = str(error.get("message") or error)
            else:
                detail = str(getattr(error, "message", "") or error)
            return {"ok": False, "error": _veo_reason(detail[:300])}

        result = getattr(operation, "result", None)
        if result is None:
            # The SDK exposes the payload as both `result` and `response`, and
            # which one is populated depends on the backend it talked to.
            result = getattr(operation, "response", None)
        if result is None:
            return {"ok": False, "error": _veo_reason("")}

        generated = getattr(result, "generated_videos", None) or []
        if not generated:
            # Veo reports a prompt rejection this way rather than by raising.
            blocked = getattr(result, "rai_media_filtered_reasons", None) or []
            if blocked:
                return {
                    "ok": False,
                    "error": f"Veo filtered this prompt: {'; '.join(str(r) for r in blocked)[:200]}",
                }
            return {"ok": False, "error": _veo_reason("")}

        video = generated[0].video

        report("Downloading the finished video…")

        data = getattr(video, "video_bytes", None)
        if not data:
            # download() returns the bytes and also populates video_bytes.
            data = client.files.download(file=video)
        if not data:
            return {"ok": False, "error": "Veo produced a video but it downloaded empty."}

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            MEDIA_DIR, f"veo_{safe_slug(prompt, 40)}_{stamp}.mp4"
        )

        with open(path, "wb") as handle:
            handle.write(data)

        return {
            "ok": True,
            "path": path,
            "kind": "video",
            "engine": f"Google {model}",
            "resolution": resolution,
            "seconds": seconds,
            "has_audio": bool(with_audio),
            "real": True,
            "narrated": bool(with_audio),
            "scenes": 1,
            "storyboard": [],
        }

    except Exception as exception:
        return {"ok": False, "error": _veo_reason(str(exception)[:300])}


def generate_video(topic, scene_count=4, style="Cinematic", model=None,
                   include_title_card=True, seconds_per_scene=VIDEO_SECONDS_PER_SCENE,
                   use_ai_storyboard=True, status=None,
                   narrate=False, voice="Kore",
                   prefer_real_video=True, veo_seconds=VEO_MAX_SECONDS,
                   veo_resolution="1080p", veo_aspect="16:9"):
    """
    End-to-end video generation.

    Tries real Veo text-to-video first when the key supports it, and only
    then falls back to the local Ken Burns slideshow. The fallback carries
    the Veo failure reason forward so the UI can say *why* it downgraded
    instead of quietly producing a slideshow the user didn't ask for.

    Returns a dict:
        {ok, path, kind, scenes, storyboard, engine, narrated, error}
    """
    def report(message):
        if status is not None:
            try:
                status.update(label=message)
            except Exception:
                pass

    veo_note = ""

    if prefer_real_video and veo_available():
        report("Trying real video generation with Veo…")
        outcome = gemini_generate_video(
            topic,
            seconds=veo_seconds,
            aspect_ratio=veo_aspect,
            resolution=veo_resolution,
            with_audio=True,
            status=status,
        )

        if outcome.get("ok"):
            return outcome

        veo_note = outcome.get("error", "")
        report("Veo was unavailable — rendering the cinematic slideshow instead…")
    elif prefer_real_video:
        veo_note = (
            "Real Veo video needs a billing-enabled API key; this key does not "
            "list a Veo model, so the cinematic slideshow was rendered instead."
        )

    report("Writing the storyboard…")
    storyboard = build_scene_plan(
        topic, scene_count, model=model, use_ai=use_ai_storyboard
    )

    report(f"Generating {len(storyboard)} scene images…")
    prompts = [scene["image_prompt"] for scene in storyboard]
    outcomes = generate_images_parallel(
        prompts,
        size=(1280, 720),
        style=style,
        enhance=True,
        # Explicitly pinned to the frame size. Without this the sidebar's 4K
        # setting would apply here too — minutes spent upscaling stills that
        # the encoder immediately scales back down to 720p.
        upscale_to=(1280, 720),
    )

    images = []
    captions = []
    engines = set()

    if include_title_card:
        images.append(make_title_card(topic, f"{len(storyboard)} scenes", VIDEO_SIZE))
        captions.append("")

    for scene, (image, info) in zip(storyboard, outcomes):
        if image is None:
            continue
        images.append(image)
        captions.append(scene.get("caption", ""))
        engines.add(info.get("engine", "unknown"))

    if len(images) < 2:
        return {
            "ok": False,
            "error": "Could not generate enough scene images.",
            "storyboard": storyboard,
        }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"vid_{safe_slug(topic)}_{stamp}"

    report("Rendering video (zoom, pan, crossfades)…")

    if HAS_IMAGEIO and HAS_NUMPY:
        path = os.path.join(MEDIA_DIR, base_name + ".mp4")
        try:
            render_video(
                images,
                captions,
                path,
                seconds_per_scene=seconds_per_scene,
                progress_callback=lambda fraction: report(
                    f"Rendering video… {int(fraction * 100)}%"
                ),
            )

            # Optional spoken narration, read from the on-screen captions and
            # muxed onto the finished picture.
            #
            # This gets its own try/except on purpose. The MP4 already exists
            # and is playable by this point, so a failure in the voice call or
            # the ffmpeg mux must not be allowed to reach the outer handler —
            # that would throw away a good video and fall back to a GIF.
            narrated = False

            if narrate and gemini_ready():
                try:
                    report("Recording the narration…")
                    narration_text = " ".join(
                        caption.strip() for caption in captions if caption.strip()
                    )

                    if narration_text:
                        wav_bytes, _voice_info = gemini_speak(
                            narration_text,
                            voice=voice,
                            style_hint="Narrate this clearly and warmly, like a "
                                       "documentary voice-over",
                        )

                        if wav_bytes:
                            report("Mixing the audio in…")
                            narrated_path = mux_audio_into_video(path, wav_bytes)
                            if narrated_path:
                                path = narrated_path
                                narrated = True
                except Exception:
                    # Silent video is a far better outcome than no video.
                    narrated = False

            return {
                "ok": True,
                "path": path,
                "kind": "video",
                "scenes": len(images),
                "storyboard": storyboard,
                "engine": ", ".join(sorted(engines)) or "unknown",
                "narrated": narrated,
                "real": False,
                "veo_note": veo_note,
            }
        except Exception as exception:
            video_error = str(exception)[:200]
    else:
        video_error = "imageio / numpy not installed"

    report("Video encoder unavailable — rendering an animated GIF instead…")

    try:
        path = os.path.join(MEDIA_DIR, base_name + ".gif")
        render_gif(images, captions, path, seconds_per_scene=seconds_per_scene)
        return {
            "ok": True,
            "path": path,
            "kind": "gif",
            "scenes": len(images),
            "storyboard": storyboard,
            "engine": ", ".join(sorted(engines)) or "unknown",
            "error": f"MP4 unavailable ({video_error}); produced a GIF.",
            "real": False,
            "veo_note": veo_note,
        }
    except Exception as exception:
        return {
            "ok": False,
            "error": f"{video_error} / GIF fallback failed: {str(exception)[:160]}",
            "storyboard": storyboard,
        }


# ============================================================
# MEDIA RENDERING HELPERS
# ============================================================

def render_media_items(media_items, key_prefix="", autoplay_audio=False):
    """
    Re-display persisted images/videos/audio beneath a chat message.

    `autoplay_audio` matters more than it looks. A spoken reply is rendered
    once during the turn and then immediately wiped by the st.rerun() that
    ends the turn; what the user actually hears is this re-render, reading
    the .wav back off disk. So unless the newest assistant message asks for
    autoplay here, "Speak AI responses" produces a silent player.
    """
    if not media_items:
        return

    images = [m for m in media_items if m.get("type") == "image"]
    videos = [m for m in media_items if m.get("type") in ("video", "gif")]
    audios = [m for m in media_items if m.get("type") == "audio"]

    if images:
        columns = st.columns(min(len(images), 2))
        for index, item in enumerate(images):
            path = item.get("path", "")

            # Surface a missing file instead of skipping it. Silently
            # continuing here is indistinguishable from "the model never
            # generated anything", which sends you debugging the wrong half
            # of the app -- the picture is on disk, only the render failed.
            if not path:
                st.warning("An image was recorded with no file path.")
                continue

            if not os.path.exists(path):
                st.warning(f"Image file is missing from disk:\n\n`{path}`")
                continue

            with columns[index % len(columns)]:
                # Show the light JPEG companion when one exists; the heavy
                # full-resolution PNG is what the download button serves.
                # Without this split a 4K image is re-sent to the browser on
                # every single rerun.
                preview = item.get("preview", "")
                display_path = (
                    preview if preview and os.path.exists(preview) else path
                )

                try:
                    st.image(
                        display_path,
                        caption=truncate(item.get("caption", ""), 140),
                        width="stretch",
                    )
                except Exception as error:
                    st.error(f"Could not display this image: {error}")
                    continue

                if display_path != path:
                    size_label = item.get("size", "")
                    st.caption(
                        f"Preview shown · download is the full "
                        f"{size_label or 'resolution'} file"
                    )

                try:
                    st.download_button(
                        "⬇ Download image",
                        # Deferred: passing a callable makes Streamlit read the
                        # file only when the button is actually clicked. Reading
                        # it eagerly re-loaded a 15-25 MB 4K PNG into memory on
                        # every single rerun of the page.
                        data=lambda p=path: open(p, "rb").read(),
                        file_name=os.path.basename(path),
                        mime="image/png",
                        key=f"{key_prefix}dl_img_{index}_{os.path.basename(path)}",
                        width="stretch",
                    )
                except Exception:
                    pass

    for index, item in enumerate(videos):
        path = item.get("path", "")

        if not path:
            st.warning("A video was recorded with no file path.")
            continue

        if not os.path.exists(path):
            st.warning(f"Video file is missing from disk:\n\n`{path}`")
            continue

        caption = truncate(item.get("caption", ""), 160)

        try:
            if item.get("type") == "gif":
                st.image(path, caption=caption, width="stretch")
                mime = "image/gif"
            else:
                st.video(path)
                if caption:
                    st.caption(caption)
                mime = "video/mp4"
        except Exception as error:
            st.error(f"Could not display this video: {error}")
            continue

        try:
            st.download_button(
                "⬇ Download video",
                data=lambda p=path: open(p, "rb").read(),
                file_name=os.path.basename(path),
                mime=mime,
                key=f"{key_prefix}dl_vid_{index}_{os.path.basename(path)}",
            )
        except Exception:
            pass

    # Voice-overs. Rendered last so the transcript reads before it speaks.
    for index, item in enumerate(audios):
        path = item.get("path", "")
        if not path or not os.path.exists(path):
            continue

        try:
            with open(path, "rb") as handle:
                audio_bytes = handle.read()
        except Exception:
            continue

        st.audio(audio_bytes, format="audio/wav", autoplay=autoplay_audio)

        caption = truncate(item.get("caption", ""), 160)
        if caption:
            st.caption(f"🔊 {caption}")

        st.download_button(
            "⬇ Download audio",
            audio_bytes,
            file_name=os.path.basename(path),
            mime="audio/wav",
            key=f"{key_prefix}dl_aud_{index}_{os.path.basename(path)}",
        )


# ============================================================
# DOCUMENT RETRIEVAL: TF-IDF
# ============================================================

class TFIDFRetriever:
    """Semantic document retrieval using TF-IDF scoring."""

    def __init__(self, documents):
        self.documents = documents
        self.vocabulary = set()
        self._token_cache = {}
        self._idf_cache = {}
        self._build_vocabulary()

    def _build_vocabulary(self):
        for _, text in self.documents.items():
            self.vocabulary.update(self._tokenize(text))

    def _tokenize(self, text):
        # The string itself is the cache key. Never use id(text): chunks are
        # temporaries, CPython reuses freed addresses, and a recycled id would
        # return a completely different chunk's tokens.
        key = text
        if key in self._token_cache:
            return self._token_cache[key]

        words = re.findall(r"\b[a-zA-Z0-9]{2,}\b", text.lower())

        if len(self._token_cache) < 400:
            self._token_cache[key] = words
        return words

    def _calculate_tf(self, words):
        if not words:
            return {}
        counter = Counter(words)
        return {word: count / len(words) for word, count in counter.items()}

    def _calculate_idf(self, word):
        if word in self._idf_cache:
            return self._idf_cache[word]

        doc_count = len(self.documents)
        docs_with_word = sum(
            1 for text in self.documents.values() if word in set(self._tokenize(text))
        )

        value = 0.0 if docs_with_word == 0 else math.log(doc_count / docs_with_word) + 1.0
        self._idf_cache[word] = value
        return value

    def _calculate_tfidf(self, words):
        tf = self._calculate_tf(words)
        return {word: freq * self._calculate_idf(word) for word, freq in tf.items()}

    def _cosine_similarity(self, vec1, vec2):
        common_terms = set(vec1.keys()) & set(vec2.keys())
        if not common_terms:
            return 0.0

        dot_product = sum(vec1[term] * vec2[term] for term in common_terms)
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _create_chunks(self, text, chunk_size=1800):
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            current_chunk.append(word)
            current_length += len(word)

            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks[:MAX_DOCUMENT_CHUNKS * 4]

    def retrieve(self, query, top_k=5):
        query_tfidf = self._calculate_tfidf(self._tokenize(query))
        results = []

        for filename, text in self.documents.items():
            for chunk in self._create_chunks(text):
                score = self._cosine_similarity(
                    query_tfidf, self._calculate_tfidf(self._tokenize(chunk))
                )
                if score > 0:
                    results.append((filename, chunk, score))

        results.sort(key=lambda item: item[2], reverse=True)
        return results[:top_k]


# ============================================================
# INTENT DETECTION (Adaptive Prompting)
# ============================================================

# Order matters: detect_intent returns on the FIRST match, so the more
# specific buckets have to come before the broad ones. "explain" sits above
# "code" and "debug" on purpose — otherwise "explain how to build a bridge"
# matches "build" and gets answered with a fenced code block, and "what
# causes human error in aviation" matches "error" and gets debugged.
INTENT_KEYWORDS = [
    ("summarize", ["summarize", "summarise", "summary", "brief", "tldr",
                   "in short", "condense", "compress", "short version"]),
    ("explain", ["explain", "how does", "how do", "what is", "what are",
                 "describe", "tell me about", "clarify",
                 "difference between", "compare", "why does", "why is"]),
    ("debug", ["debug", "traceback", "not working", "doesn't work",
               "help me fix", "stack trace", "throws an", "raises an"]),
    ("code", ["write code", "write a function", "code example", "implement",
              "algorithm", "refactor", "one-liner", "snippet"]),
    ("analyze", ["analyze", "analyse", "analysis", "trend", "pattern",
                 "statistics", "insights", "calculate"]),
]


def detect_intent(prompt):
    prompt_lower = (prompt or "").lower()

    for intent, keywords in INTENT_KEYWORDS:
        for keyword in keywords:
            if keyword in prompt_lower:
                return intent

    return "general"


def get_intent_specific_prompt(base_prompt, intent):
    intent_instructions = {
        "summarize": "\n\nIMPORTANT: Provide a concise summary. Use bullet points. "
                     "Keep it brief and focused.",

        "explain": "\n\nIMPORTANT: Provide a detailed explanation. Use examples and "
                   "break down complex concepts into clear, structured steps.",

        "code": "\n\nIMPORTANT: Provide complete, working code in a fenced code block. "
                "Include comments. Make sure the code is production-ready.",

        "debug": "\n\nIMPORTANT: Identify the problem first. Explain the root cause. "
                 "Then provide the corrected code with an explanation of the fix.",

        "analyze": "\n\nIMPORTANT: Analyse the data carefully. Identify patterns and "
                   "trends. Provide insights and concrete recommendations.",

        "general": "",
    }

    return base_prompt + intent_instructions.get(intent, "")


# ============================================================
# FACT-CHECKING (against uploaded documents)
# ============================================================

def extract_claims(text):
    sentences = re.split(r"[.!?]", text or "")

    claim_indicators = ["is", "are", "was", "were", "will be", "has been",
                        "the", "a", "this", "that"]

    claims = []
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) > 20 and any(
            indicator in sentence.lower() for indicator in claim_indicators
        ):
            claims.append(sentence)

    return claims[:5]


def verify_claim_against_documents(claim, documents):
    if not documents:
        return False, 0.0, []

    claim_words = set(re.findall(r"\b[a-zA-Z0-9]{2,}\b", claim.lower()))
    matching_snippets = []

    for filename, text in documents.items():
        for sentence in re.split(r"[.!?]", text):
            sentence = sentence.strip()
            if len(sentence) <= 10:
                continue

            doc_words = set(re.findall(r"\b[a-zA-Z0-9]{2,}\b", sentence.lower()))
            overlap = (
                len(claim_words & doc_words) / len(claim_words) if claim_words else 0
            )

            if overlap > 0.4:
                matching_snippets.append(
                    {"file": filename, "text": sentence, "score": overlap}
                )

    matching_snippets.sort(key=lambda item: item["score"], reverse=True)
    confidence = len(matching_snippets) / 5 if matching_snippets else 0.0

    return confidence >= FACT_CHECK_CONFIDENCE, min(confidence, 1.0), matching_snippets[:3]


# ============================================================
# SESSION EXPORT
# ============================================================

def _format_sources_markdown(sources):
    if not sources:
        return ""
    lines = ["", "**Sources:**"]
    for source in sources:
        lines.append(
            f"- [{source.get('rank', '•')}] [{source.get('title', source.get('url'))}]"
            f"({source.get('url', '')})"
        )
    return "\n".join(lines) + "\n"


def export_session_as_markdown(session_id):
    session = get_session(session_id)
    rows = get_message_rows_for_export(session_id)

    content = f"# Chat Session: {session['title']}\n\n"
    content += f"**Role:** {session['role']}\n\n"
    content += f"**Created:** {session['created_at']}\n\n"
    content += f"**Updated:** {session['updated_at']}\n\n"
    content += f"**Exported:** {today_human()}\n\n---\n\n"

    for row in rows:
        content += f"## {row['role'].upper()}\n\n{row['content']}\n"
        content += _format_sources_markdown(_load_json_field(row["sources"], []))
        content += "\n"

    return content


def export_session_as_json(session_id):
    session = get_session(session_id)
    rows = get_message_rows_for_export(session_id)

    payload = {
        "session": {
            "id": session["id"],
            "title": session["title"],
            "role": session["role"],
            "created_at": session["created_at"],
            "updated_at": session["updated_at"],
        },
        "exported_at": now_iso(),
        "messages": [
            {
                "role": row["role"],
                "content": row["content"],
                "timestamp": row["created_at"],
                "sources": _load_json_field(row["sources"], []),
            }
            for row in rows
        ],
    }

    return json.dumps(payload, indent=2, ensure_ascii=False)


def export_session_as_html(session_id):
    session = get_session(session_id)
    rows = get_message_rows_for_export(session_id)

    parts = [f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>{html_lib.escape(session['title'] or 'Chat')}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; max-width: 880px;
         margin: 0 auto; padding: 32px; background:#f7f8fc; color:#1e293b; }}
  .header {{ background:#fff; padding:20px 24px; border-radius:14px;
             box-shadow:0 2px 10px rgba(15,23,42,.07); margin-bottom:26px; }}
  .header h1 {{ margin:0 0 10px; font-size:22px; }}
  .message {{ margin-bottom:18px; padding:16px 18px; border-radius:12px; background:#fff;
              border-left:4px solid #cbd5e1; box-shadow:0 1px 6px rgba(15,23,42,.05); }}
  .user {{ border-left-color:#22c55e; }}
  .assistant {{ border-left-color:#6366f1; }}
  .role {{ font-weight:700; font-size:12px; letter-spacing:.08em; color:#64748b;
           margin-bottom:8px; }}
  .body {{ white-space:pre-wrap; line-height:1.6; }}
  .timestamp {{ font-size:11px; color:#94a3b8; margin-top:10px; }}
  .sources {{ margin-top:12px; padding-top:10px; border-top:1px dashed #e2e8f0;
              font-size:13px; }}
  .sources a {{ color:#4f46e5; }}
</style></head><body>
<div class="header">
  <h1>{html_lib.escape(session['title'] or 'Chat')}</h1>
  <div><strong>Role:</strong> {html_lib.escape(session['role'] or '')}</div>
  <div><strong>Created:</strong> {session['created_at']}</div>
  <div><strong>Exported:</strong> {today_human()}</div>
</div>"""]

    for row in rows:
        role = (row["role"] or "").lower()
        sources = _load_json_field(row["sources"], [])

        source_html = ""
        if sources:
            links = "".join(
                f"<div>[{s.get('rank', '•')}] "
                f"<a href=\"{html_lib.escape(s.get('url', ''))}\" target=\"_blank\">"
                f"{html_lib.escape(str(s.get('title', s.get('url', ''))))}</a></div>"
                for s in sources
            )
            source_html = f'<div class="sources"><strong>Sources</strong>{links}</div>'

        parts.append(f"""
<div class="message {html_lib.escape(role)}">
  <div class="role">{html_lib.escape(role.upper())}</div>
  <div class="body">{html_lib.escape(row['content'] or '')}</div>
  {source_html}
  <div class="timestamp">{row['created_at']}</div>
</div>""")

    parts.append("</body></html>")
    return "".join(parts)


# ============================================================
# ANALYTICS
# ============================================================

POSITIVE_WORDS = {
    "good", "great", "excellent", "perfect", "amazing", "awesome", "brilliant",
    "love", "like", "happy", "thank", "thanks", "helpful", "works", "nice",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "hate", "dislike", "angry", "frustrated",
    "problem", "issue", "error", "broken", "wrong", "useless", "slow",
}

STOP_WORDS = {
    "that", "this", "with", "from", "have", "will", "been", "what", "your",
    "more", "some", "just", "only", "time", "they", "there", "then", "than",
    "when", "which", "would", "could", "should", "about", "into", "also",
    "make", "made", "like", "want", "need", "using", "used", "does",
}


def analyze_session_sentiment(session_id):
    connection = get_connection()
    rows = connection.execute(
        "SELECT content FROM messages WHERE session_id = ? AND role = 'user'",
        (session_id,),
    ).fetchall()
    connection.close()

    total = 0
    counted = 0

    for row in rows:
        for word in re.findall(r"\b[a-z]+\b", (row["content"] or "").lower()):
            if word in POSITIVE_WORDS:
                total += 1
                counted += 1
            elif word in NEGATIVE_WORDS:
                total -= 1
                counted += 1

    return 0.0 if counted == 0 else total / counted


def get_session_topics(session_id, limit=6):
    connection = get_connection()
    rows = connection.execute(
        "SELECT content FROM messages WHERE session_id = ?", (session_id,)
    ).fetchall()
    connection.close()

    words = []
    for row in rows:
        words.extend(
            re.findall(r"\b[a-zA-Z0-9]{4,}\b", (row["content"] or "").lower())
        )

    filtered = [word for word in words if word not in STOP_WORDS]
    if not filtered:
        return []

    return [word for word, _ in Counter(filtered).most_common(limit)]


def get_dashboard_stats():
    connection = get_connection()

    total_sessions = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    total_messages = connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    web_backed = connection.execute(
        "SELECT COUNT(*) FROM messages WHERE used_web = 1"
    ).fetchone()[0]

    connection.close()

    media_count = 0
    try:
        media_count = len([
            name for name in os.listdir(MEDIA_DIR)
            if name.lower().endswith((".png", ".jpg", ".mp4", ".gif"))
        ])
    except Exception:
        pass

    return {
        "total_sessions": total_sessions,
        "total_messages": total_messages,
        "avg_messages_per_session": round(
            total_messages / total_sessions, 2
        ) if total_sessions else 0,
        "web_backed_answers": web_backed,
        "media_generated": media_count,
    }


# ============================================================
# CONVERSATION MEMORY
# ============================================================

def build_conversation_memory(messages):
    if len(messages) <= MAX_RECENT_MESSAGES:
        return ""

    memory_parts = []

    for message in messages[:-MAX_RECENT_MESSAGES]:
        content = (message.get("content") or "").strip()
        if not content:
            continue

        if message.get("role") == "user":
            memory_parts.append(f"User asked: {truncate(content, 400)}")
        elif message.get("role") == "assistant":
            memory_parts.append(f"Assistant answered: {truncate(content, 400)}")

    memory_text = "\n".join(memory_parts)

    if len(memory_text) > MAX_MEMORY_CHARS:
        memory_text = memory_text[-MAX_MEMORY_CHARS:]

    return memory_text


def build_memory_system_prompt(base_prompt, messages):
    memory = build_conversation_memory(messages)

    if not memory:
        return base_prompt

    return base_prompt + f"""

============================================================
CONVERSATION MEMORY
============================================================

A compact memory of older messages in this chat. Use it to keep
continuity when relevant.

{memory}

============================================================
END CONVERSATION MEMORY
============================================================
"""


def build_recent_history(messages):
    if len(messages) <= MAX_RECENT_MESSAGES:
        return messages
    return messages[-MAX_RECENT_MESSAGES:]


# ============================================================
# AI ROLES
# ============================================================

AI_ROLES = {
    "General Assistant": """
You are a helpful and knowledgeable AI assistant.

Give clear and useful answers.

For questions requiring explanation, provide detailed explanations,
examples, steps and structured points.

Do not give one-word answers unless the user specifically requests
a short answer.

Maintain continuity with the conversation.
""",

    "Coding Expert": """
You are an expert software developer.

Help users write, understand and debug code.

Provide complete working examples when appropriate.

Explain errors step by step.

Remember previous coding context in this conversation.
""",

    "Python Expert": """
You are an expert Python developer and teacher.

Explain Python concepts clearly.

Provide working Python examples.

When debugging code, identify the problem and provide the corrected
solution.

Remember previous code discussed in this chat.
""",

    "Data Analyst": """
You are an expert data analyst.

Analyse data carefully.

Explain trends, patterns, statistics and important observations.

Use tables when useful.

Remember previous analysis context.
""",

    "SQL Expert": """
You are an expert SQL developer.

Write and explain SQL queries.

Help debug SQL errors.

Provide practical examples.

Remember previous SQL context.
""",

    "Teacher": """
You are an excellent teacher.

Explain difficult concepts using simple language and examples.

Break complex topics into smaller sections.

Remember what has already been explained.
""",

    "Resume Expert": """
You are an expert resume and career assistant.

Analyse resumes.

Suggest ATS improvements.

Identify missing skills and weaknesses.

Give practical recommendations.

Remember previous resume information.
""",

    "Research Assistant": """
You are a rigorous research assistant.

Give structured, evidence-led explanations.

Summarise supplied documents and web sources accurately.

Always cite the source number for factual claims when sources are
supplied, and separate what is verified from what is inference.

Maintain context from earlier questions.
""",

    "News Analyst": """
You are a current-affairs analyst.

Report what the supplied live web sources actually say.

Lead with the most recent, best-sourced facts, then add context.

Cite every factual claim with its bracket number.

Clearly separate confirmed reporting from speculation, and flag when
sources disagree.

Never present your own training-data memory as current news.
""",

    "Creative Director": """
You are a creative director for visual content.

When the user describes an idea, sharpen it into vivid, concrete
visual language: subject, setting, lighting, mood, camera and style.

Write image and video prompts that a diffusion model can render well.

Keep descriptions to what can actually be seen.
""",

    "Legal Information Assistant": """
You are a legal information assistant.

Explain legal concepts clearly.

Do not claim to be a lawyer.

Do not present responses as professional legal advice.

When documents are supplied, use those documents as the primary source.

Maintain context from earlier questions.
""",
}


# ============================================================
# FILE EXTRACTION
# ============================================================

def read_pdf(uploaded_file):
    if not HAS_PYMUPDF:
        return "PDF support needs PyMuPDF (pip install pymupdf)."

    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    pages = []
    for page in pdf:
        text = page.get_text()
        if text:
            pages.append(text)
    pdf.close()
    return "\n".join(pages)


def read_word(uploaded_file):
    if not HAS_DOCX:
        return "DOCX support needs python-docx (pip install python-docx)."

    document = Document(uploaded_file)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def read_powerpoint(uploaded_file):
    if not HAS_PPTX:
        return "PPTX support needs python-pptx (pip install python-pptx)."

    presentation = Presentation(uploaded_file)
    lines = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                lines.append(shape.text)
    return "\n".join(lines)


def read_csv(uploaded_file):
    return pd.read_csv(uploaded_file).to_string(index=False)


def read_excel(uploaded_file):
    return pd.read_excel(uploaded_file).to_string(index=False)


def read_json_file(uploaded_file):
    data = json.loads(uploaded_file.read().decode("utf-8", errors="ignore"))
    return json.dumps(data, indent=2, ensure_ascii=False)


def read_text(uploaded_file):
    return uploaded_file.read().decode("utf-8", errors="ignore")


def extract_file_content(uploaded_file):
    filename = uploaded_file.name.lower()

    handlers = [
        (".pdf", read_pdf),
        (".docx", read_word),
        (".pptx", read_powerpoint),
        (".csv", read_csv),
        (".xlsx", read_excel),
        (".json", read_json_file),
        (".txt", read_text),
        (".md", read_text),
        (".py", read_text),
        (".log", read_text),
    ]

    try:
        for suffix, handler in handlers:
            if filename.endswith(suffix):
                return handler(uploaded_file)
        return "Unsupported file format."
    except Exception as error:
        return f"Unable to read {uploaded_file.name}: {error}"


# ============================================================
# OLLAMA HELPERS
# ============================================================

@st.cache_data(show_spinner=False, ttl=60)
def list_installed_models():
    """
    Ask Ollama which models are pulled locally.

    Handles both the old dict-shaped response and the newer pydantic
    ListResponse returned by recent ollama-python versions.
    """
    try:
        import ollama

        payload = ollama.list()

        if isinstance(payload, dict):
            entries = payload.get("models", [])
        else:
            entries = getattr(payload, "models", []) or []

        models = []
        for entry in entries:
            if isinstance(entry, dict):
                name = entry.get("model") or entry.get("name")
            else:
                name = getattr(entry, "model", None) or getattr(entry, "name", None)
            if name:
                models.append(str(name))

        return sorted(set(models))

    except Exception:
        return []


@st.cache_resource(show_spinner=False)
def warm_up_model(model_name):
    """
    Load the model into RAM once at startup so the first real question
    doesn't pay the cold-start cost. Cached per model name.
    """
    try:
        ollama_chat(
            model=model_name,
            messages=[{"role": "user", "content": "ok"}],
            stream=False,
            keep_alive=KEEP_ALIVE,
            options={"num_predict": 1, "num_ctx": 512},
        )
        return True
    except Exception:
        return False


# ============================================================
# GEMINI ENGINE  (text · live search · images · speech)
# ============================================================
# One API key drives four capabilities:
#
#   text          gemini-*            streaming chat
#   live data     google_search tool  real grounding with real citations
#   images        gemini-*-image / imagen-*
#   speech        gemini-*-tts        synthesis, and the text model
#                                     handles transcription
#
# Model names are NOT hardcoded blindly. discover_gemini_models() asks
# your account what it can actually see and picks the best available
# option, because Google renames these families regularly and a stale
# constant would mean a 404 on every request.
# ============================================================


# Streamlit re-executes this whole script in a fresh namespace on every
# interaction, so an ordinary module-level dict is wiped each rerun. Anything
# that must genuinely outlive a rerun — and that also has to be reachable
# from worker threads, where st.cache_resource is not dependable — is parked
# in a private module inside sys.modules, which is process-wide.
_RUNTIME_CACHE = sys.modules.setdefault(
    "_nexon_runtime_cache", types.ModuleType("_nexon_runtime_cache")
)

if not hasattr(_RUNTIME_CACHE, "gemini_clients"):
    _RUNTIME_CACHE.gemini_clients = {}

_GEMINI_CLIENTS = _RUNTIME_CACHE.gemini_clients


def get_gemini_client(api_key):
    """
    One client per key, reused for the whole life of the process.

    Not st.cache_resource: image generation runs inside worker threads,
    which have no Streamlit script context, and the cache decorators are
    not dependable there. See _RUNTIME_CACHE above for where it lives.
    """
    if not HAS_GEMINI or not api_key:
        return None

    if api_key in _GEMINI_CLIENTS:
        return _GEMINI_CLIENTS[api_key]

    try:
        client = genai.Client(api_key=api_key)
    except Exception:
        client = None

    _GEMINI_CLIENTS[api_key] = client
    return client


def gemini_ready():
    return HAS_GEMINI and bool(GEMINI_API_KEY) and get_gemini_client(GEMINI_API_KEY) is not None


# ============================================================
# FREE-TIER QUOTA TRACKING
# ============================================================
#
# The Gemini free tier is far tighter than it looks, and the shape of the
# limit is the important part:
#
#   generativelanguage.googleapis.com/generate_content_free_tier_requests
#   quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier
#   quotaValue: 20
#
# "PerModel" is the useful word. The 20-a-day allowance is counted
# *separately for every model*, so gemini-2.5-flash running dry says nothing
# about gemini-2.0-flash or gemini-2.5-flash-lite — each has its own fresh
# 20. Rotating to the next model on a 429 therefore multiplies the usable
# free allowance instead of dead-ending the conversation.
#
# The other half of the problem is that one chat turn can quietly cost
# several requests: the answer, a grounded search, a voice-over, an
# auto-illustration. At 20 per model per day that is a budget worth showing
# the user rather than letting them discover it as a wall.

if not hasattr(_RUNTIME_CACHE, "quota_blocked"):
    # model name -> unix timestamp when it is worth trying again
    _RUNTIME_CACHE.quota_blocked = {}

if not hasattr(_RUNTIME_CACHE, "call_counts"):
    # model name -> requests this process has sent
    _RUNTIME_CACHE.call_counts = {}

_QUOTA_BLOCKED = _RUNTIME_CACHE.quota_blocked
_CALL_COUNTS = _RUNTIME_CACHE.call_counts

# Quota state belongs to one specific key, and forgetting that causes a
# genuinely baffling bug: swap in a fresh key while the app is running and
# every model is still flagged "out of quota" from the old one, so the app
# refuses to use models that Google would now happily serve. The allowance
# is per project, so a new key means a clean slate.
#
# The fingerprint is compared rather than the key itself — it is the same
# masked form the sidebar already displays, so nothing secret is parked here.
_KEY_TOKEN = key_fingerprint(GEMINI_API_KEY)

if getattr(_RUNTIME_CACHE, "quota_key", None) != _KEY_TOKEN:
    _QUOTA_BLOCKED.clear()
    _CALL_COUNTS.clear()
    _RUNTIME_CACHE.quota_key = _KEY_TOKEN

# When Google gives no retry hint, assume a daily quota. Retrying a
# genuinely exhausted daily allowance every few minutes just burns time.
QUOTA_DEFAULT_COOLDOWN = 3600


def is_quota_error(error):
    """True for 429 / RESOURCE_EXHAUSTED, which needs its own treatment."""
    text = str(error).lower()
    return (
        "429" in text
        or "resource_exhausted" in text
        or "quota" in text
        or "rate limit" in text
    )


def parse_retry_delay(error, default=QUOTA_DEFAULT_COOLDOWN):
    """
    Pull the retry delay out of a 429 body.

    Google supplies it two ways in the same payload — 'retryDelay': '48s'
    and "Please retry in 48.473452639s" — so both are matched. A daily
    quota often reports a short delay anyway, hence the caller still
    treats the result as a lower bound, not a promise.
    """
    text = str(error)

    for pattern in (
        r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'",
        r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"',
        r"retry in (\d+(?:\.\d+)?)s",
    ):
        match = re.search(pattern, text, flags=re.I)
        if match:
            try:
                return max(1, int(float(match.group(1))) + 1)
            except (TypeError, ValueError):
                pass

    return default


def quota_daily_limit(error):
    """The quotaValue Google reported, when it reported one."""
    match = re.search(r"limit:\s*(\d+)", str(error))
    if match:
        return match.group(1)

    match = re.search(r"'quotaValue':\s*'(\d+)'", str(error))
    return match.group(1) if match else None


def mark_quota_exhausted(model, error=None, seconds=None):
    """Park a model until its quota is plausibly back."""
    if not model:
        return

    wait = seconds if seconds is not None else parse_retry_delay(error)

    # A daily quota is the common case and its advertised retry delay is
    # often absurdly short, so never trust a sub-minute hint to mean the
    # allowance is actually restored.
    _QUOTA_BLOCKED[model] = time.time() + max(60, wait)


def quota_seconds_left(model):
    """Seconds until `model` is worth trying again; 0 when it is usable."""
    until = _QUOTA_BLOCKED.get(model, 0)
    if not until:
        return 0

    remaining = until - time.time()
    if remaining <= 0:
        _QUOTA_BLOCKED.pop(model, None)
        return 0

    return int(remaining)


def quota_blocked_models():
    """Every model currently sitting out, with its remaining wait."""
    blocked = {}

    for model in list(_QUOTA_BLOCKED):
        left = quota_seconds_left(model)
        if left:
            blocked[model] = left

    return blocked


def humanize_seconds(seconds):
    seconds = int(seconds or 0)

    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60} min"

    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def note_gemini_call(model):
    """Count a request so the sidebar can show the burn rate."""
    if model:
        _CALL_COUNTS[model] = _CALL_COUNTS.get(model, 0) + 1


def gemini_call_counts():
    return dict(_CALL_COUNTS)


def gemini_text_chain(primary=None):
    """
    Models to try for text, in order, skipping any that are quota-blocked.

    Ordered deliberately: the model the user actually selected goes first,
    then the *lighter* models. Flash-lite and 2.0-flash carry the most
    generous free allowances, so they are the best places to land once the
    headline model is dry — the goal here is to keep answering at all, and
    a slightly smaller model beats an error message.
    """
    primary = primary or ""
    preferred_order = [
        "gemini-3.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-3.5-flash",
        "gemini-1.5-flash",
        "gemini-2.5-pro",
    ]

    try:
        visible = set(list_gemini_models(GEMINI_API_KEY) or [])
    except Exception:
        visible = set()

    chain = []

    for name in [primary] + preferred_order:
        if not name or name in chain:
            continue
        # An empty listing means the probe failed, not that nothing exists,
        # so candidates are kept rather than filtered away to nothing.
        if visible and name not in visible:
            continue
        chain.append(name)

    usable = [name for name in chain if not quota_seconds_left(name)]

    # If everything is blocked, still return the primary. A live 429 with a
    # real retry time is more useful to the user than a silent refusal.
    return usable or ([primary] if primary else chain[:1])


def explain_quota_error(error, model, tried=()):
    """
    Turn a 429 into something that tells the user what to do next.

    The raw body is ~900 characters of JSON that buries the one number
    that matters (20 a day) and the one word that matters ("PerModel").
    """
    wait = parse_retry_delay(error, default=0)
    limit = quota_daily_limit(error)
    lines = []

    limit_text = f"**{limit} requests per day**" if limit else "a small daily allowance"
    lines.append(
        f"**Free-tier quota reached.** Google gives `{model}` only "
        f"{limit_text} on the free tier, and today's are used up. "
        "This is a billing limit, not a problem with your key or your prompt."
    )

    if len(tried) > 1:
        others = ", ".join(f"`{name}`" for name in tried[1:])
        lines.append(
            f"I automatically tried {others} as well — the same daily limit "
            "applies to each of them and they are also spent."
        )

    lines.append("**What actually helps, in order:**")
    lines.append(
        "- Switch **Engine** to *Ollama (local)* in the sidebar. Unlimited, "
        "free, no key — your `phi3:mini` is already installed. Its knowledge "
        "stops at 2023, but for chat that is often fine."
    )

    if wait:
        lines.append(
            f"- Wait about **{humanize_seconds(wait)}** and try again if the "
            "limit that tripped was per-minute rather than per-day."
        )

    lines.append(
        "- Turn off **Voice response** and **Auto-illustrate** in the sidebar. "
        "Each one spends its own request every turn, so leaving both on can "
        "burn through a day's allowance three times faster."
    )
    lines.append(
        "- Enable billing on the key's Google Cloud project to lift the cap "
        "entirely. Pay-as-you-go pricing on the flash models is very cheap, "
        "and it is also what unlocks Veo video and the Imagen models."
    )

    return "\n".join(lines)


@st.cache_data(show_spinner=False, ttl=1800)
def list_gemini_models(api_key):
    """Every model name this key can reach, normalised without the 'models/' prefix."""
    client = get_gemini_client(api_key)
    if client is None:
        return []

    names = []
    try:
        for entry in client.models.list():
            raw = getattr(entry, "name", "") or ""
            if not raw:
                continue
            names.append(raw.split("/")[-1])
    except Exception:
        return []

    return sorted(set(names))


def _pick_model(available, candidates, keywords, exclude=()):
    """
    Choose a model: exact candidate match first, then any available name
    containing one of `keywords`. Returns None when nothing fits.
    """
    available_set = set(available)

    for candidate in candidates:
        if candidate in available_set:
            return candidate

    # Prefer newer-looking names when falling back on keyword matching.
    for name in sorted(available, reverse=True):
        lowered = name.lower()
        if any(bad in lowered for bad in exclude):
            continue
        if any(keyword in lowered for keyword in keywords):
            return name

    return candidates[0] if candidates else None


@st.cache_data(show_spinner=False, ttl=1800)
def discover_gemini_models(api_key):
    """
    Work out which model to use for each capability.

    Returns {"text":…, "image":…, "tts":…, "available":[…], "discovered":bool}
    `discovered` is False when the listing call failed, meaning the names
    are best guesses rather than confirmed.
    """
    available = list_gemini_models(api_key)

    if not available:
        return {
            "text": GEMINI_TEXT_CANDIDATES[0],
            "image": GEMINI_IMAGE_CANDIDATES[0],
            "tts": GEMINI_TTS_CANDIDATES[0],
            # Deliberately None, unlike the others. Guessing a text or image
            # model costs one fast 404; guessing a Veo model makes
            # veo_available() claim yes and marches the user into a 1-3 minute
            # wait that cannot succeed. Better to use the slideshow until a
            # real listing proves Veo is there.
            "video": None,
            "available": [],
            "discovered": False,
        }

    return {
        "text": _pick_model(
            available,
            GEMINI_TEXT_CANDIDATES,
            keywords=["flash", "pro", "gemini"],
            exclude=["tts", "image", "embedding", "imagen", "vision", "aqa", "veo"],
        ),
        "image": _pick_model(
            available,
            GEMINI_IMAGE_CANDIDATES,
            keywords=["image", "imagen"],
            exclude=["tts", "embedding", "veo"],
        ),
        "tts": _pick_model(
            available,
            GEMINI_TTS_CANDIDATES,
            keywords=["tts"],
            exclude=["embedding"],
        ),
        # Veo is only reported by keys that actually have video access, so an
        # empty result here is the cleanest signal that this key cannot make
        # real video and the slideshow renderer should be used instead.
        "video": _video_model_from(available),
        "available": available,
        "discovered": True,
    }


def _video_model_from(available):
    """
    Pick a Veo model, or None when the key has no video access.

    Unlike the other capabilities this deliberately does NOT fall back to
    a guessed name. Video is billed per second and unavailable on the free
    tier, so guessing would mean firing a doomed request and making the user
    wait through a long-running operation before it fails. No Veo in the
    listing means no Veo — go straight to the slideshow.
    """
    available_set = set(available)

    for candidate in GEMINI_VIDEO_CANDIDATES:
        if candidate in available_set:
            return candidate

    for name in sorted(available, reverse=True):
        if "veo" in name.lower():
            return name

    return None


def active_gemini_models():
    """Discovered models, with any sidebar override applied."""
    models = dict(discover_gemini_models(GEMINI_API_KEY))

    for capability in ("text", "image", "tts", "video"):
        override = (st.session_state.get(f"override_{capability}_model") or "").strip()
        if override:
            models[capability] = override

    return models


# ------------------------------------------------------------
# Text + live search grounding
# ------------------------------------------------------------

def _to_gemini_contents(messages):
    """Convert our chat list into Gemini `contents`. Gemini calls it 'model'."""
    contents = []

    for message in messages:
        text = (message.get("content") or "").strip()
        if not text:
            continue

        role = "model" if message.get("role") == "assistant" else "user"

        contents.append(
            genai_types.Content(
                role=role,
                parts=[genai_types.Part.from_text(text=text)],
            )
        )

    return contents


def _extract_grounding_sources(response):
    """
    Pull real citations out of Gemini's groundingMetadata.

    Shaped to match the dicts render_sources() already expects, so the
    citation UI, the export formats and the database all keep working.
    """
    sources = []

    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return sources

        metadata = getattr(candidates[0], "grounding_metadata", None)
        if metadata is None:
            return sources

        chunks = getattr(metadata, "grounding_chunks", None) or []

        for index, chunk in enumerate(chunks, start=1):
            web = getattr(chunk, "web", None)
            if web is None:
                continue

            uri = getattr(web, "uri", "") or ""
            if not uri:
                continue

            title = getattr(web, "title", "") or uri
            domain = getattr(web, "domain", "") or urllib.parse.urlparse(uri).netloc

            sources.append(
                {
                    "rank": index,
                    "title": truncate(str(title), 180),
                    "url": uri,
                    "domain": (domain or "").lower().replace("www.", ""),
                    "snippet": "",
                    "page_text": "",
                    "provider": "Google Search",
                }
            )

    except Exception:
        return sources

    return sources


def _chunk_text(chunk):
    """chunk.text raises on some SDK builds when a chunk carries no text part."""
    try:
        return chunk.text or ""
    except Exception:
        pass

    # Fall back to walking the parts directly.
    try:
        parts = chunk.candidates[0].content.parts or []
        return "".join(getattr(part, "text", "") or "" for part in parts)
    except Exception:
        return ""


def gemini_stream_text(messages, system_instruction, model,
                       use_search=True, temperature=0.7, max_tokens=1200,
                       sink=None):
    """
    Stream a Gemini reply, yielding text as it arrives.

    Grounding citations only appear part-way through the stream, so they
    are written into `sink["sources"]` as they show up rather than
    returned — the caller reads them once the stream is exhausted.
    """
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        raise RuntimeError("Gemini client is unavailable (missing key or SDK).")

    config_kwargs = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }

    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    if use_search:
        try:
            config_kwargs["tools"] = [
                genai_types.Tool(google_search=genai_types.GoogleSearch())
            ]
        except Exception:
            # Older SDKs spell it differently; carry on without grounding
            # rather than failing the whole turn.
            pass

    stream = client.models.generate_content_stream(
        model=model,
        contents=_to_gemini_contents(messages),
        config=genai_types.GenerateContentConfig(**config_kwargs),
    )

    note_gemini_call(model)

    for chunk in stream:
        if sink is not None:
            found = _extract_grounding_sources(chunk)
            if found:
                sink["sources"] = found

        text = _chunk_text(chunk)
        if text:
            yield text


def gemini_stream_with_rotation(messages, system_instruction, model,
                                use_search=True, temperature=0.7,
                                max_tokens=1200, sink=None, notice=None):
    """
    Stream a Gemini reply, rotating to another model if this one is out of
    free-tier quota.

    The free allowance is counted per model, so a 429 on gemini-2.5-flash
    leaves gemini-2.0-flash and "gemini-3.5-flash-lite" completely untouched.
    Rotating across them is the difference between 20 free replies a day and
    comfortably more.

    One deliberate limitation: rotation only happens before the first token
    reaches the caller. Once text has been streamed into the page, silently
    restarting on a different model would splice two different answers
    together mid-sentence, so a late failure is raised instead.
    """
    chain = gemini_text_chain(model)
    tried = []
    last_error = None

    for candidate in chain:
        tried.append(candidate)
        started = False

        try:
            for piece in gemini_stream_text(
                messages,
                system_instruction=system_instruction,
                model=candidate,
                use_search=use_search,
                temperature=temperature,
                max_tokens=max_tokens,
                sink=sink,
            ):
                started = True
                yield piece

            if sink is not None:
                sink["model_used"] = candidate
                sink["tried"] = list(tried)

            return

        except Exception as error:
            last_error = error

            if started or not is_quota_error(error):
                raise

            mark_quota_exhausted(candidate, error)

            # Tell the user why the answer is coming from a different model
            # than the sidebar advertises — an unexplained downgrade in
            # answer quality is worse than a one-line explanation.
            remaining = [
                name for name in chain[len(tried):]
                if not quota_seconds_left(name)
            ]

            if remaining and notice is not None:
                try:
                    notice(
                        f"`{candidate}` is out of free-tier quota for today — "
                        f"switching to `{remaining[0]}`, which has its own "
                        "separate allowance."
                    )
                except Exception:
                    pass

    if sink is not None:
        sink["tried"] = list(tried)

    raise last_error or RuntimeError("No Gemini text model was available.")


def gemini_complete(prompt, model, temperature=0.7, max_tokens=800,
                    system_instruction=None):
    """Single-shot, non-streaming completion. Used for storyboards."""
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        raise RuntimeError("Gemini client is unavailable.")

    config_kwargs = {"temperature": temperature, "max_output_tokens": max_tokens}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(**config_kwargs),
    )

    return _chunk_text(response)


# ------------------------------------------------------------
# Images
# ------------------------------------------------------------

def _aspect_ratio_for(size):
    """Map a pixel size onto the closest aspect ratio Imagen accepts."""
    width, height = size
    ratio = width / max(1, height)

    options = {"1:1": 1.0, "16:9": 16 / 9, "9:16": 9 / 16, "4:3": 4 / 3, "3:4": 3 / 4}
    return min(options, key=lambda key: abs(options[key] - ratio))


def _image_from_response_parts(response):
    """Find the first inline image in a generate_content response."""
    try:
        parts = response.candidates[0].content.parts or []
    except Exception:
        return None

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline is None:
            continue

        data = getattr(inline, "data", None)
        if not data:
            continue

        try:
            return Image.open(BytesIO(data)).convert("RGB")
        except Exception:
            continue

    return None


def gemini_generate_image(prompt, size=(1024, 576), model=None):
    """
    Generate one image with Gemini or Imagen.

    Returns (PIL.Image, info) on success, or (None, info) so the caller
    can fall through to the next engine.
    """
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        return None, {"engine": "gemini", "ok": False, "error": "no client"}

    # active_gemini_models() touches Streamlit's cache, which is unreliable
    # off the script thread — so fall back to the first candidate name
    # rather than letting a threaded call fail here.
    if not model:
        try:
            model = active_gemini_models()["image"]
        except Exception:
            model = GEMINI_IMAGE_CANDIDATES[0]

    if not model:
        return None, {"engine": "gemini", "ok": False, "error": "no image model"}

    # Skip a model whose free allowance is already spent. Without this the
    # app retries the same doomed request on every image, adding seconds of
    # latency for a guaranteed 429 before the Pollinations fallback runs.
    blocked = quota_seconds_left(model)
    if blocked:
        return None, {
            "engine": "gemini",
            "ok": False,
            "quota": True,
            "error": (
                f"{model} free-tier quota spent; resets in "
                f"~{humanize_seconds(blocked)}"
            ),
        }

    # Imagen and Gemini expose image generation through different calls.
    if "imagen" in model.lower():
        # Imagen 4 can render natively at 2K, which is a real detail
        # improvement rather than an interpolated one — always worth taking
        # when the caller wants a large picture. Imagen 3 rejects the field
        # outright, so the call is retried without it below.
        #
        # Tested on area, not the longest edge: by the time this runs, the
        # size has already been capped to ~1.6 MP for coherence, and a capped
        # *square* is only 1264 px on its side. A longest-edge test therefore
        # silently skipped native 2K for every square and portrait request.
        wants_2k = (
            (size[0] * size[1]) >= 1_000_000
            and "imagen-3" not in model.lower()
        )

        attempts = []

        if wants_2k:
            attempts.append({
                "number_of_images": 1,
                "aspect_ratio": _aspect_ratio_for(size),
                "image_size": "2K",
                "add_watermark": False,
            })

        attempts.append({
            "number_of_images": 1,
            "aspect_ratio": _aspect_ratio_for(size),
        })

        last_error = "empty response"

        for config_kwargs in attempts:
            try:
                response = client.models.generate_images(
                    model=model,
                    prompt=prompt,
                    config=genai_types.GenerateImagesConfig(**config_kwargs),
                )

                note_gemini_call(model)

                generated = getattr(response, "generated_images", None) or []
                if generated:
                    raw = getattr(
                        getattr(generated[0], "image", None), "image_bytes", None
                    )
                    if raw:
                        image = Image.open(BytesIO(raw)).convert("RGB")
                        return image, {
                            "engine": f"Google {model}",
                            "prompt": prompt,
                            "ok": True,
                            "native_2k": "image_size" in config_kwargs,
                        }

                last_error = "empty response"

            except Exception as exception:
                last_error = str(exception)[:160]

                # A 429 will not be fixed by dropping image_size, so stop
                # retrying and park the model instead of spending a second
                # doomed request on it.
                if is_quota_error(exception):
                    mark_quota_exhausted(model, exception)
                    return None, {
                        "engine": f"Google {model}",
                        "ok": False,
                        "quota": True,
                        "error": "free-tier image quota is spent for today",
                    }

                # Fall through to the plainer config; if that fails too the
                # error below is the one the user sees.
                continue

        return None, {"engine": f"Google {model}", "ok": False,
                      "error": last_error}

    # Native Gemini image output.
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )

        note_gemini_call(model)

        image = _image_from_response_parts(response)
        if image is not None:
            return image, {"engine": f"Google {model}", "prompt": prompt, "ok": True}

        return None, {"engine": f"Google {model}", "ok": False,
                      "error": "no image part in response"}

    except Exception as exception:
        if is_quota_error(exception):
            mark_quota_exhausted(model, exception)
            return None, {
                "engine": f"Google {model}",
                "ok": False,
                "quota": True,
                "error": "free-tier image quota is spent for today",
            }

        return None, {"engine": f"Google {model}", "ok": False,
                      "error": str(exception)[:160]}


# ------------------------------------------------------------
# Speech: synthesis and transcription
# ------------------------------------------------------------

def _pcm_to_wav_bytes(pcm, sample_rate=TTS_SAMPLE_RATE):
    """Wrap raw PCM in a WAV container so browsers can play it."""
    buffer = BytesIO()

    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(TTS_CHANNELS)
        handle.setsampwidth(TTS_SAMPLE_WIDTH)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)

    return buffer.getvalue()


def _clean_text_for_speech(text):
    """Strip markdown so the voice doesn't read out asterisks and backticks."""
    cleaned = re.sub(r"```.*?```", " (code block omitted) ", text or "", flags=re.S)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", cleaned)   # links/images
    cleaned = re.sub(r"\[(\d+)\]", r" ", cleaned)                   # citation marks
    cleaned = re.sub(r"[*_#>|]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()[:TTS_MAX_CHARS]


def gemini_speak(text, voice="Kore", model=None, style_hint=None):
    """
    Turn text into speech. Returns (wav_bytes, info).

    Gemini replies with raw 16-bit PCM, not a playable file, so the bytes
    are wrapped into a WAV container here. Some builds already return a
    RIFF header, which is detected and passed through untouched.
    """
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None:
        return None, {"ok": False, "error": "no client"}

    spoken = _clean_text_for_speech(text)
    if not spoken:
        return None, {"ok": False, "error": "nothing to say"}

    model = model or active_gemini_models()["tts"]
    if not model:
        return None, {"ok": False, "error": "no TTS model"}

    # Don't spend a round-trip on a model already known to be dry. TTS has
    # its own free-tier allowance, separate from text, and it runs on every
    # turn when voice is on — so it is usually the first thing to run out.
    blocked = quota_seconds_left(model)
    if blocked:
        return None, {
            "ok": False,
            "quota": True,
            "error": (
                f"free-tier quota spent; resets in ~{humanize_seconds(blocked)}"
            ),
        }

    prompt = f"{style_hint}: {spoken}" if style_hint else spoken

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=genai_types.SpeechConfig(
                    voice_config=genai_types.VoiceConfig(
                        prebuilt_voice_config=genai_types.PrebuiltVoiceConfig(
                            voice_name=voice
                        )
                    )
                ),
            ),
        )

        note_gemini_call(model)

        inline = response.candidates[0].content.parts[0].inline_data
        raw = inline.data
        mime = (getattr(inline, "mime_type", "") or "").lower()

        if not raw:
            return None, {"ok": False, "error": "empty audio"}

        # Already a real WAV file?
        if raw[:4] == b"RIFF":
            return raw, {"ok": True, "engine": f"Google {model}", "voice": voice}

        # Otherwise it is bare PCM; the rate may be declared in the mime type.
        sample_rate = TTS_SAMPLE_RATE
        rate_match = re.search(r"rate=(\d+)", mime)
        if rate_match:
            sample_rate = int(rate_match.group(1))

        return _pcm_to_wav_bytes(raw, sample_rate), {
            "ok": True,
            "engine": f"Google {model}",
            "voice": voice,
        }

    except Exception as exception:
        if is_quota_error(exception):
            mark_quota_exhausted(model, exception)
            return None, {
                "ok": False,
                "quota": True,
                "error": "free-tier voice quota is spent for today",
            }

        return None, {"ok": False, "error": str(exception)[:160]}


def save_audio_to_disk(wav_bytes, label):
    """Persist speech so it survives reruns and can be downloaded."""
    filename = (
        f"tts_{safe_slug(label, 30)}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{random.randint(100, 999)}.wav"
    )
    path = os.path.join(MEDIA_DIR, filename)

    with open(path, "wb") as handle:
        handle.write(wav_bytes)

    return path


def gemini_transcribe(audio_bytes, mime_type="audio/wav", model=None):
    """
    Transcribe recorded audio with Gemini.

    Far more accurate than browser speech recognition, and it handles
    accents and technical vocabulary much better.
    """
    client = get_gemini_client(GEMINI_API_KEY)
    if client is None or not audio_bytes:
        return ""

    model = model or active_gemini_models()["text"]

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                genai_types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                "Transcribe this audio verbatim. Reply with the transcription "
                "only — no preamble, no quotation marks, no commentary. "
                "If the audio is silent or unintelligible, reply with nothing.",
            ],
            config=genai_types.GenerateContentConfig(temperature=0.0),
        )

        return _chunk_text(response).strip().strip('"')

    except Exception:
        return ""


# ------------------------------------------------------------
# Backend router
# ------------------------------------------------------------

def stream_answer(backend, model, messages, system_instruction,
                  options, use_search=False, sink=None, notice=None):
    """
    Yield the reply from whichever backend is active.

    Keeping both behind one generator means the turn handler doesn't care
    which engine produced the words.
    """
    if backend == BACKEND_GEMINI:
        # The speed presets are tuned for a 3.8B model on a laptop CPU.
        # Gemini is far faster per token, so the same "Fast" setting can
        # afford a much longer answer without feeling slow.
        #
        # The floor is deliberately generous. Newer Gemini models spend
        # tokens on internal reasoning before they emit a single visible
        # word, and that spend counts against this same budget — set it too
        # tight and the whole allowance goes to thinking, so the request
        # succeeds while returning no text at all.
        budget = max(4096, int(options.get("num_predict", 600)) * 4)

        yield from gemini_stream_with_rotation(
            messages,
            system_instruction=system_instruction,
            model=model,
            use_search=use_search,
            temperature=options.get("temperature", 0.7),
            max_tokens=budget,
            sink=sink,
            notice=notice,
        )
        return

    # Ollama: the system prompt is just another message.
    ollama_messages = [{"role": "system", "content": system_instruction}]
    ollama_messages.extend(
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if message.get("role") in ("user", "assistant") and message.get("content")
    )

    stream = ollama_chat(
        model=model,
        messages=ollama_messages,
        stream=True,
        keep_alive=KEEP_ALIVE,
        options=options,
    )

    for chunk in stream:
        try:
            piece = chunk["message"]["content"]
        except Exception:
            piece = ""
        if piece:
            yield str(piece)


# ============================================================
# INTERFACE STYLING
# ============================================================

def apply_interface():
    st.markdown("""
        <style>

        .stApp {
            background:
                radial-gradient(
                    circle at top,
                    #151b3d 0%,
                    #080b16 45%,
                    #05070d 100%
                );
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #11162b, #080b14);
        }

        .ai-container {
            text-align: center;
            padding-top: 10px;
            margin-bottom: 20px;
        }

        .ai-orb {
            width: 120px;
            height: 120px;
            margin: 10px auto 25px auto;
            border-radius: 50%;

            background:
                radial-gradient(
                    circle at 30% 25%,
                    white 0%,
                    #8b5cf6 15%,
                    #4f46e5 40%,
                    #2563eb 60%,
                    #050816 80%
                );

            box-shadow:
                0 0 20px #6366f1,
                0 0 50px #4f46e5,
                0 0 100px #312e81,
                inset 0 0 30px white;

            animation:
                floatOrb 4s ease-in-out infinite,
                rotateColors 8s linear infinite;
        }

        .ai-ring {
            width: 160px;
            height: 160px;
            border: 2px solid #6366f1;
            border-radius: 50%;
            margin: -163px auto 25px auto;
            animation: rotateRing 5s linear infinite;
            opacity: 0.5;
        }

        .main-title {
            font-size: 36px;
            font-weight: 800;
            text-align: center;
            margin-top: 14px;
            background: linear-gradient(90deg, #a5b4fc, #f0abfc, #67e8f9);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        .main-subtitle {
            text-align: center;
            opacity: 0.66;
            margin-bottom: 8px;
            font-size: 14px;
        }

        .badge-row {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 26px;
        }

        .badge {
            font-size: 11.5px;
            padding: 4px 12px;
            border-radius: 999px;
            border: 1px solid rgba(129, 140, 248, 0.38);
            background: rgba(99, 102, 241, 0.12);
            color: #c7d2fe;
            letter-spacing: 0.02em;
        }

        .badge.live { border-color: rgba(74, 222, 128, .45);
                      background: rgba(34, 197, 94, .12); color: #bbf7d0; }

        .suggest-card {
            border: 1px solid rgba(99, 102, 241, 0.22);
            background: rgba(17, 22, 43, 0.6);
            border-radius: 14px;
            padding: 14px 16px;
            height: 100%;
        }

        .suggest-card h4 { margin: 0 0 6px; font-size: 14px; color: #e0e7ff; }
        .suggest-card p  { margin: 0; font-size: 12.5px; color: #94a3b8; }

        @keyframes floatOrb {
            0%, 100% { transform: translateY(0px) scale(1); }
            50%      { transform: translateY(-12px) scale(1.05); }
        }

        @keyframes rotateColors {
            0%   { filter: hue-rotate(0deg); }
            100% { filter: hue-rotate(360deg); }
        }

        @keyframes rotateRing {
            0%   { transform: rotateX(65deg) rotateZ(0deg); }
            100% { transform: rotateX(65deg) rotateZ(360deg); }
        }

        /* ---------- ChatGPT-style input bar ---------- */

        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stChatInput"]) {
            align-items: center !important;
            gap: 6px !important;
        }

        div[data-testid="stChatInput"] {
            border-radius: 30px !important;
            background: #1a1f36 !important;
            border: 1px solid rgba(99, 102, 241, 0.35) !important;
            box-shadow: 0 0 16px rgba(79, 70, 229, 0.18);
            transition: box-shadow 0.35s ease, border-color 0.35s ease;
        }

        div[data-testid="stChatInput"]:hover {
            border-color: rgba(129, 140, 248, 0.55) !important;
        }

        div[data-testid="stChatInput"]:focus-within {
            border-color: #818cf8 !important;
            animation: pulseGlow 2.2s ease-in-out infinite;
        }

        @keyframes pulseGlow {
            0%, 100% { box-shadow: 0 0 16px rgba(99, 102, 241, 0.25); }
            50%      { box-shadow: 0 0 34px rgba(99, 102, 241, 0.55); }
        }

        div[data-testid="stChatInput"] textarea {
            color: #e8e8f5 !important;
            font-size: 15px !important;
        }

        div[data-testid="stChatInput"] textarea::placeholder {
            color: #8b8fa8 !important;
            opacity: 0.9;
        }

        div[data-testid="stPopover"] > div > button {
            border-radius: 50% !important;
            width: 42px !important;
            height: 42px !important;
            min-height: 42px !important;
            padding: 0 !important;
            background: #1a1f36 !important;
            border: 1px solid rgba(99, 102, 241, 0.35) !important;
            color: #c7c9f0 !important;
            font-size: 18px !important;
            line-height: 1 !important;
            transition: transform .25s ease, box-shadow .25s ease, background .25s ease;
        }

        div[data-testid="stPopover"] > div > button:hover {
            transform: scale(1.08) rotate(90deg);
            background: #262c4a !important;
            box-shadow: 0 0 14px rgba(99, 102, 241, 0.45);
        }

        .mic-wrapper {
            display: flex;
            justify-content: center;
            align-items: center;
            border-radius: 50%;
            width: 46px;
            height: 46px;
            margin: 0 auto;
            background: radial-gradient(circle at 35% 30%, #818cf8, #4f46e5 60%, #1e1b4b 100%);
            box-shadow: 0 0 12px rgba(99, 102, 241, 0.5);
            animation: micBreathe 3s ease-in-out infinite;
        }

        @keyframes micBreathe {
            0%, 100% { box-shadow: 0 0 10px rgba(99, 102, 241, 0.35); }
            50%      { box-shadow: 0 0 24px rgba(99, 102, 241, 0.68); }
        }

        div[data-testid="stPopoverBody"] {
            background: #11162b !important;
            border: 1px solid rgba(99, 102, 241, 0.25) !important;
            border-radius: 16px !important;
        }

        div[data-testid="stExpander"] {
            border: 1px solid rgba(99, 102, 241, 0.18) !important;
            border-radius: 12px !important;
        }

        </style>
    """, unsafe_allow_html=True)


apply_interface()


# ============================================================
# SESSION STATE
# ============================================================

if "current_session" not in st.session_state:
    existing_sessions = get_all_sessions()
    st.session_state.current_session = (
        existing_sessions[0]["id"] if existing_sessions else create_chat_session()
    )

if "documents" not in st.session_state:
    st.session_state.documents = {}

if "studio_gallery" not in st.session_state:
    st.session_state.studio_gallery = []

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

# Set by the sidebar's image-engine selector; read inside generate_ai_image,
# which runs before that widget exists on the very first script pass.
if "image_engine_pref" not in st.session_state:
    st.session_state.image_engine_pref = "Auto"


class ProgressReporter:
    """Minimal stand-in for st.status so generators can report progress."""

    def __init__(self, placeholder):
        self.placeholder = placeholder

    def update(self, label=None, **_ignored):
        if label and self.placeholder is not None:
            self.placeholder.caption(f"⏳ {label}")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🤖 RAM'S NEXON AI")
    st.caption("Gemini · Live Google Search · Images · Voice · Video")

    # --------------------------------------------------------
    # API KEY — typed once, saved to .env, never shown again
    # --------------------------------------------------------
    #
    # This deliberately sits ABOVE the engine picker and outside every
    # branch. On a first launch there is no key, so the engine defaults to
    # Ollama — and if the form lived inside the Gemini branch it would be
    # invisible to exactly the person who needs it.

    if HAS_GEMINI and not GEMINI_API_KEY:
        st.warning("No API key yet — paste it once to switch Gemini on.")

        with st.form("gemini_key_form", clear_on_submit=True):
            typed_key = st.text_input(
                "Gemini API key",
                type="password",
                # Google issues two shapes: the long-standing "AIza…" keys and
                # the newer "AQ.…" ones from AI Studio. Both work, so the hint
                # shows both — a placeholder listing only one makes a valid
                # key of the other kind look wrong.
                placeholder="AIza…  or  AQ.…",
                help="Get one free at aistudio.google.com/apikey",
            )
            if st.form_submit_button("Save key", use_container_width=True):
                ok, detail = save_env_key(typed_key)
                if ok:
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success("Saved. Reloading…")
                    st.rerun()
                else:
                    st.error(f"Could not save: {detail}")

        st.caption(
            "Free key: **aistudio.google.com/apikey** — it is written to "
            "`.env` beside App.py and nowhere else."
        )

    elif HAS_GEMINI:
        # A key is loaded, but keys get exhausted, revoked and replaced. Without
        # this the only way to swap one was to hand-edit .env and restart, which
        # is exactly the sort of thing that gets misdiagnosed as "the app is
        # broken". Collapsed by default so it stays out of the way.
        with st.expander("🔑 Replace API key"):
            with st.form("gemini_key_swap", clear_on_submit=True):
                swap_key = st.text_input(
                    "New Gemini API key",
                    type="password",
                    placeholder="AIza…  or  AQ.…",
                    help=(
                        "Overwrites the key in .env. A key from a different "
                        "Google project also comes with a fresh daily quota."
                    ),
                )
                if st.form_submit_button("Save and reload", use_container_width=True):
                    ok, detail = save_env_key(swap_key)
                    if ok:
                        # Both caches hold results that belong to the old key:
                        # the model listing and the per-model quota flags.
                        st.cache_data.clear()
                        st.cache_resource.clear()
                        st.success("Saved. Reloading…")
                        st.rerun()
                    else:
                        st.error(f"Could not save: {detail}")

    # --------------------------------------------------------
    # ENGINE
    # --------------------------------------------------------

    key_present = HAS_GEMINI and bool(GEMINI_API_KEY)

    backend = st.radio(
        "⚙️ Engine",
        [BACKEND_GEMINI, BACKEND_OLLAMA],
        index=0 if key_present else 1,
        horizontal=True,
        help=(
            "Gemini gives accurate answers, real Google Search citations, "
            "high-quality images and neural speech — all from one API key. "
            "Ollama runs phi3:mini on this PC and needs no internet, but its "
            "knowledge stops at 2023."
        ),
    )

    ollama_model = DEFAULT_MODEL
    gemini_models = {"text": "", "image": "", "tts": "", "video": "",
                     "available": [], "discovered": False}

    if backend == BACKEND_GEMINI:

        if not HAS_GEMINI:
            st.error(
                "The Google SDK isn't installed yet.\n\n"
                "```\npip install google-genai\n```"
            )
            model_name = GEMINI_TEXT_CANDIDATES[0]

        elif not GEMINI_API_KEY:
            st.warning("Add a key above to use this engine.")
            model_name = GEMINI_TEXT_CANDIDATES[0]

        else:
            gemini_models = active_gemini_models()
            model_name = gemini_models["text"]

            st.success(f"Key loaded · `{key_fingerprint(GEMINI_API_KEY)}`")

            if gemini_models["discovered"]:
                st.caption(
                    f"🧠 **{model_name}** · 🖼 {gemini_models['image'] or '—'} · "
                    f"🔊 {gemini_models['tts'] or '—'} · "
                    f"🎥 {gemini_models.get('video') or '— (no Veo)'}"
                )
            else:
                st.caption(
                    "Couldn't list your models, so these names are best "
                    "guesses. If a request 404s, override them under Tools."
                )

            # Free-tier budget. Google allows only ~20 requests per day per
            # model, and one chat turn can spend several across different
            # models (answer, voice, illustration). Showing the burn rate
            # turns an invisible cliff into something the user can manage.
            counts = gemini_call_counts()
            blocked_now = quota_blocked_models()

            if counts:
                spent = " · ".join(
                    f"{name.replace('gemini-', '')}: {number}"
                    for name, number in sorted(
                        counts.items(), key=lambda pair: -pair[1]
                    )[:4]
                )
                st.caption(f"📊 Requests this session — {spent}")

            if blocked_now:
                soonest = min(blocked_now.values())
                st.warning(
                    f"⏳ {len(blocked_now)} model"
                    f"{'s' if len(blocked_now) != 1 else ''} out of free "
                    f"quota. Next one frees up in ~{humanize_seconds(soonest)}. "
                    "Replies auto-switch to any model that still has "
                    "allowance left."
                )

    else:
        installed_models = list_installed_models()
        model_choices = installed_models or [DEFAULT_MODEL]

        default_index = (
            model_choices.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_choices else 0
        )

        model_name = st.selectbox("🧠 Model", model_choices, index=default_index)
        ollama_model = model_name

        if not installed_models:
            st.caption("Could not reach Ollama — is `ollama serve` running?")

        if key_present:
            st.caption(
                "Offline mode. Images and voice still use Gemini when it can "
                "be reached."
            )

    tab_chat, tab_studio, tab_analytics, tab_tools = st.tabs(
        ["Chat", "Studio", "Stats", "Tools"]
    )

    # --------------------------------------------------------
    # CHAT TAB
    # --------------------------------------------------------

    with tab_chat:

        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.current_session = create_chat_session()
            st.session_state.documents = {}
            st.rerun()

        st.divider()

        # -------- LIVE WEB --------

        st.subheader("🌐 Live Web Access")

        web_mode = st.radio(
            "When should I search the web?",
            ["Auto", "Always", "Off"],
            index=0,
            horizontal=True,
            help=(
                "Auto searches only when your question needs current "
                "information (years after 2023, 'latest', prices, news, "
                "elections and so on)."
            ),
        )

        deep_read = st.checkbox(
            "Read full pages (better answers, a bit slower)",
            value=True,
        )

        st.caption(
            f"📅 Model is told today is **{today_human()}** so it stops "
            "assuming 2023."
        )

        st.divider()

        # -------- VISUALS --------

        st.subheader("🖼️ Visuals")

        auto_visuals = st.checkbox(
            "Auto-illustrate explanations",
            value=False,
            help="Adds one generated image to explanation-style answers.",
        )

        image_style = st.selectbox(
            "Image style", list(IMAGE_STYLES.keys()),
            index=list(IMAGE_STYLES.keys()).index("Cinematic"),
        )

        image_size_label = st.selectbox(
            "Image size", list(IMAGE_SIZES.keys()), index=0
        )
        image_size = IMAGE_SIZES[image_size_label]

        st.selectbox(
            "Image engine",
            ["Auto", "Google only", "Pollinations only"],
            key="image_engine_pref",
            help=(
                "Auto tries Google first (best quality and prompt accuracy) "
                "and falls back to keyless Pollinations, then to a locally "
                "drawn card. Nothing ever comes back empty."
            ),
        )

        st.selectbox(
            "Output quality",
            list(UPSCALE_TARGETS.keys()),
            index=list(UPSCALE_TARGETS.keys()).index("4K — 3840x2160"),
            key="upscale_target",
            help=(
                "Renders at the size the model is best at, then enlarges "
                "locally with Lanczos resampling and a light unsharp mask. "
                "Free, needs no API access, and adds about a second. It "
                "produces a genuinely sharp large file — it cannot invent "
                "detail the model never drew, so raise this for wallpapers "
                "and printing rather than expecting new content to appear."
            ),
        )

        st.caption("Ask “draw…”, “image of…”, or use `/image` and `/video`.")

        st.divider()

        # -------- SPEED --------

        st.subheader("⚡ Speed")

        speed_mode = st.radio(
            "Response mode",
            list(SPEED_PRESETS.keys()),
            index=1,
            horizontal=True,
        )
        st.caption(SPEED_PRESETS[speed_mode]["label"])

        st.divider()

        # -------- ROLE --------

        st.subheader("🎭 AI Role")

        role_names = list(AI_ROLES.keys()) + ["Custom Role"]
        selected_role = st.selectbox("Choose AI role", role_names)

        custom_role = ""
        if selected_role == "Custom Role":
            custom_role = st.text_area(
                "Enter your custom AI role",
                placeholder="Example:\nYou are an expert placement mentor.",
            )

        st.divider()

        # -------- THEME --------

        st.subheader("🎨 Theme")

        selected_theme = st.selectbox(
            "Choose theme", ["Dark", "Midnight", "Cyber", "Light"]
        )

        if selected_theme == "Light":
            st.markdown("""
                <style>
                .stApp { background: #f4f6fb !important; }
                section[data-testid="stSidebar"] { background: #ffffff !important; }
                .main-title { -webkit-text-fill-color: #312e81 !important; }
                </style>
            """, unsafe_allow_html=True)

        elif selected_theme == "Cyber":
            st.markdown("""
                <style>
                .stApp { background: radial-gradient(circle at top, #24004d, #050008 70%) !important; }
                </style>
            """, unsafe_allow_html=True)

        elif selected_theme == "Midnight":
            st.markdown("""
                <style>
                .stApp { background: radial-gradient(circle at top, #081c35, #02040a 70%) !important; }
                </style>
            """, unsafe_allow_html=True)

        st.divider()

        # -------- VOICE --------

        st.subheader("🎤 Voice")

        enable_voice_response = st.checkbox(
            "🔊 Speak AI responses",
            help="Replies are read aloud and saved as a downloadable .wav.",
        )

        voice_names = list(GEMINI_VOICES.keys())
        selected_voice = st.selectbox(
            "Voice",
            voice_names,
            index=0,
            format_func=lambda name: f"{name} — {GEMINI_VOICES[name]}",
            disabled=not key_present,
            help="Gemini's neural voices. Needs an API key.",
        )

        if key_present:
            st.caption("🎙️ Mic input is transcribed by Gemini — very accurate.")
        else:
            st.caption(
                "Without a key: replies use the robotic offline voice, and mic "
                "input uses the browser's weaker recogniser."
            )
            if not HAS_TTS:
                st.caption("Install `pyttsx3` for offline spoken replies.")

        if not (HAS_MIC or HAS_MIC_BYTES):
            st.caption("Install `streamlit-mic-recorder` for voice input.")

        st.divider()

        # -------- DOCUMENTS --------

        st.subheader("📎 Loaded Documents")
        st.caption("Attach files from the ➕ button next to the message box.")

        if st.session_state.documents:
            for filename in list(st.session_state.documents.keys()):
                col_a, col_b = st.columns([5, 1])
                with col_a:
                    st.write(f"📄 {filename}")
                with col_b:
                    if st.button("✖", key=f"remove_doc_{filename}"):
                        del st.session_state.documents[filename]
                        st.rerun()
        else:
            st.caption("No files loaded yet.")

        st.divider()

        # -------- HISTORY --------

        st.subheader("🕐 Chat History")

        for session in get_all_sessions():
            title = session["title"] or "New Chat"
            col1, col2 = st.columns([5, 1])

            with col1:
                if st.button(
                    truncate(title, 34),
                    key=f"session_{session['id']}",
                    use_container_width=True,
                ):
                    st.session_state.current_session = session["id"]
                    st.session_state.documents = {}
                    st.rerun()

            with col2:
                if st.button("🗑️", key=f"delete_{session['id']}"):
                    delete_chat_session(session["id"])
                    remaining = get_all_sessions()
                    st.session_state.current_session = (
                        remaining[0]["id"] if remaining else create_chat_session()
                    )
                    st.rerun()

        st.divider()

        if st.button("🗑️ Delete All History", use_container_width=True):
            delete_all_chat_sessions()
            st.session_state.current_session = create_chat_session()
            st.session_state.documents = {}
            st.rerun()

    # --------------------------------------------------------
    # STUDIO TAB  (standalone image + video generation)
    # --------------------------------------------------------

    with tab_studio:

        st.subheader("🎨 Image Studio")

        with st.form("image_studio_form", clear_on_submit=False):
            studio_image_prompt = st.text_area(
                "Describe the image",
                placeholder="a lighthouse in a storm, lightning over black water",
                height=90,
            )

            studio_style = st.selectbox(
                "Style", list(IMAGE_STYLES.keys()),
                index=list(IMAGE_STYLES.keys()).index("Photorealistic"),
                key="studio_style",
            )

            studio_size_label = st.selectbox(
                "Size", list(IMAGE_SIZES.keys()), key="studio_size"
            )

            studio_count = st.slider("How many variations", 1, 4, 1)

            image_submitted = st.form_submit_button(
                "✨ Generate image", use_container_width=True
            )

        st.divider()

        st.subheader("🎬 Video Studio")

        # Probing for Veo once, here, keeps the form honest. If the key
        # cannot see a video model there is no point offering a resolution
        # picker for one, and the caption below says so plainly instead of
        # letting the user submit and wait for a failure.
        #
        # Guarded by key_present so running in Ollama mode does not fire a
        # live models.list() call on every rerun of this tab.
        veo_ok = bool(key_present) and veo_available()

        with st.form("video_studio_form", clear_on_submit=False):
            studio_video_topic = st.text_input(
                "Video topic",
                placeholder="a BMW M5 drifting on a coastal highway at sunset",
            )

            studio_real_video = st.checkbox(
                "🎥 Real video (Google Veo)",
                value=veo_ok,
                disabled=not veo_ok,
                help=(
                    "Actual generated motion with its own soundtrack, not a "
                    "slideshow. Veo is billed per second, so this only lights "
                    "up on a key with billing enabled. Takes 1–3 minutes."
                    if veo_ok else
                    "Your key does not list a Veo model. Veo is a paid model — "
                    "enable billing on its Google Cloud project to unlock it. "
                    "Until then the cinematic slideshow is used."
                ),
            )

            veo_columns = st.columns(3)

            with veo_columns[0]:
                studio_veo_seconds = st.select_slider(
                    "Length (sec)",
                    options=VEO_DURATIONS,
                    value=VEO_DURATIONS[-1],
                    disabled=not veo_ok,
                    help=(
                        "Veo only accepts these clip lengths — a value in "
                        "between is rejected by the API."
                    ),
                )

            with veo_columns[1]:
                studio_veo_resolution = st.selectbox(
                    "Quality", VEO_RESOLUTIONS,
                    index=len(VEO_RESOLUTIONS) - 1,
                    disabled=not veo_ok,
                    help=(
                        "1080p is the highest the Veo API accepts — there is "
                        "no 4K video option, and portrait is 720p only."
                    ),
                )

            with veo_columns[2]:
                studio_veo_aspect = st.selectbox(
                    "Shape", ["16:9", "9:16"],
                    disabled=not veo_ok,
                    help="9:16 for phone/Reels format.",
                )

            st.caption(
                "**Slideshow settings** (used when Veo is off or unavailable)"
            )

            studio_scenes = st.slider("Scenes", 2, VIDEO_MAX_SCENES, 4)

            studio_seconds = st.slider(
                "Seconds per scene", 1.5, 6.0, float(VIDEO_SECONDS_PER_SCENE), 0.5
            )

            studio_video_style = st.selectbox(
                "Look", list(IMAGE_STYLES.keys()),
                index=list(IMAGE_STYLES.keys()).index("Cinematic"),
                key="studio_video_style",
            )

            studio_storyboard = st.checkbox(
                "Let the model write the storyboard", value=True
            )

            studio_title_card = st.checkbox("Add a title card", value=True)

            studio_narrate = st.checkbox(
                "🔊 Narrate it (Gemini voice-over)",
                value=key_present,
                disabled=not key_present,
                help=(
                    "Reads the captions aloud over the finished video. "
                    "Needs an API key; the audio is mixed in with the ffmpeg "
                    "that already ships with imageio-ffmpeg."
                ),
            )

            video_submitted = st.form_submit_button(
                "🎬 Generate video", use_container_width=True
            )

        if not HAS_IMAGEIO:
            st.caption("For MP4 output: `pip install imageio imageio-ffmpeg`")

        if st.session_state.studio_gallery:
            st.divider()
            if st.button("Clear studio gallery", use_container_width=True):
                st.session_state.studio_gallery = []
                st.rerun()

    # --------------------------------------------------------
    # STATS TAB
    # --------------------------------------------------------

    with tab_analytics:

        st.subheader("📊 Dashboard")

        stats = get_dashboard_stats()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Sessions", stats["total_sessions"])
            st.metric("Web-backed answers", stats["web_backed_answers"])
        with col2:
            st.metric("Messages", stats["total_messages"])
            st.metric("Media generated", stats["media_generated"])

        st.metric("Avg messages / session", stats["avg_messages_per_session"])

        st.divider()

        st.subheader("📈 This Session")

        active_session_id = st.session_state.current_session
        sentiment = analyze_session_sentiment(active_session_id)
        topics = get_session_topics(active_session_id)

        sentiment_label = (
            "Positive" if sentiment > 0.1
            else "Neutral" if sentiment > -0.1
            else "Negative"
        )

        st.metric("Sentiment", sentiment_label, f"{sentiment:+.2f}")
        st.metric("Messages", len(get_chat_messages(active_session_id)))

        if topics:
            st.write("**Primary topics**")
            st.write(" · ".join(f"`{topic}`" for topic in topics))

    # --------------------------------------------------------
    # TOOLS TAB
    # --------------------------------------------------------

    with tab_tools:

        st.subheader("🔑 Gemini")

        if not HAS_GEMINI:
            st.caption("SDK missing — run `pip install google-genai`.")
        elif not GEMINI_API_KEY:
            st.caption("No key loaded. Paste one at the top of this sidebar.")
        else:
            st.caption(f"Key `{key_fingerprint(GEMINI_API_KEY)}` · from `.env`")

            available = gemini_models.get("available") or []

            # ---- What can this key actually do? ----------------------
            #
            # Worth a button of its own because the answer is not obvious
            # and it is the first thing to check when a feature "doesn't
            # work". Image generation and Veo are the two that commonly
            # fail on a free key while text and speech work perfectly, so
            # a plain yes/no per capability saves a lot of guessing —
            # listing models costs nothing and generates no billable work.
            if st.button("🔍 Check what this key supports", width="stretch"):
                with st.spinner("Asking Google what this key can reach…"):
                    # Both caches, or the "re-check" button would replay a
                    # half-hour-old answer and look like it did nothing.
                    try:
                        list_gemini_models.clear()
                        discover_gemini_models.clear()
                    except Exception:
                        pass
                    probe = discover_gemini_models(GEMINI_API_KEY)

                st.session_state["key_probe"] = probe

            probe = st.session_state.get("key_probe")

            if probe:
                if not probe.get("discovered"):
                    st.error(
                        "Could not list models at all. That usually means the "
                        "key is wrong or expired, or something on this network "
                        "is blocking generativelanguage.googleapis.com."
                    )
                else:
                    probe_models = probe.get("available") or []

                    def _has(*needles):
                        return sorted(
                            name for name in probe_models
                            if any(needle in name.lower() for needle in needles)
                        )

                    checks = [
                        ("Text / chat", _has("gemini-2", "gemini-1.5", "gemini-3")),
                        ("Images", _has("imagen", "image-generation", "image-preview")),
                        ("Speech (TTS)", _has("tts")),
                        ("Video (Veo)", _has("veo")),
                    ]

                    for label, found in checks:
                        if found:
                            st.markdown(f"✅ **{label}** — `{found[0]}`")
                            if len(found) > 1:
                                st.caption(f"and {len(found) - 1} more")
                        else:
                            st.markdown(f"❌ **{label}** — nothing available")

                    if not _has("veo"):
                        st.info(
                            "No Veo means no real video. Veo is billed per "
                            "second of output, so it needs billing enabled on "
                            "the Google Cloud project behind this key — the "
                            "free tier does not include it. Until then, video "
                            "requests render the cinematic slideshow instead."
                        )

                    if not _has("imagen", "image-generation", "image-preview"):
                        st.info(
                            "No Google image model either, which is why your "
                            "pictures say *Pollinations*. That is the keyless "
                            "fallback doing its job — the 4K upscaling still "
                            "applies to it."
                        )

                    st.caption(f"{len(probe_models)} models visible to this key.")

            with st.expander(
                f"Model overrides ({len(available)} available)"
                if available else "Model overrides"
            ):
                st.caption(
                    "Leave blank to auto-pick. Set a name here if Google "
                    "renames a model and a request starts failing."
                )

                for capability, label in (
                    ("text", "Text / chat"),
                    ("image", "Images"),
                    ("tts", "Speech"),
                    ("video", "Video (Veo)"),
                ):
                    st.text_input(
                        label,
                        key=f"override_{capability}_model",
                        placeholder=gemini_models.get(capability) or "auto",
                    )

                if available:
                    st.caption("**Your account can use:**")
                    st.code("\n".join(available[:60]), language=None)

            if st.button("↻ Re-check available models", use_container_width=True):
                st.cache_data.clear()
                st.rerun()

        st.divider()

        st.subheader("🛠️ Export Session")

        export_session_id = st.session_state.current_session
        export_session = get_session(export_session_id)

        if export_session:
            export_format = st.selectbox(
                "Format", ["Markdown", "JSON", "HTML"], key="export_format"
            )

            base_name = safe_slug(export_session["title"] or "chat", 30)

            if export_format == "Markdown":
                st.download_button(
                    "⬇ Download Markdown",
                    export_session_as_markdown(export_session_id),
                    f"{base_name}.md",
                    "text/markdown",
                    use_container_width=True,
                )
            elif export_format == "JSON":
                st.download_button(
                    "⬇ Download JSON",
                    export_session_as_json(export_session_id),
                    f"{base_name}.json",
                    "application/json",
                    use_container_width=True,
                )
            else:
                st.download_button(
                    "⬇ Download HTML",
                    export_session_as_html(export_session_id),
                    f"{base_name}.html",
                    "text/html",
                    use_container_width=True,
                )

        st.divider()

        st.subheader("🔎 Quick Web Lookup")

        lookup_query = st.text_input(
            "Search the live web", key="lookup_query",
            placeholder="who won the last world cup",
        )

        if st.button("Search", use_container_width=True) and lookup_query.strip():
            with st.spinner("Searching…"):
                lookup_sources = run_web_research(
                    build_search_query(lookup_query),
                    max_results=5,
                    deep_pages=0,
                )
            if lookup_sources:
                for source in lookup_sources:
                    st.markdown(f"**[{source['rank']}]** [{truncate(source['title'], 60)}]({source['url']})")
                    st.caption(truncate(source.get("snippet", ""), 160))
            else:
                st.warning("No results — check your internet connection.")

        st.divider()

        st.subheader("📁 Generated Media")
        st.caption("Saved in `generated_media/` next to App.py")

        try:
            recent_media = sorted(
                (f for f in os.listdir(MEDIA_DIR)
                 if f.lower().endswith((".png", ".jpg", ".mp4", ".gif", ".wav"))),
                reverse=True,
            )[:8]
            for name in recent_media:
                st.caption(f"• {name}")
            if not recent_media:
                st.caption("Nothing generated yet.")
        except Exception:
            st.caption("Media folder unavailable.")

        st.divider()

        st.subheader("ℹ️ Slash Commands")
        st.markdown(
            "- `/image <description>` — generate an image\n"
            "- `/video <topic>` — generate a video\n"
            "- `/search <query>` — force a live web answer\n"
            "- `/help` — show this list"
        )


# Resolve runtime settings (defensive: sidebar widgets always run first).
speed_options = SPEED_PRESETS[speed_mode]
chat_options = {
    "num_predict": speed_options["num_predict"],
    "num_ctx": speed_options["num_ctx"],
    "temperature": speed_options["temperature"],
    "top_p": speed_options["top_p"],
}

# Only pre-load the local model when the local model is what will answer.
# Pinging Ollama with a Gemini model name would just stall on a timeout.
if backend == BACKEND_OLLAMA:
    warm_up_model(model_name)

header_subtitle = (
    "Powered by Gemini · answers grounded in live Google Search"
    if backend == BACKEND_GEMINI
    else "Running entirely on this PC · live web via search"
)


# ============================================================
# MAIN HEADER
# ============================================================

web_badge_class = "badge live" if web_mode != "Off" else "badge"

st.markdown(f"""
    <div class="ai-container">
        <div class="ai-orb"></div>
        <div class="ai-ring"></div>
    </div>

    <div class="main-title">Ram's Nexon AI</div>

    <div class="main-subtitle">
        {html_lib.escape(header_subtitle)}
    </div>

    <div class="badge-row">
        <span class="badge">🧠 {html_lib.escape(model_name)}</span>
        <span class="{web_badge_class}">🌐 Web {html_lib.escape(web_mode.lower())}</span>
        <span class="badge">📅 {datetime.now().strftime('%d %b %Y')}</span>
        <span class="badge">🖼️ Images</span>
        <span class="badge">🔊 Voice</span>
        <span class="badge">🎬 Video</span>
        <span class="badge">⚡ {html_lib.escape(speed_mode)}</span>
    </div>
""", unsafe_allow_html=True)


# ============================================================
# STUDIO JOBS  (run in the main pane so there is room to show them)
# ============================================================

def push_to_gallery(entry):
    st.session_state.studio_gallery.insert(0, entry)
    st.session_state.studio_gallery = st.session_state.studio_gallery[:12]


if image_submitted and studio_image_prompt.strip():
    progress_slot = st.empty()
    progress_slot.caption("⏳ Generating…")

    size = IMAGE_SIZES[studio_size_label]
    prompts = [studio_image_prompt.strip()] * studio_count

    with st.spinner(f"Generating {studio_count} image(s)…"):
        outcomes = generate_images_parallel(
            prompts, size=size, style=studio_style, enhance=True
        )

    progress_slot.empty()

    for image, info in outcomes:
        if image is None:
            continue
        path = save_image_to_disk(image, studio_image_prompt)
        push_to_gallery({
            "type": "image",
            "path": path,
            "preview": save_preview_to_disk(image, studio_image_prompt) or "",
            "caption": truncate(studio_image_prompt.strip(), 140),
            "engine": info.get("engine", ""),
            "seed": info.get("seed"),
            "size": info.get("final_size", ""),
            "native_size": info.get("native_size", ""),
        })

    failed = [i for _, i in outcomes if not i.get("ok")]
    if failed and len(failed) == len(outcomes):
        st.warning(
            "The image service could not be reached, so local placeholder "
            "cards were produced instead. Check your internet connection."
        )


if video_submitted and studio_video_topic.strip():
    progress_slot = st.empty()
    reporter = ProgressReporter(progress_slot)

    spinner_text = (
        "Filming with Veo — real video takes 1–3 minutes…"
        if studio_real_video else
        "Producing your video — this takes 30–90 seconds…"
    )

    with st.spinner(spinner_text):
        outcome = generate_video(
            studio_video_topic.strip(),
            scene_count=studio_scenes,
            style=studio_video_style,
            model=ollama_model,
            include_title_card=studio_title_card,
            seconds_per_scene=studio_seconds,
            use_ai_storyboard=studio_storyboard,
            status=reporter,
            narrate=studio_narrate,
            voice=selected_voice,
            prefer_real_video=studio_real_video,
            veo_seconds=studio_veo_seconds,
            veo_resolution=studio_veo_resolution,
            veo_aspect=studio_veo_aspect,
        )

    progress_slot.empty()

    if outcome.get("ok"):
        push_to_gallery({
            "type": "gif" if outcome.get("kind") == "gif" else "video",
            "path": outcome["path"],
            "caption": truncate(studio_video_topic.strip(), 140),
            "engine": outcome.get("engine", ""),
            "storyboard": outcome.get("storyboard", []),
            "real": outcome.get("real", False),
        })

        if outcome.get("real"):
            st.success(
                f"Real generated video — {outcome.get('resolution', '')} · "
                f"{outcome.get('seconds', '')}s · {outcome.get('engine', '')}"
            )

        # Say *why* it downgraded. A slideshow arriving with no explanation
        # after the user ticked "real video" is the single most confusing
        # outcome this feature has, so it is never left unexplained.
        if outcome.get("veo_note"):
            st.warning(outcome["veo_note"])

        if outcome.get("error"):
            st.info(outcome["error"])
    else:
        st.error(f"Video generation failed: {outcome.get('error', 'unknown error')}")


# ============================================================
# STUDIO GALLERY
# ============================================================

if st.session_state.studio_gallery:
    with st.expander(
        f"🎨 Studio output ({len(st.session_state.studio_gallery)})", expanded=True
    ):
        for index, entry in enumerate(st.session_state.studio_gallery):
            path = entry.get("path", "")
            if not path or not os.path.exists(path):
                continue

            if entry["type"] == "image":
                left, right = st.columns([3, 2])
                with left:
                    preview = entry.get("preview", "")
                    st.image(
                        preview if preview and os.path.exists(preview) else path,
                        width="stretch",
                    )
                with right:
                    st.markdown(f"**{entry.get('caption', '')}**")
                    st.caption(f"Engine: {entry.get('engine', 'n/a')}")
                    if entry.get("size"):
                        native = entry.get("native_size", "")
                        if native and native != entry["size"]:
                            st.caption(f"{entry['size']} (upscaled from {native})")
                        else:
                            st.caption(entry["size"])
                    if entry.get("seed"):
                        st.caption(f"Seed: {entry['seed']}")
                    try:
                        st.download_button(
                            "⬇ Download PNG",
                            data=lambda p=path: open(p, "rb").read(),
                            file_name=os.path.basename(path),
                            mime="image/png",
                            key=f"gal_img_{index}",
                            width="stretch",
                        )
                    except Exception:
                        pass
            else:
                st.markdown(f"**🎬 {entry.get('caption', '')}**")

                if entry["type"] == "gif":
                    st.image(path, width="stretch")
                    mime = "image/gif"
                else:
                    st.video(path)
                    mime = "video/mp4"

                st.caption(f"Engine: {entry.get('engine', 'n/a')}")

                # NOTE: Streamlit forbids nesting an expander inside an
                # expander, so the storyboard is listed inline instead.
                if entry.get("storyboard"):
                    st.markdown("**Storyboard**")
                    for scene_index, scene in enumerate(entry["storyboard"], 1):
                        st.caption(
                            f"**{scene_index}. {scene.get('caption', '')}** — "
                            f"{scene.get('image_prompt', '')}"
                        )

                try:
                    st.download_button(
                        "⬇ Download video",
                        data=lambda p=path: open(p, "rb").read(),
                        file_name=os.path.basename(path),
                        mime=mime,
                        key=f"gal_vid_{index}",
                    )
                except Exception:
                    pass

            st.divider()


# ============================================================
# CURRENT SESSION
# ============================================================

current_session = get_session(st.session_state.current_session)

if current_session is None:
    st.session_state.current_session = create_chat_session()
    st.rerun()


# ============================================================
# CHAT HISTORY
# ============================================================

conversation = get_chat_messages(st.session_state.current_session)

# Only the freshest assistant reply is allowed to speak on its own. Autoplaying
# every voice-over in the transcript on every rerun would be unbearable.
newest_assistant = -1
for position, message in enumerate(conversation):
    if message["role"] == "assistant":
        newest_assistant = position

for position, message in enumerate(conversation):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("used_web"):
            st.caption("🌐 Answered using live web sources")

        if message.get("sources"):
            render_sources(message["sources"])

        if message.get("media"):
            # Keyed on the database row id, not the loop position: positions
            # restart at 0 in every chat, so a position-keyed flag would
            # silence the first reply of the next conversation you open.
            spoken_key = f"spoke_{message['id']}"
            is_newest = position == newest_assistant

            render_media_items(
                message["media"],
                key_prefix=f"hist{position}_",
                autoplay_audio=is_newest and not st.session_state.get(spoken_key, False),
            )

            if is_newest:
                st.session_state[spoken_key] = True


# ============================================================
# WELCOME SCREEN
# ============================================================

SUGGESTIONS = [
    ("🌐 Ask about right now",
     f"What are the biggest technology headlines in {current_year()}?"),
    ("🖼️ Generate an image",
     "/image a bioluminescent forest at midnight, fireflies, misty air"),
    ("🎬 Generate a video",
     "/video how a thunderstorm forms"),
    ("📊 Compare with live data",
     f"Compare the latest flagship phones released in {current_year()}"),
]

if not conversation:

    if not key_present:
        st.info(
            "**One step to full power.** Paste a Gemini API key in the sidebar "
            "and you get accurate current-day answers with real Google Search "
            "citations, proper image generation, a natural voice, and narrated "
            "video — all from that one key. It's free at "
            "**https://aistudio.google.com/apikey**.\n\n"
            "Without it the app still works offline on phi3:mini, but its "
            "knowledge stops at 2023."
        )

    st.markdown("#### Try one of these")

    columns = st.columns(2)
    for index, (label, example) in enumerate(SUGGESTIONS):
        with columns[index % 2]:
            st.markdown(
                f"""<div class="suggest-card">
                        <h4>{html_lib.escape(label)}</h4>
                        <p>{html_lib.escape(example)}</p>
                    </div>""",
                unsafe_allow_html=True,
            )
            if st.button("Use this", key=f"suggest_{index}", use_container_width=True):
                st.session_state.queued_prompt = example
                st.rerun()
            st.write("")


# ============================================================
# INPUT BAR  ( ➕ attach · message · 🎙️ mic )
# ============================================================

plus_col, input_col, mic_col = st.columns(
    [0.7, 9, 0.9], gap="small", vertical_alignment="center"
)

with plus_col:
    if hasattr(st, "popover"):
        with st.popover("➕", use_container_width=True):
            st.markdown("**📎 Add photos & files**")

            popover_files = st.file_uploader(
                "Upload from computer",
                type=["pdf", "docx", "txt", "md", "csv", "xlsx",
                      "pptx", "json", "py", "log"],
                accept_multiple_files=True,
                key="popover_uploader",
                label_visibility="collapsed",
            )

            if popover_files:
                newly_added = 0
                for uploaded in popover_files:
                    if uploaded.name not in st.session_state.documents:
                        st.session_state.documents[uploaded.name] = (
                            extract_file_content(uploaded)
                        )
                        newly_added += 1
                if newly_added:
                    st.success(f"{newly_added} file(s) added.")

            st.divider()
            st.markdown("**📚 In this chat**")

            if st.session_state.documents:
                for filename in st.session_state.documents:
                    st.caption(f"✓ {filename}")
            else:
                st.caption("No files loaded yet.")
    else:
        st.caption("➕")

with input_col:
    text_prompt = st.chat_input("Ask anything — I can check the live web")

with mic_col:
    voice_prompt = None

    # Two mic paths. With a key we capture raw audio and let Gemini
    # transcribe it, which is dramatically more accurate — it copes with
    # accents, technical words and names that the browser recogniser
    # mangles. Without a key we fall back to the browser.
    if HAS_MIC_BYTES and gemini_ready():
        st.markdown('<div class="mic-wrapper">', unsafe_allow_html=True)
        recording = mic_recorder(
            start_prompt="🎙️",
            stop_prompt="⏹️",
            just_once=True,
            use_container_width=True,
            format="wav",
            key="voice_bytes",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if recording and recording.get("bytes"):
            audio_id = recording.get("id")

            # just_once=True still replays the same clip across the reruns
            # that follow, so remember the last id and transcribe once.
            if st.session_state.get("last_audio_id") != audio_id:
                st.session_state.last_audio_id = audio_id
                with st.spinner("Transcribing…"):
                    heard = gemini_transcribe(recording["bytes"], "audio/wav")
                if heard:
                    voice_prompt = heard
                else:
                    st.caption("Didn't catch that — try again.")

    elif HAS_MIC:
        st.markdown('<div class="mic-wrapper">', unsafe_allow_html=True)
        voice_prompt = speech_to_text(
            language="en",
            start_prompt="🎙️",
            stop_prompt="⏹️",
            just_once=True,
            use_container_width=True,
            key="voice_recorder",
        )
        st.markdown("</div>", unsafe_allow_html=True)


queued_prompt = st.session_state.queued_prompt
st.session_state.queued_prompt = None

prompt = queued_prompt or voice_prompt or text_prompt


# ============================================================
# SLASH COMMANDS
# ============================================================

def parse_slash_command(raw_prompt):
    match = re.match(r"^\s*/(\w+)\b\s*(.*)$", raw_prompt or "", re.S)
    if not match:
        return None, (raw_prompt or "").strip()
    return match.group(1).lower(), match.group(2).strip()


HELP_TEXT = f"""
**Ram's Nexon AI — quick reference**

| Command | What it does |
| --- | --- |
| `/image <description>` | Generate a picture from your description |
| `/video <topic>` | Storyboard a topic and render a narrated MP4 |
| `/search <question>` | Force a live web-backed answer with citations |
| `/help` | Show this table |

**Plain-language triggers also work.** Say “draw a red fox in snow” or
“make a video about volcanoes” and I will work out what you meant.

**Engine:** {backend} · **{model_name}**
**Live web:** {web_mode} — today is **{today_human()}**, and I am told that
on every turn, so I never assume it is still 2023.
**Voice:** tap 🎙️ to talk to me; tick “Speak AI responses” to hear me back.
"""


# ============================================================
# HANDLE A TURN
# ============================================================

if prompt:

    command, argument = parse_slash_command(prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    save_message(st.session_state.current_session, "user", prompt)

    if current_session["title"] == "New Chat":
        update_session_title(
            st.session_state.current_session, truncate(prompt.strip(), 50)
        )

    # --------------------------------------------------------
    # /help
    # --------------------------------------------------------

    if command == "help":
        with st.chat_message("assistant"):
            st.markdown(HELP_TEXT)
        save_message(st.session_state.current_session, "assistant", HELP_TEXT)
        st.rerun()

    # --------------------------------------------------------
    # /image  — or a plain-language image request
    # --------------------------------------------------------

    image_only = command == "image" or (
        command is None and wants_image(prompt) and not wants_video(prompt)
    )

    video_request = command == "video" or (command is None and wants_video(prompt))

    if command == "image" and not argument:
        argument = "an abstract representation of artificial intelligence"

    # Same courtesy for /video. Without this, a bare "/video" filmed an empty
    # prompt: Veo rejects it and the slideshow renders captionless grey cards.
    if command == "video" and not argument:
        argument = "a cinematic flight over a futuristic city at golden hour"

    if video_request:

        topic = argument if command == "video" else prompt

        # In chat, real video is used whenever the key can do it. The user
        # asked for video, and a slideshow is the consolation prize — not
        # something to choose while the real thing is sitting available.
        use_veo = veo_available()

        with st.chat_message("assistant"):
            progress_slot = st.empty()
            reporter = ProgressReporter(progress_slot)

            spinner_text = (
                "Filming with Veo — real generated video, 1–3 minutes…"
                if use_veo else
                "Producing your video — 30–90 seconds…"
            )

            with st.spinner(spinner_text):
                outcome = generate_video(
                    topic,
                    scene_count=4,
                    style=image_style if image_style != "None" else "Cinematic",
                    model=ollama_model,
                    include_title_card=True,
                    use_ai_storyboard=True,
                    status=reporter,
                    narrate=gemini_ready(),
                    voice=selected_voice,
                    prefer_real_video=True,
                    veo_seconds=VEO_MAX_SECONDS,
                    veo_resolution="1080p",
                    veo_aspect="16:9",
                )

            progress_slot.empty()

            if outcome.get("ok"):
                media = [{
                    "type": "gif" if outcome.get("kind") == "gif" else "video",
                    "path": outcome["path"],
                    "caption": truncate(topic, 140),
                }]

                if outcome.get("real"):
                    reply = (
                        f"Here is your video on **{truncate(topic, 90)}** — real "
                        f"generated motion from {outcome.get('engine', 'Veo')} at "
                        f"{outcome.get('resolution', '1080p')}, "
                        f"{outcome.get('seconds', '')} seconds"
                        + (", with its own generated soundtrack."
                           if outcome.get("has_audio") else ".")
                    )
                else:
                    scene_lines = "\n".join(
                        f"{index}. **{scene.get('caption', '')}** — "
                        f"{scene.get('image_prompt', '')}"
                        for index, scene in enumerate(
                            outcome.get("storyboard", []), 1
                        )
                    )

                    reply = (
                        f"Here is your video on **{truncate(topic, 90)}** — "
                        f"{outcome.get('scenes', 0)} scenes with zoom, pan and "
                        f"crossfades"
                        + (", narrated by Gemini.\n\n" if outcome.get("narrated")
                           else ".\n\n")
                        + f"**Storyboard**\n\n{scene_lines}"
                    )

                    if outcome.get("veo_note"):
                        reply += (
                            "\n\n> **Why this is a slideshow, not real video:** "
                            + outcome["veo_note"]
                        )

                st.markdown(reply)
                render_media_items(media, key_prefix="new_vid_")

                if outcome.get("error"):
                    st.caption(outcome["error"])

                save_message(
                    st.session_state.current_session, "assistant", reply, media=media
                )
            else:
                reply = (
                    "I could not finish the video.\n\n"
                    f"`{outcome.get('error', 'unknown error')}`\n\n"
                    "For MP4 output make sure these are installed:\n"
                    "```\npip install imageio imageio-ffmpeg\n```"
                )
                st.error(reply)
                save_message(st.session_state.current_session, "assistant", reply)

        st.rerun()

    elif image_only:

        topic = argument if command == "image" else prompt

        with st.chat_message("assistant"):
            with st.spinner("Painting…"):
                image, info = generate_ai_image(
                    topic,
                    size=image_size,
                    style=image_style if image_style != "None" else "Cinematic",
                )

            if image is None:
                reply = "I could not generate that image."
                st.error(reply)
                save_message(st.session_state.current_session, "assistant", reply)
            else:
                path = save_image_to_disk(image, topic)
                media = [{
                    "type": "image",
                    "path": path,
                    "preview": save_preview_to_disk(image, topic) or "",
                    "size": info.get("final_size", ""),
                    "caption": truncate(info.get("prompt", topic), 160),
                }]

                reply = (
                    f"Here is your image.\n\n"
                    f"**Prompt used:** {info.get('prompt', topic)}\n\n"
                    f"**Engine:** {info.get('engine', 'n/a')} · "
                    f"**Size:** `{info.get('final_size', 'n/a')}` · "
                    f"**Seed:** `{info.get('seed')}`"
                )

                if info.get("upscaled_to"):
                    reply += (
                        f"\n\nRendered at {info.get('native_size')} and upscaled "
                        f"to {info['upscaled_to']} (Lanczos + unsharp mask)."
                    )

                st.markdown(reply)
                render_media_items(media, key_prefix="new_img_")

                if not info.get("ok"):
                    st.caption(
                        "The online image model was unreachable, so this is a "
                        "locally drawn card. Check your connection and retry."
                    )

                save_message(
                    st.session_state.current_session, "assistant", reply, media=media
                )

        st.rerun()

    # --------------------------------------------------------
    # NORMAL TURN  (optionally web-augmented)
    # --------------------------------------------------------

    question = argument if command == "search" and argument else prompt

    use_gemini = backend == BACKEND_GEMINI and gemini_ready()

    # 1. Decide how to get live data.
    #    Gemini has Google Search built in: it queries the real index and
    #    returns verifiable citations, which is both faster and far more
    #    accurate than scraping result pages. The HTML scraper stays as the
    #    Ollama path, and as the path that works with no API key at all.
    gemini_grounding = use_gemini and web_mode != "Off"

    if use_gemini:
        should_search = False
    elif web_mode == "Off":
        should_search = False
    elif web_mode == "Always" or command == "search":
        should_search = True
    else:
        should_search = needs_live_data(question)

    web_sources = []
    web_context = ""

    if should_search:
        search_query = build_search_query(question)
        with st.spinner(f"🌐 Searching the web for “{truncate(search_query, 60)}”…"):
            web_sources = run_web_research(
                search_query,
                max_results=WEB_SEARCH_RESULTS,
                deep_pages=WEB_DEEP_READ_PAGES if deep_read else 0,
            )
        web_context = build_web_context(web_sources)

    # 2. Build the system prompt.
    if selected_role == "Custom Role":
        system_prompt = custom_role.strip() or AI_ROLES["General Assistant"]
    else:
        system_prompt = AI_ROLES[selected_role]

    intent = detect_intent(question)
    system_prompt = get_intent_specific_prompt(system_prompt, intent)

    history = get_chat_messages(st.session_state.current_session)
    system_prompt = build_memory_system_prompt(system_prompt, history)

    # 3. Document context (TF-IDF RAG).
    if st.session_state.documents:
        retriever = TFIDFRetriever(st.session_state.documents)
        results = retriever.retrieve(question, top_k=5)

        if results:
            document_context = "\n\n".join(
                f"SOURCE: {filename} (relevance {score:.0%})\n\n{chunk}"
                for filename, chunk, score in results
            )

            system_prompt += """

============================================================
UPLOADED DOCUMENT CONTEXT
============================================================

The user has uploaded documents. Use the context below when the
question relates to those files. Do not invent facts that the
documents do not support. If the answer is not in them, say so.

""" + document_context + """

============================================================
"""

    # 4. Real-time directive (always added — it also fixes the date).
    if gemini_grounding:
        system_prompt += f"""

============================================================
LIVE DATA
============================================================

Today's date is {today_human()}. You have a Google Search tool.

Use it whenever the answer depends on anything current: news, prices,
scores, releases, standings, weather, "latest", "today", "now", "this
year", or any claim you are not certain is still true. Search first,
then answer from what you found.

State facts plainly with their dates ("as of {today_human()}…").
Never say your knowledge has a cutoff and never guess the year — you
have been told the date, and you can look anything up.
============================================================
"""
    elif should_search or web_mode != "Off":
        system_prompt += build_live_system_directive(web_sources, web_context)
    else:
        system_prompt += (
            f"\n\nNote: today's date is {today_human()}. Your training data "
            f"ends in 2023, so if the user asks about anything after that, say "
            f"your information may be out of date rather than guessing."
        )

    # 5. Assemble the conversation. The system prompt is kept separate
    #    because Gemini takes it as its own field, not as a message.
    chat_messages = []

    for message in build_recent_history(history):
        if message["role"] in ("user", "assistant"):
            chat_messages.append(
                {"role": message["role"], "content": message["content"]}
            )

    if command == "search" and argument:
        # Send the stripped query, not the raw "/search …" text. Replace the
        # last turn only if it really is the user's — appending otherwise,
        # since overwriting an assistant turn would corrupt the history.
        if chat_messages and chat_messages[-1]["role"] == "user":
            chat_messages[-1] = {"role": "user", "content": argument}
        else:
            chat_messages.append({"role": "user", "content": argument})

    # 6. Stream the answer.
    assistant_response = ""
    grounding = {}

    # Whether this turn produced a real answer. A failed turn must not go on
    # to spend more quota on a voice-over or a decorative picture — the old
    # code cheerfully read a 900-character 429 error aloud, which wasted a
    # TTS request on the very problem it was reporting.
    turn_ok = False

    with st.chat_message("assistant"):

        if gemini_grounding:
            st.caption(
                f"⚡ {model_name} · Google Search grounding live · {today_human()}"
            )
        elif web_sources:
            st.caption(
                f"🌐 Read {len(web_sources)} live source"
                f"{'s' if len(web_sources) != 1 else ''} · answers cite [n]"
            )
        elif should_search:
            st.caption(
                "🌐 No live results came back — answering from the model's own "
                "knowledge, which stops at 2023."
            )

        rotation_slot = st.empty()

        try:
            assistant_response = st.write_stream(
                stream_answer(
                    backend,
                    model_name,
                    chat_messages,
                    system_instruction=system_prompt,
                    options=chat_options,
                    use_search=gemini_grounding,
                    sink=grounding,
                    notice=lambda message: rotation_slot.info(message),
                )
            )

            # write_stream returns its accumulator list unless it collected
            # exactly one string, so an empty stream yields [] -- which would
            # blow up the TEXT column in save_message below.
            if not isinstance(assistant_response, str):
                assistant_response = "".join(
                    part for part in (assistant_response or []) if isinstance(part, str)
                )

            # Gemini's citations only arrive part-way through the stream, so
            # they are collected in `grounding` and merged here into the same
            # list the citation UI, exports and database already understand.
            if grounding.get("sources"):
                web_sources = grounding["sources"]

            # If quota rotation moved us off the selected model, say so.
            # Otherwise a quietly smaller model looks like the app got worse.
            model_used = grounding.get("model_used", "")
            if model_used and model_used != model_name:
                st.caption(
                    f"↪ Answered by `{model_used}` — `{model_name}` is out of "
                    "free-tier quota for today."
                )

            # A request can succeed and still return nothing — a safety block,
            # or a reasoning model that spent its whole token budget thinking.
            # Without this the user gets an empty bubble and no explanation,
            # and the blank turn is saved to history as if it were an answer.
            if not assistant_response.strip():
                assistant_response = (
                    "I didn't get any text back from the model on that one.\n\n"
                    "Try rephrasing it, or set **Speed** to *Deep* in the "
                    "sidebar to give the answer a larger budget."
                )
                st.warning(assistant_response)
            else:
                turn_ok = True

        except Exception as error:
            # Branch on the chosen engine, not on whether it was usable.
            # stream_answer routes by `backend`, so if Gemini was selected
            # but the SDK or key is missing, the failure came from Gemini —
            # telling the user to `ollama pull gemini-3-pro` would be absurd.
            if backend == BACKEND_GEMINI and is_quota_error(error):
                # Quota deserves its own message. The raw 429 body is ~900
                # characters of JSON that hides the two things the user
                # needs: the limit is 20 a day, and it is counted per model.
                quota_message = explain_quota_error(
                    error, model_name, tried=grounding.get("tried", [model_name])
                )

                # Before giving up, try the local model. Ollama has no quota,
                # no key and no network dependency, so when every Gemini
                # model is dry it is a real answer instead of an apology.
                # Its knowledge stops at 2023, which is why the fallback is
                # labelled rather than silent.
                local_models = list_installed_models()
                local_choice = (
                    DEFAULT_MODEL if DEFAULT_MODEL in local_models
                    else (local_models[0] if local_models else "")
                )

                rescued = ""

                if local_choice:
                    st.warning(
                        f"Gemini's free daily quota is used up, so **{local_choice}** "
                        "answered this one locally. Its knowledge stops at 2023."
                    )
                    try:
                        rescued = st.write_stream(
                            stream_answer(
                                BACKEND_OLLAMA,
                                local_choice,
                                chat_messages,
                                system_instruction=system_prompt,
                                options=chat_options,
                                use_search=False,
                            )
                        )
                        if not isinstance(rescued, str):
                            rescued = "".join(
                                part for part in (rescued or [])
                                if isinstance(part, str)
                            )
                    except Exception:
                        rescued = ""

                if rescued.strip():
                    assistant_response = (
                        f"{rescued}\n\n> *Answered locally by "
                        f"`{local_choice}` — Gemini's free daily quota is spent. "
                        "Knowledge stops at 2023.*"
                    )
                    turn_ok = True

                    with st.expander("Why Gemini didn't answer"):
                        st.markdown(quota_message)
                else:
                    assistant_response = quota_message
                    st.warning(quota_message)

                    with st.expander("Raw quota error"):
                        st.code(str(error))

            elif backend == BACKEND_GEMINI:
                assistant_response = (
                    f"Gemini couldn't answer that.\n\n```\n{error}\n```\n\n"
                    "The usual causes are: the API key is wrong or out of quota, "
                    f"the model `{model_name}` isn't available to your key, or "
                    "there's no internet connection.\n\n"
                    "You can switch **Engine** to *Ollama (local)* in the sidebar "
                    "and keep working offline."
                )
                st.error(assistant_response)
            else:
                assistant_response = (
                    f"I couldn't reach **{model_name}** through Ollama.\n\n"
                    f"```\n{error}\n```\n\n"
                    "Check that Ollama is running (`ollama serve`) and that the "
                    f"model is pulled (`ollama pull {model_name}`)."
                )
                st.error(assistant_response)

        # Citations.
        if web_sources:
            render_sources(web_sources)

        # Optional auto-illustration.
        generated_media = []

        if auto_visuals and turn_ok and intent in ("explain", "analyze"):
            with st.spinner("Illustrating…"):
                # Pinned to the native size on purpose. This runs on every
                # explanatory turn, and an unasked-for decorative picture is
                # not worth the extra seconds of 4K upscaling — the user gets
                # that when they actually ask for an image.
                image, info = generate_ai_image(
                    truncate(question, 200),
                    size=image_size,
                    style=image_style if image_style != "None" else "Digital art",
                    upscale=False,
                )
            if image is not None:
                path = save_image_to_disk(image, question)
                generated_media = [{
                    "type": "image",
                    "path": path,
                    "preview": save_preview_to_disk(image, question) or "",
                    "size": info.get("final_size", ""),
                    "caption": truncate(info.get("prompt", question), 160),
                }]
                render_media_items(generated_media, key_prefix="auto_img_")

        # Fact-check against uploaded documents.
        if st.session_state.documents and assistant_response:
            claims = extract_claims(assistant_response)

            if claims:
                with st.expander("✅ Document fact-check"):
                    for claim in claims:
                        supported, confidence, snippets = (
                            verify_claim_against_documents(
                                claim, st.session_state.documents
                            )
                        )
                        status_text = (
                            "✅ Supported" if supported else "⚠️ Not clearly supported"
                        )
                        st.write(f"**{status_text}** · confidence {confidence:.0%}")
                        st.write(f"> {truncate(claim, 160)}")

                        for snippet in snippets:
                            st.caption(
                                f"**{snippet['file']}** — {truncate(snippet['text'], 180)}"
                            )
                        st.write("")

        # Speak the reply. Gemini's neural voices are used when a key is
        # present; the .wav is saved alongside the message so it can be
        # replayed and downloaded later instead of vanishing on rerun.
        # pyttsx3 is the offline fallback and talks through the PC's speakers.
        if enable_voice_response and turn_ok and assistant_response:
            spoke = False

            if gemini_ready():
                with st.spinner(f"Speaking as {selected_voice}…"):
                    wav_bytes, voice_info = gemini_speak(
                        assistant_response, voice=selected_voice
                    )

                if wav_bytes:
                    try:
                        audio_path = save_audio_to_disk(wav_bytes, question)
                        generated_media.append({
                            "type": "audio",
                            "path": audio_path,
                            "caption": f"{selected_voice} · {voice_info.get('engine', 'Gemini')}",
                        })
                    except Exception:
                        pass

                    # No autoplay here on purpose. This element is destroyed by
                    # the st.rerun() at the end of the turn, so the audible
                    # playback is handled by the history re-render, which has
                    # the persisted .wav and its own once-only autoplay guard.
                    st.audio(wav_bytes, format="audio/wav")
                    st.caption(f"🔊 Voice: **{selected_voice}**")
                    spoke = True
                else:
                    st.caption(
                        f"Neural voice unavailable ({voice_info.get('error', 'unknown')})"
                        f"{' — using the local voice instead' if HAS_TTS else ''}"
                    )

            if not spoke and HAS_TTS:
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", 168)
                    engine.setProperty("volume", 1.0)
                    engine.say(_clean_text_for_speech(assistant_response)[:600])
                    engine.runAndWait()
                    engine.stop()
                except Exception as error:
                    st.caption(f"Voice output unavailable: {str(error)[:80]}")

    # 7. Persist. Full page text is dropped so the database stays small —
    #    the title, URL and snippet are all that citations need later.
    slim_sources = [
        {
            "rank": source.get("rank"),
            "title": source.get("title", ""),
            "url": source.get("url", ""),
            "domain": source.get("domain", ""),
            "provider": source.get("provider", ""),
            "snippet": truncate(
                source.get("snippet") or source.get("page_text", ""), 400
            ),
        }
        for source in web_sources
    ]

    save_message(
        st.session_state.current_session,
        "assistant",
        assistant_response,
        sources=slim_sources or None,
        media=generated_media or None,
        used_web=bool(web_sources),
    )

    st.rerun()
