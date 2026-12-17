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
import uuid
import json
import re
import os
import html as html_lib
import math
import random
import textwrap
import urllib.parse
from datetime import datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import requests
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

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
}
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


st.set_page_config(
    page_title="Ram's Nexon AI — Live Web, Images & Video",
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
    r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|cool|nice)\b",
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

    parts.append("highly detailed, professional quality, 8k")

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


def generate_ai_image(prompt, size=(1024, 576), seed=None, style="Cinematic",
                      enhance=True, allow_fallback=True):
    """
    Generate one image. Returns (PIL.Image, info_dict).
    info_dict tells you which engine actually produced it.
    """
    final_prompt = enhance_image_prompt(prompt, style) if enhance else prompt
    if seed is None:
        seed = random.randint(1, 10_000_000)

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

    if not allow_fallback:
        return None, {"engine": "none", "prompt": final_prompt, "seed": seed,
                      "ok": False, "error": error}

    return generate_local_card(prompt, size), {
        "engine": "local fallback card",
        "prompt": final_prompt,
        "seed": seed,
        "ok": False,
        "error": error,
    }


def save_image_to_disk(image, label):
    """Persist an image so it survives Streamlit reruns."""
    filename = f"img_{safe_slug(label)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{random.randint(100, 999)}.png"
    path = os.path.join(MEDIA_DIR, filename)
    image.save(path, "PNG", optimize=True)
    return path


def generate_images_parallel(prompts, size, style, base_seed=None, enhance=True):
    """
    Generate several images at once. Returns a list ordered like `prompts`.
    Each entry is (PIL.Image or None, info_dict).
    """
    if base_seed is None:
        base_seed = random.randint(1, 10_000_000)

    results = [None] * len(prompts)

    def worker(index, text):
        return index, generate_ai_image(
            text,
            size=size,
            seed=base_seed + index * 977,
            style=style,
            enhance=enhance,
        )

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(prompts)))) as pool:
        futures = [pool.submit(worker, i, p) for i, p in enumerate(prompts)]
        for future in as_completed(futures):
            try:
                index, outcome = future.result()
                results[index] = outcome
            except Exception as exception:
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

    if use_ai and model:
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

            match = re.search(r"\[.*\]", raw, re.S)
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


def generate_video(topic, scene_count=4, style="Cinematic", model=None,
                   include_title_card=True, seconds_per_scene=VIDEO_SECONDS_PER_SCENE,
                   use_ai_storyboard=True, status=None):
    """
    End-to-end video generation.

    Returns a dict:
        {ok, path, kind, scenes, storyboard, engine, error}
    """
    def report(message):
        if status is not None:
            try:
                status.update(label=message)
            except Exception:
                pass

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
            return {
                "ok": True,
                "path": path,
                "kind": "video",
                "scenes": len(images),
                "storyboard": storyboard,
                "engine": ", ".join(sorted(engines)) or "unknown",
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

def render_media_items(media_items, key_prefix=""):
    """Re-display persisted images/videos beneath a chat message."""
    if not media_items:
        return

    images = [m for m in media_items if m.get("type") == "image"]
    videos = [m for m in media_items if m.get("type") in ("video", "gif")]

    if images:
        columns = st.columns(min(len(images), 2))
        for index, item in enumerate(images):
            path = item.get("path", "")
            if not path or not os.path.exists(path):
                continue
            with columns[index % len(columns)]:
                st.image(
                    path,
                    caption=truncate(item.get("caption", ""), 140),
                    use_container_width=True,
                )
                try:
                    with open(path, "rb") as handle:
                        st.download_button(
                            "⬇ Download image",
                            handle.read(),
                            file_name=os.path.basename(path),
                            mime="image/png",
                            key=f"{key_prefix}dl_img_{index}_{os.path.basename(path)}",
                            use_container_width=True,
                        )
                except Exception:
                    pass

    for index, item in enumerate(videos):
        path = item.get("path", "")
        if not path or not os.path.exists(path):
            continue

        caption = truncate(item.get("caption", ""), 160)

        if item.get("type") == "gif":
            st.image(path, caption=caption, use_container_width=True)
            mime = "image/gif"
        else:
            st.video(path)
            if caption:
                st.caption(caption)
            mime = "video/mp4"

        try:
            with open(path, "rb") as handle:
                st.download_button(
                    "⬇ Download video",
                    handle.read(),
                    file_name=os.path.basename(path),
                    mime=mime,
                    key=f"{key_prefix}dl_vid_{index}_{os.path.basename(path)}",
                )
        except Exception:
            pass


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

INTENT_KEYWORDS = [
    ("summarize", ["summarize", "summarise", "summary", "brief", "tldr",
                   "in short", "condense", "compress", "short version"]),
    ("debug", ["debug", "error", "traceback", "fix", "wrong", "issue", "bug",
               "not working", "doesn't work", "problem", "help me fix"]),
    ("code", ["write code", "code", "function", "script", "program",
              "implement", "build", "code example", "algorithm"]),
    ("analyze", ["analyze", "analyse", "analysis", "data", "trend", "pattern",
                 "statistics", "insights", "calculate"]),
    ("explain", ["explain", "how does", "how do", "what is", "describe",
                 "tell me about", "clarify", "difference between", "compare"]),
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
    st.caption("Local AI · Live web · Images · Video")

    installed_models = list_installed_models()
    model_choices = installed_models or [DEFAULT_MODEL]

    default_index = (
        model_choices.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_choices else 0
    )

    model_name = st.selectbox("🧠 Model", model_choices, index=default_index)

    if not installed_models:
        st.caption("Could not reach Ollama — is `ollama serve` running?")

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

        enable_voice_response = st.checkbox("🔊 Speak AI responses")

        if not HAS_TTS:
            st.caption("Install pyttsx3 to enable spoken replies.")
        if not HAS_MIC:
            st.caption("Install streamlit-mic-recorder for voice input.")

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

        with st.form("video_studio_form", clear_on_submit=False):
            studio_video_topic = st.text_input(
                "Video topic",
                placeholder="the life cycle of a star",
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
        st.caption(f"Saved in `generated_media/` next to App.py")

        try:
            recent_media = sorted(
                (f for f in os.listdir(MEDIA_DIR)
                 if f.lower().endswith((".png", ".jpg", ".mp4", ".gif"))),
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

warm_up_model(model_name)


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
        Local intelligence with a live connection to the present
    </div>

    <div class="badge-row">
        <span class="badge">🧠 {html_lib.escape(model_name)}</span>
        <span class="{web_badge_class}">🌐 Web {html_lib.escape(web_mode.lower())}</span>
        <span class="badge">📅 {datetime.now().strftime('%d %b %Y')}</span>
        <span class="badge">🖼️ Images</span>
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
            "caption": truncate(studio_image_prompt.strip(), 140),
            "engine": info.get("engine", ""),
            "seed": info.get("seed"),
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

    with st.spinner("Producing your video — this takes 30–90 seconds…"):
        outcome = generate_video(
            studio_video_topic.strip(),
            scene_count=studio_scenes,
            style=studio_video_style,
            model=model_name,
            include_title_card=studio_title_card,
            seconds_per_scene=studio_seconds,
            use_ai_storyboard=studio_storyboard,
            status=reporter,
        )

    progress_slot.empty()

    if outcome.get("ok"):
        push_to_gallery({
            "type": "gif" if outcome.get("kind") == "gif" else "video",
            "path": outcome["path"],
            "caption": truncate(studio_video_topic.strip(), 140),
            "engine": outcome.get("engine", ""),
            "storyboard": outcome.get("storyboard", []),
        })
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
                    st.image(path, use_container_width=True)
                with right:
                    st.markdown(f"**{entry.get('caption', '')}**")
                    st.caption(f"Engine: {entry.get('engine', 'n/a')}")
                    if entry.get("seed"):
                        st.caption(f"Seed: {entry['seed']}")
                    with open(path, "rb") as handle:
                        st.download_button(
                            "⬇ Download PNG",
                            handle.read(),
                            file_name=os.path.basename(path),
                            mime="image/png",
                            key=f"gal_img_{index}",
                            use_container_width=True,
                        )
            else:
                st.markdown(f"**🎬 {entry.get('caption', '')}**")

                if entry["type"] == "gif":
                    st.image(path, use_container_width=True)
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

                with open(path, "rb") as handle:
                    st.download_button(
                        "⬇ Download video",
                        handle.read(),
                        file_name=os.path.basename(path),
                        mime=mime,
                        key=f"gal_vid_{index}",
                    )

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

for position, message in enumerate(conversation):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("used_web"):
            st.caption("🌐 Answered using live web sources")

        if message.get("sources"):
            render_sources(message["sources"])

        if message.get("media"):
            render_media_items(message["media"], key_prefix=f"hist{position}_")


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
    if HAS_MIC:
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
| `/video <topic>` | Storyboard a topic and render an MP4 |
| `/search <question>` | Force a live web-backed answer with citations |
| `/help` | Show this table |

**Plain-language triggers also work.** Say “draw a red fox in snow” or
“make a video about volcanoes” and I will work out what you meant.

**Live web** is set to **{web_mode}**. Today is **{today_human()}**, and I
tell the model that on every turn so it never assumes 2023.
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

    if video_request:

        topic = argument if command == "video" else prompt

        with st.chat_message("assistant"):
            progress_slot = st.empty()
            reporter = ProgressReporter(progress_slot)

            with st.spinner("Producing your video — 30–90 seconds…"):
                outcome = generate_video(
                    topic,
                    scene_count=4,
                    style=image_style if image_style != "None" else "Cinematic",
                    model=model_name,
                    include_title_card=True,
                    use_ai_storyboard=True,
                    status=reporter,
                )

            progress_slot.empty()

            if outcome.get("ok"):
                media = [{
                    "type": "gif" if outcome.get("kind") == "gif" else "video",
                    "path": outcome["path"],
                    "caption": truncate(topic, 140),
                }]

                scene_lines = "\n".join(
                    f"{index}. **{scene.get('caption', '')}** — {scene.get('image_prompt', '')}"
                    for index, scene in enumerate(outcome.get("storyboard", []), 1)
                )

                reply = (
                    f"Here is your video on **{truncate(topic, 90)}** — "
                    f"{outcome.get('scenes', 0)} scenes, rendered locally with "
                    f"zoom, pan and crossfades.\n\n"
                    f"**Storyboard**\n\n{scene_lines}"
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
                    "caption": truncate(info.get("prompt", topic), 160),
                }]

                reply = (
                    f"Here is your image.\n\n"
                    f"**Prompt used:** {info.get('prompt', topic)}\n\n"
                    f"**Engine:** {info.get('engine', 'n/a')} · "
                    f"**Seed:** `{info.get('seed')}`"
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

    # 1. Decide whether to search.
    if web_mode == "Off":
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
    if should_search or web_mode != "Off":
        system_prompt += build_live_system_directive(web_sources, web_context)
    else:
        system_prompt += (
            f"\n\nNote: today's date is {today_human()}. Your training data "
            f"ends in 2023, so if the user asks about anything after that, say "
            f"your information may be out of date rather than guessing."
        )

    # 5. Assemble the message list.
    ollama_messages = [{"role": "system", "content": system_prompt}]

    for message in build_recent_history(history):
        if message["role"] in ("user", "assistant"):
            ollama_messages.append(
                {"role": message["role"], "content": message["content"]}
            )

    if command == "search" and argument:
        ollama_messages[-1] = {"role": "user", "content": argument}

    # 6. Stream the answer.
    assistant_response = ""

    with st.chat_message("assistant"):

        if web_sources:
            st.caption(
                f"🌐 Read {len(web_sources)} live source"
                f"{'s' if len(web_sources) != 1 else ''} · answers cite [n]"
            )
        elif should_search:
            st.caption(
                "🌐 No live results came back — answering from the model's own "
                "knowledge, which stops at 2023."
            )

        try:
            stream = ollama_chat(
                model=model_name,
                messages=ollama_messages,
                stream=True,
                keep_alive=KEEP_ALIVE,
                options=chat_options,
            )

            assistant_response = st.write_stream(
                str(chunk["message"]["content"] or "") for chunk in stream
            )

            # write_stream returns its accumulator list unless it collected
            # exactly one string, so an empty stream yields [] -- which would
            # blow up the TEXT column in save_message below.
            if not isinstance(assistant_response, str):
                assistant_response = "".join(
                    part for part in (assistant_response or []) if isinstance(part, str)
                )

        except Exception as error:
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

        if auto_visuals and assistant_response and intent in ("explain", "analyze"):
            with st.spinner("Illustrating…"):
                image, info = generate_ai_image(
                    truncate(question, 200),
                    size=image_size,
                    style=image_style if image_style != "None" else "Digital art",
                )
            if image is not None:
                path = save_image_to_disk(image, question)
                generated_media = [{
                    "type": "image",
                    "path": path,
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

    # 8. Speak it.
    if enable_voice_response and assistant_response and HAS_TTS:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 168)
            engine.setProperty("volume", 1.0)
            engine.say(re.sub(r"[`*#\[\]()>_]", " ", assistant_response)[:600])
            engine.runAndWait()
            engine.stop()
        except Exception as error:
            st.caption(f"Voice output unavailable: {str(error)[:80]}")

    st.rerun()
