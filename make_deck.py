"""
make_deck.py  —  builds the project-review PowerPoint for Ram's Nexon AI.

WHY THIS IS A SCRIPT AND NOT A FINISHED .pptx
    A .pptx is a ZIP of XML parts, so producing one needs a running Python.
    Running it here generates the deck on your own machine, which also means
    you can tweak the text below and regenerate in a second.

HOW TO RUN  (from the project folder, in cmd)

    cd /d "%USERPROFILE%\\Desktop\\ollamachatbot"
    venv\\Scripts\\python.exe -m pip install python-pptx
    venv\\Scripts\\python.exe make_deck.py

    Output:  Nexon_AI_Project_Review.pptx

    If the venv python is missing, any Python 3.9+ works:
        py -3.12 -m pip install python-pptx
        py -3.12 make_deck.py

WHAT YOU GET
    10 widescreen slides, fully editable in PowerPoint: title, problem
    statement, methodology, layered architecture, request workflow, technology
    stack, engineering challenges, resilience chains, results, future scope.
    Every slide carries speaker notes.

EDITING
    All wording lives in the CONTENT section near the bottom. Change a string,
    rerun, done. Colours are in the PALETTE block.
"""

import sys

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt, Emu
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.shapes import MSO_SHAPE
except ImportError:
    sys.exit(
        "\npython-pptx is not installed. Run this first:\n\n"
        "    venv\\Scripts\\python.exe -m pip install python-pptx\n"
    )


# ============================================================
# PALETTE
# ------------------------------------------------------------
# Taken from the application's own UI — the deep navy radial
# gradient behind the chat window and the cyan glow of the orb.
# ============================================================

INK    = RGBColor(0x0B, 0x10, 0x20)   # deep navy, dark slides
PANEL  = RGBColor(0x18, 0x20, 0x3C)   # raised panel on dark
CYAN   = RGBColor(0x4D, 0xD0, 0xE1)   # accent, from the UI orb
AMBER  = RGBColor(0xFF, 0xB7, 0x4D)   # secondary accent
LIGHT  = RGBColor(0xF7, 0xF8, 0xFC)   # light slide background
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
CREAM  = RGBColor(0xE8, 0xEC, 0xF8)   # body text on dark
TEXT   = RGBColor(0x1B, 0x23, 0x40)   # body text on light
MUTED  = RGBColor(0x5C, 0x68, 0x8C)   # secondary text on light
DIM    = RGBColor(0xB9, 0xC6, 0xEC)   # secondary text on dark
LINE   = RGBColor(0xDD, 0xE2, 0xF0)   # card borders
DEEPCY = RGBColor(0x12, 0x65, 0x7A)   # icon glyph on tinted circle
TINT   = RGBColor(0xE4, 0xF6, 0xF9)   # tinted circle fill
FOOT   = RGBColor(0x9B, 0xA5, 0xC2)

HEAD_FONT = "Cambria"    # serif headers — deliberate, reads academic
BODY_FONT = "Calibri"    # sans body, ships with Office, predictable widths

W, H = Inches(13.333), Inches(7.5)
M = Inches(0.62)                      # side margin
CONTENT_W = W - 2 * M


# ============================================================
# LOW-LEVEL HELPERS
# ============================================================

def new_slide(prs, dark=False):
    """A blank slide with a solid background."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])   # 6 = blank
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = INK if dark else LIGHT
    return slide


def textbox(slide, x, y, w, h, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    # Zero the built-in padding so text lines up with shapes at the same x.
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    frame.paragraphs[0].alignment = align
    return frame


def write(frame, runs, size=14, color=TEXT, font=BODY_FONT, bold=False,
          space_after=0, line_spacing=1.22, align=None, first=False):
    """
    Append a paragraph. `runs` is a string, or a list of (text, bold) pairs
    for inline emphasis, or (text, bold, colour) triples.
    """
    para = frame.paragraphs[0] if first else frame.add_paragraph()
    if align is not None:
        para.alignment = align
    para.space_after = Pt(space_after)
    para.line_spacing = line_spacing

    if isinstance(runs, str):
        runs = [(runs, bold)]

    for item in runs:
        text, is_bold = item[0], item[1]
        shade = item[2] if len(item) > 2 else color
        run = para.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.bold = is_bold
        run.font.name = font
        run.font.color.rgb = shade
    return para


def rounded(slide, x, y, w, h, fill=WHITE, border=LINE, radius=0.06):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shape.adjustments[0] = radius          # only valid on ROUNDED_RECTANGLE
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if border is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = border
        shape.line.width = Pt(0.75)
    shape.shadow.inherit = False
    return shape


def circle(slide, x, y, d, fill, glyph="", glyph_color=WHITE, glyph_size=13):
    shape = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    if glyph:
        frame = shape.text_frame
        frame.margin_left = frame.margin_right = 0
        frame.margin_top = frame.margin_bottom = 0
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = frame.paragraphs[0]
        para.alignment = PP_ALIGN.CENTER
        run = para.add_run()
        run.text = glyph
        run.font.size = Pt(glyph_size)
        run.font.bold = True
        run.font.name = BODY_FONT
        run.font.color.rgb = glyph_color
    return shape


def pill(slide, x, y, text, size=11.5, pad=Inches(0.14),
         fill=WHITE, border=LINE, color=TEXT, bold=False, height=Inches(0.33)):
    """A chip whose width is estimated from the text, returning that width."""
    width = Inches(0.10) + Inches(text.__len__() * size * 0.0072) + pad
    shape = rounded(slide, x, y, width, height, fill=fill, border=border, radius=0.5)
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = Inches(0.06)
    frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.word_wrap = False
    para = frame.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = BODY_FONT
    run.font.color.rgb = color
    return width


def heading(slide, kicker, title, lede=None, dark=False):
    """Kicker + title + optional intro paragraph. Returns the next free y."""
    y = Inches(0.52)

    frame = textbox(slide, M, y, CONTENT_W, Inches(0.26))
    write(frame, kicker.upper(), size=10.5, bold=True,
          color=CYAN if dark else MUTED, first=True)
    frame.paragraphs[0].runs[0].font.name = BODY_FONT

    y += Inches(0.30)
    frame = textbox(slide, M, y, CONTENT_W, Inches(0.72))
    write(frame, title, size=31, bold=False, font=HEAD_FONT,
          color=WHITE if dark else INK, first=True, line_spacing=1.05)

    y += Inches(0.80)
    if lede:
        frame = textbox(slide, M, y, Inches(9.9), Inches(0.78))
        write(frame, lede, size=13, color=DIM if dark else MUTED,
              first=True, line_spacing=1.34)
        y += Inches(0.86)

    return y


def footer(slide, label, number, dark=False):
    frame = textbox(slide, M, H - Inches(0.46), Inches(8), Inches(0.24))
    write(frame, label, size=9, color=RGBColor(0x6C, 0x7A, 0xA5) if dark else FOOT,
          first=True)
    frame = textbox(slide, W - M - Inches(1.0), H - Inches(0.46),
                    Inches(1.0), Inches(0.24), align=PP_ALIGN.RIGHT)
    write(frame, "%02d" % number, size=9,
          color=RGBColor(0x6C, 0x7A, 0xA5) if dark else FOOT,
          first=True, align=PP_ALIGN.RIGHT)


def icon_card(slide, x, y, w, h, glyph, title, body_runs):
    """White card: tinted circle + emoji, bold title, muted paragraph."""
    rounded(slide, x, y, w, h)
    d = Inches(0.40)
    circle(slide, x + Inches(0.24), y + Inches(0.24), d, TINT,
           glyph=glyph, glyph_color=DEEPCY, glyph_size=14)

    frame = textbox(slide, x + Inches(0.76), y + Inches(0.29),
                    w - Inches(1.0), Inches(0.32), anchor=MSO_ANCHOR.MIDDLE)
    write(frame, title, size=15, bold=True, font=HEAD_FONT, color=INK, first=True)

    frame = textbox(slide, x + Inches(0.24), y + Inches(0.80),
                    w - Inches(0.48), h - Inches(1.02))
    for index, runs in enumerate(body_runs):
        write(frame, runs, size=11.5, color=MUTED,
              first=(index == 0), space_after=5, line_spacing=1.30)


def layer_row(slide, x, y, w, h, tag, what_runs, accent=False):
    """One horizontal band of the architecture stack."""
    rounded(slide, x, y, w, h,
            fill=INK if accent else WHITE,
            border=INK if accent else LINE, radius=0.14)

    frame = textbox(slide, x + Inches(0.22), y, Inches(1.72), h,
                    anchor=MSO_ANCHOR.MIDDLE)
    write(frame, tag.upper(), size=9.5, bold=True,
          color=CYAN if accent else INK, first=True)

    frame = textbox(slide, x + Inches(2.06), y, w - Inches(2.30), h,
                    anchor=MSO_ANCHOR.MIDDLE)
    write(frame, what_runs, size=11.5,
          color=RGBColor(0xC6, 0xD2, 0xF0) if accent else MUTED,
          first=True, line_spacing=1.22)


def numbered_row(slide, x, y, w, h, index, runs):
    """A numbered step band, used on the methodology slide."""
    accent = index == 5
    rounded(slide, x, y, w, h,
            fill=INK if accent else WHITE,
            border=INK if accent else LINE, radius=0.14)
    circle(slide, x + Inches(0.22), y + (h - Inches(0.34)) // 2, Inches(0.34),
           CYAN if accent else INK, glyph=str(index),
           glyph_color=INK if accent else CYAN, glyph_size=12)

    frame = textbox(slide, x + Inches(0.72), y + Inches(0.10),
                    w - Inches(0.96), h - Inches(0.20),
                    anchor=MSO_ANCHOR.MIDDLE)
    write(frame, runs, size=11.5,
          color=RGBColor(0xC6, 0xD2, 0xF0) if accent else MUTED,
          first=True, line_spacing=1.26)


def pipeline(slide, y, steps, start=1):
    """Numbered stages across the slide, joined by short connectors."""
    count = len(steps)
    gap = Inches(0.16)
    # Floor division, not `/`. Length is an int subclass, so `/` yields a float
    # and python-pptx refuses a float coordinate when it serialises the XML.
    w = (CONTENT_W - gap * (count - 1)) // count

    for index, (title, detail) in enumerate(steps):
        x = M + index * (w + gap)
        circle(slide, x + (w - Inches(0.36)) // 2, y, Inches(0.36), INK,
               glyph=str(start + index), glyph_color=CYAN, glyph_size=12)

        frame = textbox(slide, x, y + Inches(0.48), w, Inches(0.30),
                        align=PP_ALIGN.CENTER)
        write(frame, title, size=13, bold=True, font=HEAD_FONT, color=INK,
              first=True, align=PP_ALIGN.CENTER)

        frame = textbox(slide, x, y + Inches(0.82), w, Inches(0.90),
                        align=PP_ALIGN.CENTER)
        write(frame, detail, size=10, color=MUTED, first=True,
              align=PP_ALIGN.CENTER, line_spacing=1.24)

        if index < count - 1:
            connector = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE,
                x + w + Inches(0.02), y + Inches(0.17),
                Inches(0.12), Pt(1.6),
            )
            connector.fill.solid()
            connector.fill.fore_color.rgb = RGBColor(0xC3, 0xCB, 0xE2)
            connector.line.fill.background()
            connector.shadow.inherit = False


def chain_row(slide, y, label, hops):
    """Fallback chain: label, then pills joined by arrows."""
    frame = textbox(slide, M, y, Inches(4), Inches(0.22))
    write(frame, label.upper(), size=9.5, bold=True, color=INK, first=True)

    x = M
    row_y = y + Inches(0.26)
    for index, (text, kind) in enumerate(hops):
        if kind == "first":
            fill, border, color, bold = INK, INK, WHITE, True
        elif kind == "last":
            fill, border, color, bold = (RGBColor(0xFF, 0xF6, 0xE8), AMBER,
                                        RGBColor(0x7A, 0x4E, 0x06), False)
        else:
            fill, border, color, bold = WHITE, LINE, TEXT, False

        width = pill(slide, x, row_y, text, fill=fill, border=border,
                     color=color, bold=bold)
        x += width

        if index < len(hops) - 1:
            frame = textbox(slide, x + Inches(0.03), row_y, Inches(0.22),
                            Inches(0.33), align=PP_ALIGN.CENTER,
                            anchor=MSO_ANCHOR.MIDDLE)
            write(frame, "→", size=12,
                  color=RGBColor(0xA7, 0xB1, 0xCE), first=True,
                  align=PP_ALIGN.CENTER)
            x += Inches(0.28)


def stack_row(slide, y, category, items):
    """Technology stack: category label plus a row of chips."""
    frame = textbox(slide, M, y + Inches(0.06), Inches(1.55), Inches(0.26))
    write(frame, category.upper(), size=9.5, bold=True, color=INK, first=True)

    x = M + Inches(1.66)
    for text in items:
        width = pill(slide, x, y, text, size=11, height=Inches(0.31))
        x += width + Inches(0.09)


def check_list(slide, x, y, w, rows, dark=False, mark_color=None):
    """Tick / partial / arrow list with two-tone runs."""
    step = Inches(0.315)
    for index, (mark, runs) in enumerate(rows):
        shade = mark_color
        if shade is None:
            shade = {
                "✔": RGBColor(0x1B, 0x8A, 0x5A),
                "◑": RGBColor(0xB8, 0x7A, 0x0B),
            }.get(mark, CYAN)

        frame = textbox(slide, x, y + index * step, Inches(0.24), step)
        write(frame, mark, size=11.5, bold=True, color=shade, first=True)

        frame = textbox(slide, x + Inches(0.26), y + index * step,
                        w - Inches(0.26), step)
        write(frame, runs, size=11.5, color=DIM if dark else MUTED,
              first=True, line_spacing=1.20)


# ============================================================
# CONTENT  —  edit freely, then rerun
# ============================================================

def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # ---------- 1 · TITLE ----------
    slide = new_slide(prs, dark=True)

    frame = textbox(slide, M, Inches(1.62), Inches(11.4), Inches(0.28))
    write(frame, "MINOR PROJECT · REVIEW PRESENTATION", size=11,
          bold=True, color=CYAN, first=True)

    frame = textbox(slide, M, Inches(2.02), Inches(11.4), Inches(1.05))
    write(frame, "Ram's Nexon AI", size=50, font=HEAD_FONT, color=WHITE,
          first=True, line_spacing=1.0)

    frame = textbox(slide, M, Inches(3.18), Inches(9.6), Inches(1.28))
    write(frame,
          "A multi-modal conversational assistant with live web grounding, "
          "verifiable citations, and generative image, speech and video — "
          "engineered to degrade gracefully to fully offline operation.",
          size=15.5, color=DIM, first=True, line_spacing=1.36)

    x = M
    for tag in ("Python 3.12 · Streamlit", "Google Gemini + Veo",
                "Ollama · phi3:mini", "Single file · ~6,900 LOC"):
        width = pill(slide, x, Inches(4.74), tag, size=11.5,
                     fill=INK, border=RGBColor(0x33, 0x40, 0x6B), color=DIM,
                     height=Inches(0.36))
        x += width + Inches(0.12)

    footer(slide, "Ram's Nexon AI", 1, dark=True)
    slide.notes_slide.notes_text_frame.text = (
        "Open by naming the shape of the project: this is not a wrapper around "
        "one API, it is an orchestration layer where the provider is "
        "interchangeable. Mention that it began as a purely local Ollama "
        "chatbot, which is where the problem statement comes from."
    )

    # ---------- 2 · PROBLEM STATEMENT ----------
    slide = new_slide(prs)
    heading(slide, "Problem statement",
            "A local model that could not know today",
            "The project began as a chatbot running Ollama with phi3:mini, a "
            "3.8-billion parameter model executing on a consumer laptop CPU. It "
            "worked — and four hard limits made it unusable for real questions.")

    card_w = (CONTENT_W - Inches(0.26)) // 2
    card_h = Inches(1.44)
    problems = [
        ("\U0001F4C5", "Frozen knowledge",
         [[("Training data ended in 2023. Any question about the current year "
            "was answered confidently and wrongly, with no mechanism to detect "
            "its own staleness.", False)]]),
        ("\U0001F50D", "No verifiability",
         [[("Answers could not be traced to a source. For an academic or "
            "professional user, an unattributable answer is not usable output.",
            False)]]),
        ("\U0001F4AC", "Text only",
         [[("No image generation, no speech in or out, no video — a single "
            "modality in a domain where users increasingly expect several.",
            False)]]),
        ("\U0001F50C", "Hardware and cost floor",
         [[("Any fix had to keep running on commodity hardware and stay usable "
            "with no paid subscription, so “call a bigger cloud model” "
            "was not a complete answer.", False)]]),
    ]
    for index, (glyph, title, body) in enumerate(problems):
        col, row = index % 2, index // 2
        icon_card(slide,
                  M + col * (card_w + Inches(0.26)),
                  Inches(2.42) + row * (card_h + Inches(0.20)),
                  card_w, card_h, glyph, title, body)

    band = rounded(slide, M, Inches(5.72), CONTENT_W, Inches(0.94),
                   fill=INK, border=None, radius=0.14)
    frame = band.text_frame
    frame.margin_left = frame.margin_right = Inches(0.28)
    frame.margin_top = frame.margin_bottom = Inches(0.12)
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(frame,
          [("How do you build one assistant that is ", False, WHITE),
           ("factually current", True, CYAN),
           (", ", False, WHITE),
           ("verifiable", True, CYAN),
           (" and ", False, WHITE),
           ("multi-modal", True, CYAN),
           (" — while still working offline, on a laptop, with no paid tier?",
            False, WHITE)],
          size=16, font=HEAD_FONT, first=True, line_spacing=1.30)

    footer(slide, "Problem Statement", 2)
    slide.notes_slide.notes_text_frame.text = (
        "Land the fourth limit hardest. The first three are obvious; the "
        "interesting constraint is that the fix had to preserve offline, "
        "zero-cost operation. That constraint is what produced the fallback "
        "architecture rather than a plain API swap. Read the closing question "
        "aloud — it is the thesis of the whole project."
    )

    # ---------- 3 · METHODOLOGY ----------
    slide = new_slide(prs)
    heading(slide, "Methodology", "How we arrived at the solution",
            "The design was not chosen up front. Each decision came from a "
            "measured failure of the version before it.")

    steps = [
        [("Tried a keyless architecture first. ", True, INK),
         ("DuckDuckGo and Wikipedia scraping for facts, Pollinations.ai for "
          "images. It ran with zero credentials — but HTML scraping broke "
          "whenever a results page changed, and quality had a low ceiling.", False)],
        [("Diagnosed the real cause. ", True, INK),
         ("The accuracy failure was not model size, it was the absence of "
          "grounding. That reframed the goal from “a bigger local model” "
          "to “retrieval attached to generation”.", False)],
        [("Adopted Gemini as the primary engine. ", True, INK),
         ("One API key supplies grounded search with real citations, image "
          "generation, text-to-speech, speech-to-text and video — "
          "collapsing five integrations into one.", False)],
        [("Kept the local model instead of deleting it. ", True, INK),
         ("phi3:mini became a deliberate fallback, which is what makes offline "
          "operation and graceful degradation real rather than aspirational.", False)],
        [("Turned two measured constraints into design. ", True, WHITE),
         ("A live quota error revealed the free tier allows 20 requests per day "
          "per model, so the app rotates models. And a side-by-side test showed "
          "rendering at 1.6 MP then upscaling beats requesting 4K directly, so "
          "the image pipeline has two stages.", False)],
    ]
    y = Inches(2.36)
    for index, runs in enumerate(steps, start=1):
        h = Inches(0.94) if index == 5 else Inches(0.80)
        numbered_row(slide, M, y, CONTENT_W, h, index, runs)
        y += h + Inches(0.14)

    footer(slide, "Methodology", 3)
    slide.notes_slide.notes_text_frame.text = (
        "This is the slide a panel will question, so be ready to defend step 2: "
        "we can show that grounding, not parameter count, was the bottleneck, "
        "because the same small model answers current-affairs questions "
        "correctly once retrieved context is supplied. Step 5 is the strongest "
        "engineering story — both decisions came from measurement, not "
        "assumption."
    )

    # ---------- 4 · ARCHITECTURE ----------
    slide = new_slide(prs)
    heading(slide, "System design", "Layered architecture",
            "Seven layers. The engine-abstraction layer is the keystone: every "
            "capability is reached through one interface, so a provider can be "
            "swapped without touching the UI or the orchestration logic.")

    layers = [
        ("Presentation", "Streamlit UI — Chat · Studio · Stats · "
         "Tools tabs, sidebar engine and voice controls, streamed token rendering",
         False),
        ("Orchestration", "Intent classification · slash-command parser "
         "(/image /video /search) · quota-aware engine router", False),
        ("Engine abstraction", "stream_answer(backend, model, messages, …) "
         "— one generator interface over every provider", True),
        ("Capability services", "Grounded text · image generation + 4K "
         "upscale · text-to-speech · speech-to-text · video synthesis",
         False),
        ("Resilience", "Per-model quota tracker · automatic model rotation "
         "· ordered fallback chains · honest failure labelling", True),
        ("Providers", "Gemini API · Veo · Ollama phi3:mini (local) · "
         "Pollinations · DuckDuckGo / Wikipedia", False),
        ("Persistence", "SQLite chat_history.db — messages, media and sources "
         "per turn · generated_media/ on disk · .env configuration", False),
    ]
    y = Inches(2.50)
    for tag, what, accent in layers:
        layer_row(slide, M, y, CONTENT_W, Inches(0.60), tag, what, accent=accent)
        y += Inches(0.665)

    footer(slide, "Architecture", 4)
    slide.notes_slide.notes_text_frame.text = (
        "Trace one request downward through the stack, then point at the two "
        "highlighted bands. Engine abstraction is why adding a third provider is "
        "a contained change. Resilience is a genuine layer, not error handling "
        "sprinkled through the code — it owns routing decisions."
    )

    # ---------- 5 · WORKFLOW ----------
    slide = new_slide(prs)
    heading(slide, "Workflow", "Lifecycle of a single request",
            "Eight stages from keystroke to rendered answer. Stages 3 and 6 are "
            "where the resilience layer intervenes.")

    pipeline(slide, Inches(2.52), [
        ("Input", "Typed text, microphone capture, or an uploaded PDF / DOCX / XLSX"),
        ("Parse", "Intent classified; slash commands extracted and given safe defaults"),
        ("Route", "Engine selected, skipping any model already known to be dry"),
        ("Ground", "Google Search run inside the model; citations returned with the text"),
    ], start=1)

    pipeline(slide, Inches(4.60), [
        ("Stream", "Tokens rendered as they arrive, so the reply reads while generating"),
        ("Enrich", "Auto-illustration and voice-over, gated on the turn succeeding"),
        ("Persist", "Turn, media paths and sources written to SQLite; files kept on disk"),
        ("Render", "Answer, numbered citations and media cards with deferred downloads"),
    ], start=5)

    footer(slide, "Workflow", 5)
    slide.notes_slide.notes_text_frame.text = (
        "Two details worth calling out. Stage 3 consults the quota tracker "
        "before spending a request, so the app never fires a call it knows will "
        "fail. Stage 6 is gated on success — an early version narrated its "
        "own error message aloud, spending a second request to read out the "
        "failure of the first."
    )

    # ---------- 6 · TECHNOLOGY STACK ----------
    slide = new_slide(prs)
    heading(slide, "Implementation", "Technology stack",
            "Every version below is the one actually installed and verified in "
            "the project virtual environment.")

    rows = [
        ("Core", ["Python 3.12", "Streamlit 1.62", "SQLite 3", "requests"]),
        ("AI & generative", ["google-genai 2.19", "Gemini — text + Search grounding",
                             "Gemini — image", "Gemini — TTS / STT",
                             "Veo — text-to-video"]),
        ("Local / offline", ["Ollama", "phi3:mini — 3.8B", "pyttsx3",
                             "DuckDuckGo · Wikipedia", "Pollinations.ai"]),
        ("Media pipeline", ["Pillow 12.3 — Lanczos + UnsharpMask", "NumPy 2.5",
                            "imageio 2.37", "imageio-ffmpeg 0.6"]),
        ("Document intake", ["PyMuPDF", "python-docx", "python-pptx", "openpyxl",
                             "pandas"]),
        ("Deployment", ["PowerShell bootstrap — setup_and_run.ps1",
                        "venv auto-rebuild", ".env secret loading"]),
    ]
    y = Inches(2.46)
    for category, items in rows:
        stack_row(slide, y, category, items)
        y += Inches(0.74)

    footer(slide, "Technology Stack", 6)
    slide.notes_slide.notes_text_frame.text = (
        "If asked why so many libraries: each row maps to one capability, and "
        "the local/offline row exists purely so the application still functions "
        "with no key and no internet. The media pipeline is the part written "
        "from scratch rather than called — Lanczos resampling, unsharp "
        "masking, Ken Burns motion and the ffmpeg mux are all ours."
    )

    # ---------- 7 · ENGINEERING CHALLENGES ----------
    slide = new_slide(prs)
    heading(slide, "Engineering", "Three problems worth the write-up",
            "Each of these was diagnosed from observed behaviour, not "
            "anticipated in design.")

    card_w = (CONTENT_W - Inches(0.44)) // 3
    challenges = [
        ("⏳", "The quota cliff", [
            [("Problem. ", True, TEXT),
             ("A live HTTP 429 revealed the free tier allows only 20 requests "
              "per day — and one chat turn can silently spend three or "
              "four across different models.", False)],
            [("Solution. ", True, TEXT),
             ("The quota is counted per model, so exhaustion is tracked per "
              "model in a cache that survives Streamlit's re-execution, and the "
              "router rotates to a model with allowance left. Rotation stops "
              "once tokens reach the page, to avoid splicing two answers "
              "together mid-sentence.", False)],
        ]),
        ("\U0001F5BC", "4K that looks 4K", [
            [("Problem. ", True, TEXT),
             ("Asking a generator directly for 3840×2160 produced worse "
              "images — global coherence collapses and structures "
              "duplicate above roughly 1.6 megapixels.", False)],
            [("Solution. ", True, TEXT),
             ("Two stages: render at ≤1.6 MP, then Lanczos resample with an "
              "unsharp mask. The target is treated as a pixel budget rather "
              "than a frame, so a portrait request returns a portrait image "
              "instead of being letterboxed into a landscape one.", False)],
        ]),
        ("\U0001F3AC", "Video without a budget", [
            [("Problem. ", True, TEXT),
             ("Veo produces genuine motion video, but it is billed per second "
              "and absent from the free tier, so it cannot be the only path.",
              False)],
            [("Solution. ", True, TEXT),
             ("Veo is attempted first. On refusal the app renders locally — "
              "AI-generated scene frames, Ken Burns motion, crossfades, captions "
              "and an optional voice-over muxed with ffmpeg — and states in "
              "the reply why it fell back, never silently.", False)],
        ]),
    ]
    for index, (glyph, title, body) in enumerate(challenges):
        icon_card(slide, M + index * (card_w + Inches(0.22)), Inches(2.42),
                  card_w, Inches(3.86), glyph, title, body)

    footer(slide, "Engineering Challenges", 7)
    slide.notes_slide.notes_text_frame.text = (
        "Pick the quota card if time is short — it shows a constraint being "
        "read carefully and converted into a routing strategy. The word 'per "
        "model' in the error payload is the whole insight: it means exhaustion "
        "of one model says nothing about the next, so rotation multiplies the "
        "usable free allowance."
    )

    # ---------- 8 · RESILIENCE ----------
    slide = new_slide(prs)
    heading(slide, "Design principle", "Graceful degradation, end to end",
            "No single dependency can take the application down. Every "
            "capability has an ordered chain ending in something that needs no "
            "key and no internet.")

    chains = [
        ("Text", [("Gemini 2.5 Flash", "first"), ("2.0 Flash", "mid"),
                  ("Flash Lite", "mid"), ("1.5 Flash", "mid"),
                  ("Ollama phi3:mini · local", "last")]),
        ("Search & citations", [("Gemini Google Search grounding", "first"),
                                ("DuckDuckGo + Wikipedia · keyless", "last")]),
        ("Image", [("Gemini native image", "first"), ("Imagen", "mid"),
                   ("Pollinations.ai · keyless", "last")]),
        ("Video", [("Veo — real motion synthesis", "first"),
                   ("Local cinematic renderer · imageio + ffmpeg", "last")]),
        ("Voice", [("Gemini neural TTS · 8 voices", "first"),
                   ("pyttsx3 · offline system voice", "last")]),
    ]
    y = Inches(2.44)
    for label, hops in chains:
        chain_row(slide, y, label, hops)
        y += Inches(0.76)

    band = rounded(slide, M, Inches(6.28), CONTENT_W, Inches(0.66),
                   fill=INK, border=None, radius=0.14)
    frame = band.text_frame
    frame.margin_left = frame.margin_right = Inches(0.28)
    frame.margin_top = frame.margin_bottom = Inches(0.08)
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(frame,
          [("A downgrade is always ", False, WHITE),
           ("labelled in the reply", True, CYAN),
           (" — a silent fallback to a model whose knowledge ends in 2023 "
            "would be indistinguishable from a wrong answer.", False, WHITE)],
          size=13.5, font=HEAD_FONT, first=True, line_spacing=1.24)

    footer(slide, "Resilience", 8)
    slide.notes_slide.notes_text_frame.text = (
        "The amber pill at the end of each chain is the keyless, offline "
        "terminus — that is what guarantees the app always answers. The "
        "closing band is an ethical point as much as a technical one: an "
        "unlabelled downgrade is a correctness bug, because the user cannot tell "
        "a 2023-era answer from a wrong one."
    )

    # ---------- 9 · RESULTS ----------
    slide = new_slide(prs)
    heading(slide, "Results", "Current status, measured honestly",
            "Verified against files the application actually produced on disk, "
            "not against intended behaviour.")

    left_w = Inches(7.55)

    frame = textbox(slide, M, Inches(2.40), left_w, Inches(0.24))
    write(frame, "WORKING", size=9.5, bold=True, color=INK, first=True)

    check_list(slide, M, Inches(2.70), left_w, [
        ("✔", [("Grounded text", True, TEXT),
                    (" with live Google Search and numbered citations", False)]),
        ("✔", [("Neural voice-over", True, TEXT),
                    (" — Gemini TTS, WAV output verified on disk", False)]),
        ("✔", [("Speech-to-text", True, TEXT),
                    (" input from microphone capture", False)]),
        ("✔", [("Image generation", True, TEXT),
                    (" with the two-stage 4K upscale pipeline", False)]),
        ("✔", [("Video rendering", True, TEXT),
                    (" with narration muxed via ffmpeg", False)]),
        ("✔", [("Quota-aware routing", True, TEXT),
                    (" with automatic model rotation", False)]),
        ("✔", [("Offline fallback", True, TEXT),
                    (" to the local model, clearly labelled", False)]),
        ("✔", [("Persistence", True, TEXT),
                    (" — turns, media and sources in SQLite", False)]),
    ])

    frame = textbox(slide, M, Inches(5.34), left_w, Inches(0.24))
    write(frame, "CONSTRAINED BY ACCOUNT TIER", size=9.5, bold=True,
          color=INK, first=True)

    check_list(slide, M, Inches(5.64), left_w, [
        ("◑", [("Imagen and Veo", True, TEXT),
                    (" need billing enabled; the fallback chains cover both", False)]),
        ("◑", [("Veo caps at 1080p", True, TEXT),
                    (" — 4K applies to images only", False)]),
    ])

    panel_x = M + left_w + Inches(0.34)
    panel_w = W - M - panel_x
    rounded(slide, panel_x, Inches(2.40), panel_w, Inches(3.72),
            fill=INK, border=None, radius=0.10)

    frame = textbox(slide, panel_x + Inches(0.30), Inches(2.66),
                    panel_w - Inches(0.60), Inches(0.26))
    write(frame, "BY THE NUMBERS", size=9.5, bold=True, color=CYAN, first=True)

    numbers = [("~6,900", "lines in a single reviewable module"),
               ("5", "generative capabilities behind one interface"),
               ("0", "keys required to boot and run")]
    y = Inches(3.10)
    for big, cap in numbers:
        frame = textbox(slide, panel_x + Inches(0.30), y,
                        panel_w - Inches(0.60), Inches(0.62))
        write(frame, big, size=38, font=HEAD_FONT, color=CYAN, first=True,
              line_spacing=1.0)
        frame = textbox(slide, panel_x + Inches(0.30), y + Inches(0.56),
                        panel_w - Inches(0.60), Inches(0.40))
        write(frame, cap, size=10.5, color=DIM, first=True, line_spacing=1.20)
        y += Inches(1.12)

    footer(slide, "Results", 9)
    slide.notes_slide.notes_text_frame.text = (
        "Be explicit that the tick list was checked against artefacts in "
        "generated_media/ — WAV files, MP4s, a narrated MP4 — rather "
        "than assumed from the code. The two amber items are account-tier "
        "limits, not defects, and the fallback chains from the previous slide "
        "are exactly what covers them."
    )

    # ---------- 10 · FUTURE SCOPE & CONCLUSION ----------
    slide = new_slide(prs, dark=True)
    heading(slide, "Conclusion", "What it demonstrates, and what comes next",
            "The result is not a wrapper around one API. It is an orchestration "
            "layer in which providers are interchangeable, failure is expected "
            "and handled, and the user is told the truth about which engine "
            "answered.", dark=True)

    col_w = (CONTENT_W - Inches(0.34)) // 2

    frame = textbox(slide, M, Inches(2.86), col_w, Inches(0.24))
    write(frame, "FUTURE SCOPE", size=9.5, bold=True, color=CYAN, first=True)
    check_list(slide, M, Inches(3.18), col_w, [
        ("→", [("A third engine", True, WHITE),
                    (" behind the same abstraction, to prove provider "
                     "independence", False)]),
        ("→", [("Retrieval over user documents", True, WHITE),
                    (" with a vector store, for private-corpus grounding", False)]),
        ("→", [("Billing-enabled Veo", True, WHITE),
                    (" for true text-to-video in place of the local renderer",
                     False)]),
        ("→", [("Bidirectional live audio", True, WHITE),
                    (" for real-time spoken conversation", False)]),
        ("→", [("Multi-user deployment", True, WHITE),
                    (" with authentication and hosted storage", False)]),
    ], dark=True, mark_color=CYAN)

    box_x = M + col_w + Inches(0.34)
    rounded(slide, box_x, Inches(2.74), col_w, Inches(3.36),
            fill=INK, border=RGBColor(0x2B, 0x37, 0x60), radius=0.09)

    frame = textbox(slide, box_x + Inches(0.28), Inches(2.98),
                    col_w - Inches(0.56), Inches(0.24))
    write(frame, "WHAT WE LEARNED", size=9.5, bold=True, color=AMBER, first=True)
    check_list(slide, box_x + Inches(0.28), Inches(3.30),
               col_w - Inches(0.56), [
        ("•", [("Accuracy came from ", False),
                    ("grounding", True, WHITE),
                    (", not from a larger model.", False)]),
        ("•", [("A careful read of the ", False),
                    ("error payload", True, WHITE),
                    (" explained more than days of guessing — the quota "
                     "shape was in the response all along.", False)]),
        ("•", [("Constraints are ", False),
                    ("design inputs", True, WHITE),
                    (". “Per model” turned a hard limit into a routing "
                     "strategy.", False)]),
        ("•", [("A fallback is only trustworthy if it is ", False),
                    ("visible", True, WHITE), (" to the user.", False)]),
    ], dark=True, mark_color=AMBER)

    footer(slide, "Ram's Nexon AI · Thank you", 10, dark=True)
    slide.notes_slide.notes_text_frame.text = (
        "Close on the learning column rather than the feature list — a "
        "panel rewards reflection over enumeration. The strongest single "
        "sentence to end on: the architecture treats provider failure as the "
        "normal case, which is why it keeps working when the free tier runs out."
    )

    out = "Nexon_AI_Project_Review.pptx"
    prs.save(out)
    print("Wrote %s  —  %d slides" % (out, len(prs.slides)))


if __name__ == "__main__":
    build()
