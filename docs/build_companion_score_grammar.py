#!/usr/bin/env python3
# build_companion_score_grammar.py -- builds DSO_Score_Grammar_Companion_v4_9_5.pdf
#
# Audible Lava / DSO -- Topological Score Grammar: implementation companion,
# edition for governor v4.9.5 (code as uploaded to the project, 5 Nov 2026).
# Supersedes the v4.2 (1 Sep 2026) and v4.4 companions.
#
# Light theme (white page, dark text), ReportLab Platypus. Every number in the
# worked-example tables (switch latencies, hazards, likelihood ratios,
# pre-sound floors, time constants, schema tables) is COMPUTED below from the
# same formulas the governor uses, so re-running after a code change keeps the
# document honest. Needs reportlab and scipy (both already project deps).
#
#   python3 build_companion_score_grammar.py [out.pdf]

from __future__ import annotations

import math
import os
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, Paragraph,
                                Spacer, Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

OUT = sys.argv[1] if len(sys.argv) > 1 else "DSO_Score_Grammar_Companion_v4_9_5.pdf"
FPS = 15.0                      # TARGET_FPS in audible_lava.py: one governor update per frame

# ── Fonts: a Unicode TTF if one is available (for Φ τ σ θ Σ ≈ ≤ → ×), else Helvetica ──
_FONT_CANDIDATES = [
    ("/usr/share/fonts/truetype/dejavu/", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf",
     "DejaVuSans-BoldOblique.ttf", "DejaVuSansCondensed.ttf", "DejaVuSansCondensed-Bold.ttf", "DejaVuSansMono.ttf"),
    ("/Library/Fonts/", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf",
     "DejaVuSans-BoldOblique.ttf", "DejaVuSansCondensed.ttf", "DejaVuSansCondensed-Bold.ttf", "DejaVuSansMono.ttf"),
]
UNICODE = False
for base, r, b, i, bi, c, cb, m in _FONT_CANDIDATES:
    if all(os.path.exists(base + f) for f in (r, b, i, bi, c, cb, m)):
        for name, f in (("DV", r), ("DVB", b), ("DVI", i), ("DVBI", bi), ("DVC", c), ("DVCB", cb), ("DVM", m)):
            pdfmetrics.registerFont(TTFont(name, base + f))
        for fam, rr, bb, ii, bbii in (("DV", "DV", "DVB", "DVI", "DVBI"), ("DVC", "DVC", "DVCB", "DVI", "DVBI")):
            addMapping(fam, 0, 0, rr); addMapping(fam, 1, 0, bb); addMapping(fam, 0, 1, ii); addMapping(fam, 1, 1, bbii)
        UNICODE = True
        break
if UNICODE:
    F, FB, FC, FCB, FM = "DV", "DVB", "DVC", "DVCB", "DVM"
else:                                        # pragma: no cover - fallback for machines without DejaVu
    F, FB, FC, FCB, FM = "Helvetica", "Helvetica-Bold", "Helvetica", "Helvetica-Bold", "Courier"

_ASCII = {"Φ": "Phi", "τ": "tau", "σ": "sigma", "θ": "theta", "Σ": "sum", "≈": "~", "≤": "<=", "≥": ">=",
          "→": "->", "←": "<-", "×": "x", "−": "-", "·": "*", "δ": "d", "μ": "mu", "κ": "kappa", "α": "alpha",
          "β": "beta", "λ": "lambda", "∞": "inf", "√": "sqrt", "±": "+/-", "…": "...", "—": "--", "–": "-",
          "’": "'", "‘": "'", "“": '"', "”": '"', "∈": "in", "≠": "!=", "⇔": "<=>", "⌈": "ceil(", "⌉": ")",
          "²": "^2", "½": "1/2", "°": " deg", "π": "pi", "Δ": "D", "∝": "~", "⊂": "in", "↔": "<->"}


def T(s: str) -> str:
    """Text filter: identity with a Unicode font, ASCII substitutions otherwise."""
    if UNICODE:
        return s
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    return s


# ── Colours and styles (light theme) ─────────────────────────────────────────
INK = colors.HexColor("#1b1f2a")
MUTED = colors.HexColor("#5a6070")
RULE = colors.HexColor("#c8ccd6")
HEAD_BG = colors.HexColor("#e8ebf3")
BAND_BG = colors.HexColor("#f3f5f9")
NOTE_BG = colors.HexColor("#f6f7fb")
WARN_BG = colors.HexColor("#fdf3e7")
WARN_RULE = colors.HexColor("#e2b77a")
ACCENT = colors.HexColor("#2f5d8a")

ss = getSampleStyleSheet()
H0 = ParagraphStyle("H0", fontName=FB, fontSize=21, leading=25, textColor=INK, spaceAfter=6)
H1 = ParagraphStyle("H1", keepWithNext=1, fontName=FB, fontSize=14.5, leading=18, textColor=INK, spaceBefore=12, spaceAfter=6)
H2 = ParagraphStyle("H2", keepWithNext=1, fontName=FB, fontSize=11.2, leading=14, textColor=INK, spaceBefore=9, spaceAfter=4)
H3 = ParagraphStyle("H3", keepWithNext=1, fontName=FB, fontSize=9.6, leading=12, textColor=ACCENT, spaceBefore=6, spaceAfter=2)
B = ParagraphStyle("B", fontName=F, fontSize=9.1, leading=12.4, textColor=INK, spaceAfter=4.5, alignment=TA_LEFT)
BI = ParagraphStyle("BI", parent=B, leftIndent=12, bulletIndent=2)
SM = ParagraphStyle("SM", fontName=FC, fontSize=7.9, leading=9.8, textColor=INK)
SMB = ParagraphStyle("SMB", parent=SM, fontName=FCB)
SMM = ParagraphStyle("SMM", parent=SM, textColor=MUTED)
EQ = ParagraphStyle("EQ", fontName=FM, fontSize=8.2, leading=10.6, textColor=INK, leftIndent=14, spaceBefore=2,
                    spaceAfter=5, backColor=BAND_BG, borderPadding=(3, 4, 3, 4))
SUB = ParagraphStyle("SUB", fontName=F, fontSize=10.2, leading=13.4, textColor=MUTED, spaceAfter=10)
FOOT = ParagraphStyle("FOOT", fontName=F, fontSize=7.2, textColor=MUTED)


def P(t: str, st=B) -> Paragraph:
    return Paragraph(T(t), st)


def bullets(items, st=BI):
    return [Paragraph(T(t), st, bulletText="•") for t in items]


def eq(t: str) -> Paragraph:
    return Paragraph(T(t), EQ)


def box(flowables_or_text, bg=NOTE_BG, rule=RULE, width=None, title=None):
    """A shaded call-out box (note or warning)."""
    items = []
    if title:
        items.append(Paragraph(T(f"<b>{title}</b>"), B))
    if isinstance(flowables_or_text, str):
        items.append(Paragraph(T(flowables_or_text), B))
    else:
        items.extend(flowables_or_text)
    t = Table([[items]], colWidths=[width or PW])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, rule),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def warn(text_or_flowables, title=None, width=None):
    return box(text_or_flowables, bg=WARN_BG, rule=WARN_RULE, width=width, title=title)


def table(rows, widths, header=True, band_rows=(), font_small=True, zebra=False):
    """rows: list of lists of str (markup allowed). band_rows: indices rendered as a full-width band."""
    st_body, st_head = (SM, SMB) if font_small else (B, B)
    data = []
    for i, r in enumerate(rows):
        if i in band_rows:
            data.append([Paragraph(T(f"<b>{r[0]}</b>"), SM)] + [""] * (len(widths) - 1))
        else:
            data.append([Paragraph(T(str(c)), st_head if (header and i == 0) else st_body) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.35, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    for i in band_rows:
        style += [("SPAN", (0, i), (-1, i)), ("BACKGROUND", (0, i), (-1, i), BAND_BG)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0 and i not in band_rows:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafbfd")))
    t.setStyle(TableStyle(style))
    return t


# ── Page geometry and templates ──────────────────────────────────────────────
PAGE_P = letter
PAGE_L = landscape(letter)
MARG = 0.75 * inch
PW = PAGE_P[0] - 2 * MARG                    # portrait text width (7.0 in)
LW = PAGE_L[0] - 2 * 0.6 * inch              # landscape text width (9.8 in)
RUNNING = "Audible Lava / DSO v4.9.5 — Topological Score Grammar: implementation companion"


def _footer(canv, doc):
    canv.saveState()
    w, h = canv._pagesize
    canv.setFont(F, 7.2)
    canv.setFillColor(MUTED)
    canv.drawString(MARG if w < h else 0.6 * inch, 0.45 * inch, T(RUNNING))
    canv.drawRightString(w - (MARG if w < h else 0.6 * inch), 0.45 * inch, str(doc.page))
    canv.restoreState()


def make_doc(path):
    doc = BaseDocTemplate(path, pagesize=PAGE_P, title=T("DSO v4.9.5 — Topological Score Grammar: implementation companion"),
                          author="Sam", subject="Score governor parameters, mechanics and reference tables",
                          leftMargin=MARG, rightMargin=MARG, topMargin=MARG, bottomMargin=0.75 * inch)
    fp = Frame(MARG, 0.75 * inch, PW, PAGE_P[1] - MARG - 0.75 * inch, id="fp")
    fl = Frame(0.6 * inch, 0.7 * inch, LW, PAGE_L[1] - 0.6 * inch - 0.7 * inch, id="fl")
    doc.addPageTemplates([PageTemplate(id="port", frames=[fp], pagesize=PAGE_P, onPage=_footer),
                          PageTemplate(id="land", frames=[fl], pagesize=PAGE_L, onPage=_footer)])
    return doc


# ═════════════════════════════════════════════════════════════════════════════
# Worked numbers -- computed from the governor's own formulas
# ═════════════════════════════════════════════════════════════════════════════

def viterbi_latency(c: float, f: float, ratio: float, max_frames: int = 5000):
    """Frames until a rival whose score is `ratio` x the incumbent's overtakes it.
    Two candidates, constant scores, exactly the PreferenceRuleModule.update
    recursion (incl. renormalisation); the rival enters one switch cost below."""
    a, b = 0.0, math.log(ratio)
    VA, VB = 0.0, -c
    for n in range(1, max_frames):
        nA = a + max(VA, VB - c)
        nB = b + max(VB, VA - c)
        VA, VB = nA * f, nB * f
        m = max(VA, VB); VA -= m; VB -= m
        if VB > VA:
            return n
    return None


def viterbi_burst(c: float, f: float, ratio: float = 2.0):
    """Shortest burst (frames) of a rival at `ratio` x the incumbent's score,
    followed by a tie, that still flips the committed candidate."""
    for N in range(1, 400):
        VA, VB = 0.0, -c
        flipped = False
        for n in range(400):
            b = math.log(ratio) if n < N else 0.0
            nA = max(VA, VB - c)
            nB = b + max(VB, VA - c)
            VA, VB = nA * f, nB * f
            m = max(VA, VB); VA -= m; VB -= m
            if VB > VA:
                flipped = True
                break
        if flipped:
            return N
    return None


def presound_floor(c: float, f: float, T_: float, ratio: float = 0.8, n_rivals: int = 4) -> float:
    """Steady-state harmony_posterior_other when the incumbent keeps winning and
    each rival scores `ratio` x the incumbent: rivals sit at V = f(ln r - c)."""
    v = f * (math.log(ratio) - c)
    for _ in range(200):                       # fixed point of v = f(ln r + max(v, -c))
        v = f * (math.log(ratio) + max(v, -c))
    e = n_rivals * math.exp(v / T_)
    return e / (1.0 + e)


def _gamma_hazard_rate(tau: float, mean: float, k: float, cap: float) -> float:
    from scipy.stats import gamma as G
    th = mean / k
    rc = -math.log1p(-cap)
    sf = float(G.sf(tau, a=k, scale=th))
    if sf <= 1e-9:
        return rc
    return min(float(G.pdf(tau, a=k, scale=th)) / sf, rc)


def p_boundary_within_1s(tau: float, mean: float, lr: float, k: float = 4.0, cap: float = 0.25) -> float:
    """Model probability of a boundary within the next second (15 frames), with a
    constant evidence likelihood ratio, using the module's per-frame odds form."""
    dt = 1.0 / FPS
    q = 1.0
    for i in range(int(FPS)):
        h = _gamma_hazard_rate(tau + i * dt, mean, k, cap)
        hz = -math.expm1(-h * dt)
        hz = min(max(hz, 1e-9), 1 - 1e-6)
        odds = hz / (1 - hz) * lr
        q *= 1.0 - odds / (1 + odds)
    return 1.0 - q


def cap_reached_at(mean: float, k: float = 4.0, cap: float = 0.25):
    rc = -math.log1p(-cap)
    if k / mean < rc:                           # Gamma hazard tends to k/mean from below
        tau = 0.5
        while tau < 2000:
            if _gamma_hazard_rate(tau, mean, k, 1 - 1e-9) >= rc:
                return tau
            tau += 0.5
        return None
    tau = 0.1
    while tau < 2000:
        if _gamma_hazard_rate(tau, mean, k, 1 - 1e-9) >= rc:
            return tau
        tau += 0.1
    return None


def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def lr_of_z(z: float) -> float:
    e = min(max(phi(z), 0.02), 0.98)
    return min(max(e / (1 - e), 0.05), 20.0)


def ema_tau_s(s: float) -> float:
    """Time constant (s) of x <- s x + (1-s) new at FPS."""
    return 1.0 / ((1.0 - s) * FPS)


def fmt(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{nd}f}"


# ── Schema lexicon data (schema_lexicon.py, unchanged since v4.2) ─────────────
LEX = [  # name, origin, melody, bass, tension, tags, doc
    ("prinner", "gjerdingen", (6, 5, 4, 3), (4, 3, 2, 1), (0.6, 0.5, 0.4, 0.2), ("descending", "resolving"),
     "Descending 6-5-4-3 over 4-3-2-1; the galant 'riposte'. Relaxation frame."),
    ("romanesca", "gjerdingen", (1, 5, 6, 3), (1, 5, 6, 3), (0.3, 0.4, 0.5, 0.35), ("opening", "stable"),
     "Leaping bass by descending thirds (1-5-6-3); stately opening gambit."),
    ("fonte", "gjerdingen", (4, 3, 3, 2), (7, 1, 6, 7), (0.7, 0.5, 0.6, 0.4), ("sequence", "descending"),
     "Sequential down-a-step pair (minor then major); post-boundary descent."),
    ("cadence", "gjerdingen", (3, 2, 7, 1), (1, 4, 5, 1), (0.4, 0.7, 0.9, 0.0), ("closing", "resolving"),
     "Converging cadence: outer voices close onto the root; the arrival gesture."),
    ("plume", "original", (1, 2, 3, 5, 6, 8), (1, 1, 1, 3, 3, 5), (0.2, 0.35, 0.5, 0.65, 0.8, 0.9), ("rising", "tension"),
     "Rising contour with accelerating rhythm: a blob ascending."),
    ("sink", "original", (8, 6, 5, 3, 2, 1), (5, 3, 3, 1, 1, 1), (0.8, 0.65, 0.5, 0.35, 0.2, 0.1), ("descending", "resolving"),
     "Falling contour, decelerating: a blob sinking to rest."),
    ("merge", "original", (5, 4, 3, 1), (1, 2, 3, 1), (0.6, 0.7, 0.5, 0.1), ("converging", "resolving"),
     "Two lines converging to a unison: blob merge."),
    ("split", "original", (1, 2, 3, 5), (1, 7, 6, 4), (0.2, 0.4, 0.6, 0.7), ("diverging", "tension"),
     "Unison diverging into two lines: blob split."),
    ("stall", "original", (3, 4, 3, 2, 3), (1, 1, 1, 1, 1), (0.4, 0.5, 0.4, 0.5, 0.4), ("static", "neighbour"),
     "Oscillation around one degree over a pedal: a blob hovering at turnaround."),
    ("overturn", "original", (1, 3, 5, 6, 5, 3, 1), (1, 1, 3, 4, 3, 1, 1), (0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.15), ("arc", "cycle"),
     "Rise-then-fall arc: a full convection overturn."),
    ("plateau", "original", (5, None, 5, None), (1, None, None, 1), (0.3, 0.3, 0.3, 0.3), ("static", "sparse"),
     "Sparse sustained tones: the lamp at rest / low activity."),
    ("swarm", "original", (3, 5, 4, 6, 5, 7, 6, 8), (1, 1, 2, 2, 3, 3, 4, 4), (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85),
     ("dense", "tension"), "Dense, climbing cluster: many blobs active at once (Xenakian mass)."),
]
LEXD = {s[0]: s for s in LEX}


def schema_base_table():
    names = [s[0] for s in LEX]
    table_ = {}
    for a in names:
        ta = LEXD[a][5]
        row = {}
        for b in names:
            tb = LEXD[b][5]
            w = 0.35 if a == b else 1.0
            if "resolving" in ta and "tension" in tb: w *= 1.6
            if "tension" in ta and "resolving" in tb: w *= 1.6
            if "closing" in ta and "opening" in tb: w *= 2.0
            if "rising" in ta and "descending" in tb: w *= 1.3
            row[b] = w
        z = sum(row.values())
        table_[a] = {b: w / z for b, w in row.items()}
    return table_


def schema_biased_row(src: str, tension: float, H: float, events=("boundary",)):
    """SchemaMarkov.bias_from_state as called at a boundary (H = what the
    governor passes: the RAW conditional entropy in bits, see §10)."""
    t = {a: dict(r) for a, r in schema_base_table().items()}

    def bias(tag, factor):
        for a, row in t.items():
            for b in row:
                if tag in LEXD[b][5]:
                    row[b] *= factor
            z = sum(row.values())
            for b in row:
                row[b] /= z
    bias("tension", 0.6 + 1.2 * tension)
    bias("resolving", 1.6 - 1.0 * tension)
    bias("dense", 0.5 + H)
    bias("sparse", 1.4 - H)
    for ev in events:
        if ev == "merge": bias("converging", 3.0)
        elif ev == "split": bias("diverging", 3.0)
        elif ev == "boundary": bias("opening", 2.0)
    return t[src]


def field_neighbours(name: str):
    """melody_rhythm.FieldScale.schema_neighbours: the two non-chord degrees a
    schema colours the melody's five-note scale with."""
    pref = (2, 6, 4, 7)
    counts = {}
    for d in LEXD[name][2]:
        if d is None:
            continue
        dm = ((int(d) - 1) % 7) + 1
        if dm not in (1, 3, 5):
            counts[dm] = counts.get(dm, 0) + 1
    ranked = sorted(counts, key=lambda d: (-counts[d], pref.index(d) if d in pref else 9))
    out = ranked[:2]
    for d in pref:
        if len(out) >= 2:
            break
        if d not in out:
            out.append(d)
    return out


STORY = []
add = STORY.append


def addall(xs):
    STORY.extend(xs)

# ═════════════════════════════════════════════════════════════════════════════
# Title, about, §1 ideas, §2 pipeline
# ═════════════════════════════════════════════════════════════════════════════

add(P("Topological Score Grammar — Implementation Companion", H0))
add(P("Audible Lava / DSO · governor v4.9.5 · edition of 5 November 2026. Explains every tunable governor "
      "parameter, the mechanics behind each module, and what each structural decision does to the sound. "
      "Supersedes the v4.2 companion (1 September 2026) and the v4.4 weight reference.", SUB))

add(box([
    P("<b>What this edition covers.</b> The code as uploaded to the project on 5 November 2026: "
      "score_governor.py v4.9.5, preference_rules.py v4.9.5, hazard_grouping.py v4.9.3, system_state.py v4.9.3, "
      "schema_lexicon.py, harmony_tonnetz.py, pattern_language.py, elastic_clock.py, melody_rhythm.py v4.9.3, "
      "voice_manager.py (score layer), routing.py v4.10.1, controller.py (EDIT surface), synth_palette.py v4.10.6."),
    P("<b>Since v4.2.</b> Grouping is no longer a two-state Viterbi beam; it is a hazard × evidence event model decoded "
      "over whole segmentations (v4.4), with duration guards and evidence gating added in v4.9.3. Discrete beams keep "
      "their incumbent (v4.9.5), so switching costs now work. The pattern layer and paired voices actually sound "
      "(v4.4, v4.8, v4.9.3); the melody engine reads the harmonic field and the schema (v4.9.3); the rich palette "
      "sends governor state to a master space and sounds the predicted triad (v4.10)."),
    P("<b>New in this document.</b> Table D now gives every parameter's role in one line, and §16 explains each in "
      "depth: mechanism, what raising or lowering it does, what you hear, and whether it applies live. §3–§13 explain "
      "the machinery with worked numbers computed from the code's own formulas. §18 lists the parameters and outputs "
      "that are computed but not consumed, and corrects earlier companions. Writing this turned up one new defect, "
      "described in §5.7: the grouping beam can freeze and stop producing boundaries."),
    P("<b>Conventions.</b> A <i>frame</i> is one governor update; the main loop runs at 15 fps (TARGET_FPS in "
      "audible_lava.py), and every time constant below is quoted at that rate. A smoothing value s means "
      "x ← s·x + (1 − s)·new, whose time constant is τ = 1 / ((1 − s)·15) seconds. <i>Live</i> means an edit from "
      "the EDIT surface (g family) or a SET_PARAM event applies on the next frame; <i>restart</i> means the value is "
      "read once when the governor is built. Acronyms are spelled out on first use and collected in the glossary."),
]))
add(Spacer(1, 4))

# §1 ───────────────────────────────────────────────────────────────────────────
add(P("1  The idea: what the grammar keeps, and from whom", H1))
add(P("The score grammar is a deliberately small set of borrowed structures, each kept because it does a job no "
      "simpler mechanism does, and each fed by evidence from the lamp rather than from notes. The music-theoretic "
      "vocabulary is used for what it organises, not for its tonal rules."))
addall(bullets([
    "<b>GTTM</b> (Lerdahl &amp; Jackendoff, <i>A Generative Theory of Tonal Music</i>): the four structural "
    "categories — grouping, meter, time-span reduction, prolongational reduction — and the form of the rules: soft, "
    "weighted <i>preference</i> rules that compete, rather than well-formedness rules that forbid. Blob and system "
    "evidence replaces musical evidence; the tonal well-formedness rules are dropped.",
    "<b>Temperley</b>: incremental, left-to-right choice among candidate interpretations with a cost for changing "
    "one's mind, implemented once as PreferenceRuleModule (a Viterbi decode over a small candidate beam) and used for "
    "meter and harmony. Grouping used it until v4.4 and is now an event model (§5), because a boundary is an event, not "
    "a state one stays in.",
    "<b>Hasty and London</b>: meter as <i>projection</i> rather than a fixed lattice. ElasticClock pulls onsets toward "
    "a grid with a strength set by how synchronised the blobs are (the Kuramoto order parameter), inside London's "
    "bounds: tactus 0.4–2.0 s, subdivision ≥ 0.1 s, bar ≤ 6 s. Nothing is hard-quantised.",
    "<b>Meyer and Huron</b>: expectation as a pair — <i>surprisal</i> (how unexpected the last transition of the "
    "lamp's coarse state was) and <i>conditional entropy</i> (how uncertain the next one is) — from a Markov model "
    "over a symbolised macrostate. Surprisal feeds tension; conditional entropy is the system's ambiguity. The "
    "harmony decoder's probability mass on chords it has not chosen is the anticipation phase, sounded by the "
    "pre-sound layer.",
    "<b>Cohn and Lewin</b> (neo-Riemannian theory): harmony as a walk on the Tonnetz by the P, L and R "
    "transformations. The governor emits transformations, never chord names; moving away from equilibrium moves away "
    "from home, returning retraces the parsimonious path.",
    "<b>Gjerdingen, Toussaint, McLean &amp; Wiggins</b>: a 12-frame schema lexicon with first-order succession, and a "
    "pattern algebra in the style of Tidal (a pattern is a function from a time span to events) over Euclidean rhythms.",
    "<b>Di Scipio, Xenakis, Blackwell &amp; Young</b>: every blob both generates and governs — governance is a "
    "continuous softmax weight carried by every contributor, with no governor class and no handover machinery — and "
    "statistical quantities such as density are governed rather than chosen note by note (only partly realised; §18).",
]))
add(P("<b>Three kinds of output, three kinds of parameter.</b> Every governor output is one of: a <i>committed "
      "interpretation</i> (a boundary, a meter, a triad, a schema), chosen by a decoder with hysteresis; a "
      "<i>continuous estimate</i> (tempo, tension, prominence, ambiguity), smoothed; or a <i>weight distribution</i> "
      "(role weights, posteriors), shaped by a softmax temperature. The parameters come in matching kinds: rule weights "
      "decide what counts as evidence; switch costs, forgetting factors, beam widths, hazards and commit lags decide how "
      "readily a commitment changes; smoothing values decide how fast an estimate moves; temperatures decide how "
      "sharply weight concentrates. Knowing which kind a parameter is tells you what turning it can and cannot do — "
      "no rule weight will stop a meter from thrashing, and no switch cost will make a boundary land on the right "
      "event."))
add(P("<b>Still left out.</b> Schenkerian voice-leading reduction beyond the head/ornament distinction; "
      "variable-order (IDyOM-style) expectation contexts; learned rule weights (all hand-set, live-editable); explicit "
      "crossfade machinery (removed by design, §14)."))

# §2 ───────────────────────────────────────────────────────────────────────────


def pipeline_figure(width=PW):
    h = 360
    d = Drawing(width, h)
    fs = 6.6

    def bx(x, y, w, hh, lines, fill=colors.HexColor("#f3f5f9"), bold_first=True, fs=6.6):
        d.add(Rect(x, y, w, hh, fillColor=fill, strokeColor=RULE, strokeWidth=0.6, rx=3, ry=3))
        n = len(lines)
        top = y + hh / 2 + (n - 1) * (fs + 1.6) / 2 - fs / 3
        for i, ln in enumerate(lines):
            d.add(String(x + w / 2, top - i * (fs + 1.6), T(ln), fontName=(FB if (i == 0 and bold_first) else F),
                         fontSize=fs, fillColor=INK, textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=MUTED, strokeWidth=0.8))
        ang = math.atan2(y2 - y1, x2 - x1)
        a1, a2 = ang + 2.6, ang - 2.6
        d.add(Polygon([x2, y2, x2 + 4 * math.cos(a1), y2 + 4 * math.sin(a1), x2 + 4 * math.cos(a2), y2 + 4 * math.sin(a2)],
                      fillColor=MUTED, strokeColor=MUTED, strokeWidth=0.4))

    def label(y, text):
        d.add(String(0, y, T(text), fontName=FB, fontSize=6.4, fillColor=ACCENT))

    L0 = 62
    W0 = width - L0
    rows = [  # (y, height, label, boxes)
        (322, 34, "OBSERVABLES", [["Tracked blobs", "centroid, area, velocity,", "persistence, elongation"],
                                  ["Merge tree + H0 diagram", "depths, saddles, lifetimes"],
                                  ["Lifecycle events", "birth, death, merge, split"]]),
        (268, 36, "SYSTEM STATE", [["SystemStateTracker", "8-scalar macrostate · relational & aggregate features ·",
                                    "81-symbol alphabet → Markov: surprisal, conditional entropy"]]),
        (212, 38, "EVIDENCE", [["z-scores", "winsorised EMA"], ["BOCPD", "5 signals"], ["Saddles", "new tree nodes"],
                               ["Cues + gate", "11 cues, age ≥ 3 s"], ["Effective count", "persistence-gated"],
                               ["Periodicity bank", "+ blob periods, onsets"]]),
        (146, 44, "MODULES", [["Grouping", "hazard × evidence", "beam decode"], ["Meter", "beam + particle", "filter → clock"],
                              ["Time-span", "prominence", "rank, pairs"], ["Prolongation", "tension,", "ambiguity"],
                              ["Harmony", "Tonnetz beam,", "pitch field"], ["Schema", "Markov succession", "at boundaries"],
                              ["Roles", "softmax weights", "per role"]]),
        (98, 30, "SCORE STATE", [["ScoreState  +  stamped per-blob attributes score_*",
                                   "tension · prominence_rank · phrase_position · beat_phase · surprisal · ambiguity · depth · role_weight"]]),
        (30, 48, "SOUND", [["Routing", "10 default governor", "routes → synth params"],
                           ["VoiceManager", "score layer: gravitation,", "mixer, roughness"],
                           ["Pattern layer", "\\mpeHit ornaments +", "paired voices"],
                           ["Melody engine", "FieldScale from field", "+ schema; onset pull"],
                           ["Rich palette", "master space,", "pre-sound triad"]]),
    ]
    centers = []
    for (y, hh, lab, boxes) in rows:
        label(y + hh / 2 - 2, lab)
        n = len(boxes)
        gap = 6
        w = (W0 - gap * (n - 1)) / n
        cs = []
        for i, lines in enumerate(boxes):
            x = L0 + i * (w + gap)
            fill = colors.HexColor("#eaf0f7") if lab in ("MODULES",) else (
                colors.HexColor("#eef5ee") if lab == "SOUND" else colors.HexColor("#f3f5f9"))
            if lab == "SCORE STATE":
                fill = colors.HexColor("#fff6e8")
            bx(x, y, w, hh, lines, fill=fill, fs=(6.0 if lab in ("MODULES", "SOUND", "EVIDENCE") else 6.6))
            cs.append((x + w / 2, y, y + hh))
        centers.append(cs)
    for r in range(len(centers) - 1):
        top, bot = centers[r], centers[r + 1]
        if len(top) == 1 or len(bot) == 1:
            for (cx, y0, y1) in (top if len(bot) == 1 else bot):
                if len(bot) == 1:
                    arrow(cx, y0, cx, bot[0][2] + 1)
                else:
                    arrow(cx, top[0][1], cx, y1 + 1)
        else:
            for (cx, y0, y1) in top:
                arrow(cx, y0, cx, bot[0][2] + 8)
            d.add(Line(L0, bot[0][2] + 8, width, bot[0][2] + 8, strokeColor=MUTED, strokeWidth=0.5))
            for (cx, y0, y1) in bot:
                arrow(cx, bot[0][2] + 8, cx, y1 + 1)
    return d


add(KeepTogether([
    P("2  The pipeline: from blobs to sound", H1),
    P("Each frame the governor reads the tracker and the topology, never writes them, and emits a ScoreState plus "
      "eight per-blob attributes (score_tension, score_prominence_rank, …) that routing.py reads as Sources. Figure 1 "
      "shows the data path; the numbered stages below say where each kind of parameter sits on it."),
    pipeline_figure(),
    P("<i>Figure 1.</i> Data path of one governor frame. Arrows between rows of several boxes are many-to-many: "
      "every module reads from the shared evidence dictionary.", SMM)]))
add(Spacer(1, 4))
add(P("Every parameter sits at one of five stages on this path. The stage tells you what kind of change to expect:"))
addall(bullets([
    "<b>1. Evidence</b> — tracker state and SystemSummary become z-scores, changepoint posteriors, saddle strengths, "
    "periodicity strengths, entropies and gated cue counts. Parameters: the z-score and BOCPD constants, the lifecycle "
    "gate (min_cue_age_secs), the effective-count time constants.",
    "<b>2. Rules</b> — each rule maps (evidence, candidate) to [0, 1]; a module's score is the weighted sum. Rule "
    "weights change <i>what the system believes</i>.",
    "<b>3. Commitment</b> — a decoder turns scores into a committed interpretation. Switch costs, forgetting, beam "
    "width, the hazard model and the commit lag change <i>how readily it changes its mind</i>.",
    "<b>4. ScoreState</b> — committed interpretations plus smoothed continuous quantities. Smoothing values and "
    "temperatures change <i>how fast and how sharply</i> these move.",
    "<b>5. Sound</b> — default routings, the VoiceManager score layer, the pattern scheduler, the melody engine and the "
    "rich palette turn ScoreState into synthesis parameters. Only here is a change immediately audible.",
]))
add(P("<b>Debugging rule.</b> If structure appears in the wrong places, look at stage 2. If it thrashes or never moves, "
      "stage 3. If it is right but you cannot hear it, stage 5 (score_gain, routing depths, pattern_gain). Turning "
      "rule weights to fix a stage-5 problem is the most common way to get lost."))

# ═════════════════════════════════════════════════════════════════════════════
# §3 shared machinery, §4 evidence, §5 grouping
# ═════════════════════════════════════════════════════════════════════════════

add(P("3  The shared machinery", H1))
add(P("3.1  Rules and scores", H2))
add(P("A rule is a function f(evidence, candidate) whose output is clipped to [0, 1], registered with a default "
      "weight under a module name (@rule(\"meter\", 2.0, …)). A module scores each candidate interpretation as"))
add(eq("s(c) = Σ_r  w_r · f_r(evidence, c)"))
add(P("Each module instance owns copies of its rules, so two governors (or two tests) never share weights. Only the "
      "<i>ratios</i> of weights within a module matter: in the meter and harmony decoders a common factor adds the same "
      "constant to every log score; in the particle filter it cancels on renormalisation; in grouping the summed score "
      "is standardised by its own median and spread; the tension composite divides by Σw. Raising one rule therefore "
      "means making it count more relative to the others in its module, never \"making the module more sensitive\". "
      "(Time-span prominence is the one partial exception: it adds a fixed 0.5·persistence/max term that the weights "
      "do not scale.)"))

add(P("3.2  Viterbi decoding with a switching cost (meter, harmony)", H2))
add(P("PreferenceRuleModule keeps a small beam of candidates and a path score V for each. Every frame:"))
add(eq("V_i(t) = f · [ ln s_i(t) + max_j ( V_j(t−1) − c·[i ≠ j] ) ],   then  V ← V − max V<br/>"
       "posterior p = softmax(V / T),   committed = argmax V"))
add(P("with c = switch_cost, f = forget and T = temperature. Three consequences are worth having in mind when tuning:"))
addall(bullets([
    "<b>The hysteresis is capped at c.</b> A rival can always reach V_incumbent − c by jumping from the incumbent's "
    "path, so however long the incumbent has been winning, it never leads by more than c. After a stable stretch the "
    "decoder sits exactly one switching cost from changing its mind, not further. switch_cost is therefore a "
    "<i>latency</i>, not a lock.",
    "<b>forget sets the memory.</b> Multiplying V by f each frame makes the decode a trailing window of roughly "
    "1/(1 − f) frames: 50 frames (3.3 s) for meter at 0.98, 20 frames (1.3 s) for harmony at 0.95. It also shortens "
    "the latency, because the deficit a newcomer starts with decays.",
    "<b>Latency formula.</b> A rival whose score is a factor r above the incumbent's (δ = ln r per frame) and which "
    "entered one switching cost behind overtakes after approximately n = ln(D*/(D* + c)) / ln f frames, where "
    "D* = f·δ/(1 − f). As f → 1 this tends to the intuitive n = c/δ.",
]))
_ratios = (1.02, 1.05, 1.1, 1.25, 1.5, 2.0)
_settings = [("meter, default (c 3.0, f 0.98)", 3.0, 0.98), ("harmony, default (c 2.0, f 0.95)", 2.0, 0.95),
             ("meter, 3 Nov run (c 1.0, f 0.94)", 1.0, 0.94), ("harmony, 3 Nov run (c 1.2, f 0.90)", 1.2, 0.90)]
_rows = [["Setting"] + [f"rival ×{r:g}" for r in _ratios] + ["2× burst that flips it"]]
for name, c, f in _settings:
    cells = []
    for r in _ratios:
        n = viterbi_latency(c, f, r)
        cells.append(f"{n} fr · {n / FPS:.2f} s" if n else "never")
    nb = viterbi_burst(c, f, 2.0)
    _rows.append([name] + cells + [f"{nb} frames ({nb / FPS:.2f} s)"])
add(table(_rows, [1.55 * inch] + [0.74 * inch] * 6 + [1.0 * inch]))
add(P("<i>Table 3.1.</i> Frames (and seconds at 15 fps) before a rival with a constant score advantage becomes the "
      "committed candidate, computed with the module's exact recursion. The last column is the shortest burst of a "
      "rival scoring twice the incumbent, followed by a tie, that still flips the decision.", SMM))
add(P("Two practical readings. First, the defaults are already quick: a candidate that is a quarter better wins the "
      "meter within a second and the harmony within about half a second, and a third of a second of strongly better "
      "evidence is enough to flip either. Second, the 3 November settings (switch 1.0/1.2, forget 0.94/0.90) roughly "
      "halved those times."))
add(P("<b>Keeping the incumbent (v4.9.5).</b> Before v4.9.5 the beam was simply the top candidates of the current "
      "frame, so the committed candidate was often truncated out of it; with no incumbent there is no path to stay on, "
      "the switching cost never applies and the decode reduces to a per-frame argmax (a logged run showed ~2.8 meter "
      "and ~1.1 harmony switches per second whatever switch_cost was). Now _beam() always contains the incumbent; "
      "re-proposed candidates are matched to old ones by same_candidate (meter: same beat count and period within 6 %, "
      "and the committed meter keeps its own period until a different one wins); an unseen candidate enters one "
      "switching cost below the best existing path."))
add(P("<b>Temperature and the pre-sound floor.</b> The posterior softmax(V/T) is consumed in exactly one place: "
      "harmony_posterior_other = 1 − p(committed triad), which sets the gain of the pre-sound layer (§9). Because rivals "
      "sit about one switching cost below the incumbent even when nothing is happening, the pre-sound has a resting "
      "level set by switch_cost, forget and temperature together:"))
_pf_rows = [["Harmony setting", "rivals at 0.6× score", "rivals at 0.8×", "rivals at 0.95×"]]
for name, c, f, Tm in [("default (c 2.0, f 0.95, T 0.8)", 2.0, 0.95, 0.8), ("3 Nov run (c 1.2, f 0.90, T 1.1)", 1.2, 0.90, 1.1),
                       ("quieter (c 2.5, f 0.95, T 0.6)", 2.5, 0.95, 0.6)]:
    _pf_rows.append([name] + [f"{presound_floor(c, f, Tm, r, 3):.2f}" for r in (0.6, 0.8, 0.95)])
add(table(_pf_rows, [2.3 * inch, 1.55 * inch, 1.55 * inch, 1.6 * inch]))
add(P("<i>Table 3.2.</i> Steady-state harmony_posterior_other with three rival triads (the stay candidate plus P, L, R "
      "at low tension) when the incumbent keeps winning: the pre-sound gain before anything happens.", SMM))
add(P("The meter posterior is computed and written to governor_runtime.json but nothing reads it, so "
      "meter.temperature is diagnostic only."))

add(P("3.3  The particle filter (meter_pf)", H2))
add(P("ParticleFilterModule represents continuous candidates. The meter filter holds 150 particles, each a "
      "(period, phase) pair. Every frame each particle's weight is multiplied by its rule score and the weights are "
      "renormalised; when the effective sample size (ESS = 1/Σw²) falls below half the particle count, the cloud is "
      "resampled systematically and jittered (σ = 0.02 s on period, 0.03 s on phase), then clipped to period 0.4–2.0 s "
      "and phase 0–4 s. The estimate is the weighted mean, so it drifts continuously and has nothing to snap to. "
      "Because weights multiply until a resample, the filter has a memory of its own that no parameter sets directly."))

add(P("3.4  Softmax role weights", H2))
add(P("Every contributor — each blob id and the virtual system contributors sys:ke, sys:flux, sys:occupancy_entropy, "
      "sys:kuramoto, sys:tree, sys:equilibrium — has a raw score per role, smoothed as ema ← 0.85·ema + 0.15·score; a "
      "contributor that disappears decays ×0.9 per frame and is dropped below 0.001. The weights are"))
add(eq("w_i = exp(ema_i / T) / Σ_j exp(ema_j / T),   T = roles.temperature"))
add(P("T → 0 approaches a hard election; large T shares a role evenly. A dying blob's weight decays with its score and "
      "the others rise — the handover is the normalisation. What the weights are actually used for is narrower than "
      "the design suggests; see §12."))

add(P("3.5  Smoothing and memory at a glance", H2))
_tc = [["Where", "Constant", "Memory at 15 fps", "What it smooths"],
       ["prolongation.smoothing", "0.92", f"τ ≈ {ema_tau_s(0.92):.2f} s", "tension (3 Nov run: 0.8 → "
        f"{ema_tau_s(0.8):.2f} s)"],
       ["timespan.smoothing", "0.9", f"τ ≈ {ema_tau_s(0.9):.2f} s", "each blob's prominence (3 Nov: 0.75 → "
        f"{ema_tau_s(0.75):.2f} s)"],
       ["role score EMA", "0.85 / 0.15", f"τ ≈ {ema_tau_s(0.85):.2f} s", "per-role contributor scores"],
       ["absent contributor", "×0.9 per frame", f"half-life {math.log(0.5) / math.log(0.9):.1f} frames", "role scores of departed blobs"],
       ["evidence z-scores", "α = 0.02", f"≈ {1 / 0.02 / FPS:.1f} s", "mean/variance behind every _z() signal"],
       ["grouping.evidence_rate", "0.01", f"≈ {1 / 0.01 / FPS:.1f} s", "median and MAD of the grouping evidence"],
       ["grouping.pers_tau_secs", "3 s", "3 s", "each blob's persistence in the effective count"],
       ["grouping.count_tau_secs", "2 s", "2 s", "effective blob count"],
       ["PERS_REF_TAU (code)", "30 s", "30 s", "'typical persistence' reference for the gate"],
       ["patterns.tau_secs", "3 s", "3 s", "area, persistence, elongation, period behind each blob's rhythm"],
       ["ke_ref (system_state)", "×0.999 per frame", f"half-life {math.log(0.5) / math.log(0.999) / FPS:.0f} s", "running max of kinetic energy (normaliser)"],
       ["Markov forgetting", "0.999 per visit", "≈ 1000 visits of a state", "transition counts of the macrostate model"],
       ["interval model forget", "0.995 per boundary", "≈ 200 boundaries", "learned phrase-length moments"],
       ["BOCPD output", "0.5 EMA", "≈ 1 frame", "changepoint probability (halves single-frame spikes)"]]
add(table(_tc, [1.6 * inch, 1.1 * inch, 1.45 * inch, PW - 4.15 * inch]))

# §4 ───────────────────────────────────────────────────────────────────────────
add(P("4  The evidence layer", H1))
add(P("Everything the modules believe comes from one evidence dictionary assembled each frame. Most of it is not "
      "tunable from JSON, but knowing how it behaves explains what the rule weights are weighting."))
add(P("4.1  Rolling z-scores", H2))
add(P("_z(name, v) keeps an exponentially weighted mean and variance (α = 0.02) and returns (v − mean)/σ, but updates "
      "with the deviation <i>winsorised</i> at 3σ. A genuine regime shift therefore keeps reading about 3σ until the "
      "mean catches up (~50 frames, 3.3 s) instead of instantly inflating σ and vanishing. Signals: log(1 + KE) "
      "(kinetic energy), occupancy entropy, vertical flux, velocity coherence, pair-distance variance, conditional "
      "entropy (raw bits), diagram Wasserstein distance, collinearity. The effective blob count uses _z_floor with "
      "σ ≥ 0.15 blobs, because a count that sits still for minutes would otherwise collapse its variance and read any "
      "wobble as many sigma."))
add(P("4.2  Bayesian Online Changepoint Detection (BOCPD)", H2))
add(P("One Adams–MacKay detector per signal in bocpd.signals (log KE, occupancy entropy, flux, pair-distance variance, "
      "coherence). Each keeps a run-length posterior (up to 400 frames) with a Normal–Gamma prior (μ0 0, κ0 1, α0 1, "
      "β0 1) and Student-t predictive. The reported value is the posterior mass on runs shorter than 4 frames, minus "
      "the 4h baseline, rescaled and averaged with the previous frame — about 0 on a quiet stream, about 1 just after "
      "a regime change. bocpd.hazard (h) is the prior probability of a changepoint per frame: 0.0083 means one every "
      "~120 frames (8 s); the 3 November value 0.025 means one every 40 frames (2.7 s), i.e. a detector that expects "
      "change and so reports it more readily. The priors are in raw signal units, so detectors on signals with very "
      "different scales (log KE versus coherence in [0, 1]) are not equally sensitive."))
add(P("4.3  Topological and lifecycle cues", H2))
addall(bullets([
    "<b>Saddle strength.</b> New internal merge-tree nodes since the last frame (keyed by 8-pixel cell and threshold); "
    "strength = the absorbed branch's persistence / 60 intensity levels, capped at 1.",
    "<b>Lifecycle gate (v4.9.3).</b> A birth is never a cue. A death, merge or split counts only if the blob that "
    "disappears (for a merge, the retired one; for a split, the parent) has been tracked for at least "
    "grouping.min_cue_age_secs (3 s). Detection flicker — one-second births and deaths at threshold — is thereby "
    "ignored; runtime JSON reports how many events were dropped (n_cues_gated).",
    "<b>Effective count (v4.9.3).</b> Each blob's persistence is averaged (time constant pers_tau_secs, starting from "
    "zero) and compared with a slow reference, the mean persistence of tracked blobs (30 s). Its weight is "
    "clip((ratio − 0.10)/0.30, 0, 1): nothing below 10 % of typical, full from 40 %. A typical blob earns full weight "
    "about 1.5 s after it appears; a one-second flicker peaks near 0.6. The sum is smoothed over count_tau_secs and "
    "replaces the raw count in the macrostate symbol, the count_change rule and the meter cardinality rule.",
]))
add(P("4.4  The eleven cues", H2))
add(P("n_cues counts how many of these are true this frame: |z| &gt; 2 for KE, occupancy entropy or flux (three cues); "
      "BOCPD maximum &gt; 0.3; saddle strength &gt; 0.2; a lifecycle event that passed the gate; conditional-entropy "
      "z &gt; 2; diagram-Wasserstein z &gt; 2; a centre-of-mass midline crossing; a collinearity event (collinearity "
      "&gt; 0.9 with its z &gt; 1.5); |count z| &gt; 2. The gap and coincidence rules read n_cues; the others read the "
      "underlying values directly."))

# §5 ───────────────────────────────────────────────────────────────────────────
add(P("5  Grouping: phrase boundaries as events", H1))
add(P("5.1  The model", H2))
add(P("A boundary needs two things: that the phrase is <i>due</i> to end, and that <i>something happened</i>. The "
      "first is a hazard h(τ) from a learned distribution of phrase lengths (τ = time since the last boundary); the "
      "second is how unusual this frame's evidence is, as a standard-normal probability Φ(z). They combine as a Bayes "
      "update in odds form:"))
add(eq("odds(boundary this frame) = h/(1 − h) · LR,    LR = clip( Φ(z)/(1 − Φ(z)), 0.05, 20 ),   Φ clipped to [0.02, 0.98]"))
add(P("At z = 0 the likelihood ratio is exactly 1, so ordinary evidence neither helps nor hinders; the clip bounds how "
      "far one frame can move the decision, which is what stops a long loud passage from firing a boundary every frame. "
      "Because LR multiplies the odds on every frame the evidence persists, a cue lasting a second counts fifteen times."))
_lr = [["z (evidence, robust σ units)"] + [f"{z:g}" for z in (-1, 0, 0.5, 1, 1.5, 2, 3)],
       ["Φ(z)"] + [f"{phi(z):.3f}" for z in (-1, 0, 0.5, 1, 1.5, 2, 3)],
       ["likelihood ratio LR"] + [f"{lr_of_z(z):.2f}" for z in (-1, 0, 0.5, 1, 1.5, 2, 3)]]
add(table(_lr, [1.9 * inch] + [0.72 * inch] * 7, header=False))
add(P("<i>Table 5.1.</i> Evidence z to likelihood ratio. Anything from z ≈ 2 up saturates at 20.", SMM))

add(P("5.2  Evidence: the weighted rule sum, standardised", H2))
add(P("The evidence score is s = Σ w_r·f_r(boundary) over eight rules (Table E; regularity is registered but ignored). "
      "A RobustStandardiser turns s into z: the median moves by sign steps of size evidence_rate × MAD per frame, the "
      "MAD (median absolute deviation) is an exponential average of |s − median| at the same rate, samples further than "
      "4 MAD out do not update the MAD (after the first 30), and z = (s − median) / (1.4826·MAD), which is 0 for the "
      "first 10 frames. Median and MAD rather than mean and σ because boundary moments are exactly the outliers the "
      "model is looking for; letting them inflate the scale would hide the next one. Consequences: the absolute size of "
      "the weights cancels, and a lamp that is busy all the time sets a busy baseline — evidence is always relative to "
      "the recent normal."))

add(P("5.3  Duration: the learned phrase-length distribution", H2))
add(P("Intervals between committed boundaries are modelled as Gamma(k, θ), the standard renewal-process law: its hazard "
      "starts near zero (a built-in refractory period), rises, and levels off at k/mean. The prior has mean "
      "prior_phrase_secs and shape 4 and counts as prior_strength pseudo-observations; observed intervals are "
      "accumulated separately with forgetting 0.995 per boundary and blended with weight n0/(n0 + n). The observation "
      "count saturates at 1/(1 − 0.995) = 200, so the prior never falls below 20/220 ≈ 9 % of the estimate. Shape and "
      "scale come from moment matching (k = mean²/var, clipped 0.5–50). Two guards (v4.9.3): the mean never drops below "
      "phrase_floor_secs — and while that floor is active the shape is capped at the prior's 4, so the floored model "
      "keeps a soft refractory tail instead of becoming a wall at exactly the floor — and the hazard <i>rate</i> is capped "
      "at −ln(1 − hazard_cap_per_sec), the exact survival form of \"at most this probability per second\"."))
_taus = (2, 5, 10, 15, 25, 40)
_hz = [["Phrase mean (shape 4)", "LR"] + [f"τ = {t} s" for t in _taus]]
for mean in (25.0, 9.0):
    for lr in (1.0, 5.3, 20.0):
        _hz.append([f"{mean:g} s" if lr == 1.0 else "", f"{lr:g}" + (" (z 0)" if lr == 1 else " (z 1)" if lr == 5.3 else " (z ≥ 2)")]
                   + [f"{100 * p_boundary_within_1s(t, mean, lr):.1f} %" for t in _taus])
add(table(_hz, [1.45 * inch, 0.95 * inch] + [0.76 * inch] * 6))
_c25, _c9, _c8 = cap_reached_at(25.0), cap_reached_at(9.0), cap_reached_at(8.0)
add(P(f"<i>Table 5.2.</i> Model probability of a boundary within the next second, τ seconds into a phrase, with constant "
      f"evidence. Mean 25 s is the default prior; 9 s was the 3 November prior. The hazard cap (0.25 per second at neutral "
      f"evidence) is reached at τ ≈ {fmt(_c9, 0)} s for a 9 s mean and ≈ {fmt(_c8, 0)} s for the 8 s floor, but for a 25 s "
      f"mean only at τ ≈ {fmt(_c25, 0)} s: a shape-4 Gamma's hazard levels off at k/mean, which is below the cap rate "
      f"(0.288/s) for any mean above ~14 s. hazard_cap_per_sec therefore matters only when phrases are short.", SMM))
add(P("These are the model's probabilities, not observed rates: the decoder below chooses the most probable whole "
      "segmentation, so a boundary lands where the evidence-tilted hazard makes \"no boundary yet\" expensive over the "
      "following frames."))

add(P("5.4  Decoding: a beam of segmentations", H2))
add(P("HazardGroupingModule is an online hidden semi-Markov model (HSMM) decoded by beam Viterbi. It holds up to "
      "beam_size = 6 hypotheses, each asserting \"the last boundary was at t0\" with the log-probability of the whole "
      "segmentation path that led there. Each frame every hypothesis both <i>continues</i> (adding ln(1 − p)) and "
      "<i>spawns</i> a child asserting a boundary now (adding ln p, with p from its own τ); the beam keeps the six best "
      "paths with at most one per 250 ms of t0, and renormalises."))
add(P("<b>Commitment.</b> The best path is walked back to its most recent boundary at least commit_lag_secs (1.5 s) "
      "old. If that boundary is newer than the last committed one it fires — unless it lies within 1.0 s of it "
      "(REVISION_WINDOW_S), in which case it is treated as a re-placement of the same boundary: the time moves, nothing "
      "fires (n_revisions). On firing, the interval is taught to the duration model. A boundary's <i>strength</i> "
      "(0.5·Φ + 0.5·min(1, max(z, 0)/3)) and <i>depth</i> (2 = section if z &gt; 2 and Φ &gt; 0.95, 1 = phrase if "
      "z &gt; 1, else 0 = motive) are fixed from the evidence at its birth."))
add(P("<b>Why decode instead of sampling.</b> Placement is revisable for 1.5 s, so a boundary is confirmed by what "
      "follows it; there is no threshold and no refractory constant (the hazard supplies both); and runs are "
      "reproducible. The price is that every boundary is heard at least 1.5 s after the moment it marks."))

add(P("5.5  What a boundary does to the sound", H2))
add(P("A committed boundary sets ScoreState.boundary for one frame. In order of audibility:"))
addall(bullets([
    "<b>phrase_position resets to 0</b> and climbs back to 1 over one learned phrase mean. Through the default routing "
    "PHRASE_POSITION → WAVE_POS (+0.45) every sustained voice's wavetable position drops at once and drifts back across "
    "the phrase — the clearest audible marker of a boundary. In the rich palette it also dries the master space "
    "(wet = 0.15 + 0.30·phrase_position) and rotates each paired voice's rhythm back to its start.",
    "<b>The schema changes</b> (SchemaMarkov.next() after re-biasing, §10). This reaches the ear through the melody "
    "engine, whose five-note scale takes its two non-chord tones from the new schema at the next beat.",
    "<b>The rich palette blooms the reverb</b> once if strength ≥ 0.3.",
    "<b>The phrase-length model learns</b> the interval, which shifts every future hazard.",
    "<b>Weak effects:</b> the ornamental and paired patterns add ply(2) (each hit doubled), but only for the one frame "
    "the flag is set, so only hits that fall in that frame's ~67 ms render slice are doubled; and VoiceManager shortens "
    "the attack on strong boundaries (&gt; 0.6), which only matters for a voice that starts on that frame.",
]))

add(P("5.6  How it behaves: a synthetic test of the decoder", H2))
add(P("To see what the duration parameters do in practice, the module's decode logic was run on synthetic evidence for "
      "four 15-minute runs per setting at 15 fps: z as a smooth random process (AR(1), ρ = 0.9), optionally with a 1 s "
      "burst of +3σ every 20 s on average. The numbers depend on that choice and are for orientation only."))
_sim = [["Beam", "Prior mean", "Bursts", "Boundaries per run", "Last boundary (s of 900)", "Median phrase", "Within 2 s of a burst"],
        ["6 (default)", "25 s", "none", "17, 38, 13, 19", "830, 874, <b>513</b>, <b>733</b>", "22–29 s", "—"],
        ["6 (default)", "25 s", "every ~20 s", "42, 26, 21, 48", "872, <b>652</b>, 801, 882", "19–21 s", "52–65 %"],
        ["6 (default)", "9 s", "none", "30, 5, 90, 101", "<b>250</b>, <b>42</b>, <b>749</b>, 888", "8–9 s", "—"],
        ["6 (default)", "9 s", "every ~20 s", "92, 6, 21, 55", "897, <b>38</b>, <b>131</b>, <b>441</b>", "6–9 s", "17–38 %"],
        ["24", "25 s", "none", "51, 67, 64, 55", "886, 890, 894, 878", "12–21 s", "—"],
        ["24", "25 s", "every ~20 s", "60, 60, 64, 58", "886, 890, 894, 890", "14–15 s", "48–59 %"],
        ["24", "9 s", "none", "110, 115, 126, 126", "897, 890, 894, 890", "6–8 s", "—"],
        ["24", "9 s", "every ~20 s", "106, 128, 129, 119", "897, 890, 894, 890", "6–9 s", "36–38 %"]]
add(table(_sim, [0.75 * inch, 0.7 * inch, 0.8 * inch, 1.2 * inch, 1.45 * inch, 0.85 * inch, PW - 5.75 * inch]))
add(P("<i>Table 5.3.</i> Bold: runs whose last boundary came more than 150 s before the end — 9 of the 16 runs with the "
      "default beam, none with a 24-wide beam (§5.7). With bursts "
      "every ~20 s and a ±2 s window, chance alignment would be about 20 %.", SMM))
add(P("Three things stand out. The prior mean sets the phrase length almost directly. Alignment with real events is "
      "modest — between half and two thirds of boundaries fall near a burst at the default prior, about a third at a 9 s "
      "prior, where most boundaries are duration-driven. And with the default beam, runs stall."))

add(warn([
    P("<b>5.7  Defect found: the grouping beam can freeze and stop producing boundaries</b>"),
    P("<b>Mechanism.</b> Each frame only one spawn child survives deduplication (all share t0 = now), and it enters at "
      "its parent's score + ln p — about −4 to −4.5 at neutral evidence and still −1.3 to −1.7 at the maximum likelihood "
      "ratio. "
      "Once all six beam slots hold old hypotheses whose scores lie within that margin of the best, the spawn is pruned "
      "every frame. Old hypotheses all pay the same per-frame cost once their hazard is at the cap (or at the Gamma "
      "asymptote, which barely changes after a minute), so their spread never widens and the beam stays frozen. With "
      "no young hypothesis on the best path, nothing is ever committed again. Reserving a slot for the spawn is not "
      "enough on its own: the previous frame's spawn is then crowded out as soon as it becomes a continuation."),
    P("<b>Evidence.</b> Table 5.3: with the default beam, 9 of 16 runs went their last 150 s or more without a boundary, "
      "the worst stopping at 38 s and 42 s of 900; with a 24-wide beam none did. The 3 November log did not show a freeze at its "
      "snapshot (77 boundaries by 353 s, newest 6.5 s earlier), so it depends on the evidence; the risk is highest in "
      "quiet passages and with short phrase priors."),
    P("<b>Workaround, no code change:</b> add \"beam_size\": 24 under \"grouping\" in governor_weights.json and restart "
      "(it is read at construction; it is not on the EDIT surface). Expect more boundaries — in the test the median "
      "phrase at the default prior fell from 22–29 s to 12–21 s, because the narrow beam had been suppressing them — so "
      "raise prior_phrase_secs a little afterwards. The decode cost rises from ~0.9 to ~3.3 ms per frame on this machine "
      "(scalar SciPy calls; vectorising the hazard would recover most of it). <b>Proper fix:</b> prune by age band as well "
      "as score — keep the best hypothesis among the young ones (t0 within the last few seconds) alongside the best old "
      "ones — so a new segment can survive long enough to overtake. reset_learning does not help: it keeps the beam."),
]))

add(P("5.8  Resetting what grouping has learned", H2))
add(P("gov.grouping.reset_learning (controller g family, press r on it) discards every observed interval and the "
      "evidence median/MAD, keeping the current prior parameters, live edits and the beam. Use it when the phrase model "
      "has drifted (the runtime JSON shows raw_mean_secs well below the floor and floor_active true). Since v4.9.5 only "
      "the r key fires it; arrows on it do nothing."))

# ═════════════════════════════════════════════════════════════════════════════
# §6 meter … §15 weight files
# ═════════════════════════════════════════════════════════════════════════════

add(P("6  Meter: electing a pulse and projecting it", H1))
add(P("6.1  Which signals propose a tempo", H2))
add(P("Meter elects <i>signals</i>, not blobs. Every 6 frames the governor takes the last 256 frames of five system "
      "signals — kinetic energy, vertical flux, occupancy entropy, Kuramoto order and centre-of-mass height — and finds "
      "each one's autocorrelation peak (strength in [0, 1] and lag). The lag in seconds is halved until it is at most "
      "2.0 s (the lamp's slow overturn folded into the tactus range by octaves) and kept if it is at least 0.4 s; its "
      "strength is multiplied by (0.5 + w), where w is that signal's meter role weight (0.2 if it has none — com_y is "
      "never a role contributor). Each blob with a resolved vertical period (at least three zero crossings of its "
      "detrended height) proposes that period, folded the same way, at strength 0.6 × (0.5 + its role weight). The "
      "three strongest periods become candidates; meter_source names the strongest system signal."))
add(P("6.2  Candidates, rules and the beam", H2))
add(P("Each candidate period is offered with 2, 3 and 4 beats per bar (6 is never proposed), the incumbent is added, "
      "and the beam keeps five (incumbent always kept). Rules (formulas in Table E): <b>periodicity</b> — the strongest "
      "proposal within 0.12 octave of the candidate at ×1, ×2, ×½, ×3 or ×⅓; <b>london_prior</b> — a log-normal "
      "preference centred on 0.7 s (score 0.65 at 0.4 s, 0.22 at 2.0 s); <b>cardinality</b> — 1 if beats equals the "
      "rounded effective blob count clamped to 2–6, else 0.5, so with five or more blobs no proposed candidate matches and "
      "the rule is neutral; <b>ratio_evidence</b> — the ratio of the slowest to the fastest blob period: near 3:2 favours "
      "3 beats, otherwise 2 or 4."))
add(P("6.3  The particle filter and pf_mix", H2))
add(P("Blob turnarounds (a change in a blob's reported direction) are recorded as onsets; those from the last 8 s "
      "score each particle by how close they fall to its beat grid (onset_alignment), against continuity with the "
      "beam's committed period (pf_continuity) and the same London prior (pf_london). The tempo the clock receives is"))
add(eq("period = (1 − pf_mix) · beam period + pf_mix · particle-filter period"))
add(P("so pf_mix trades the beam's stable, signal-derived tempo against the filter's continuously drifting, "
      "onset-derived one. The filter's <i>phase</i> estimate is not used: the clock keeps its own phase."))
add(P("6.4  The elastic clock", H2))
add(P("ElasticClock holds period, beats per bar, a subdivision (4, reduced until a step is at least 0.1 s) and an "
      "accent pattern (1.0 on the downbeat, then 0.6 and 0.8 alternating). set_period re-anchors the clock so the bar "
      "phase is preserved, which is why tempo changes never cause a jump. Elastic strength is"))
add(eq("k = 0.15 + 0.85 · Kuramoto order (0 when fewer than two blobs have a resolved oscillation),   pull(t) = t + k·(grid(t) − t)"))
add(P("so the more the blobs rise and fall in step, the more firmly onsets are drawn to the grid; with no collective "
      "pulse the grid exerts only 15 % pull. No parameter sets k: it is governed by the lamp. A strong beat is one within "
      "0.12 of a beat whose accent is at least 0.8 (beats 1 and 3 in four, 1 and 3 in three, 1 in two)."))
add(P("<b>What you hear.</b> Every pattern hit is scheduled in cycle time and converted to seconds by this clock and "
      "pulled by k; the melody engine delays its onsets the same way. BEAT_PHASE → AMP (−0.28) and → CUTOFF (−1400 Hz) "
      "give the sustained voices a periodic accent, so the pulse is audible even with the pattern layer off. A meter "
      "switch changes beats per bar (hits per cycle and accent placement); a tempo change stretches the grid without a "
      "phase jump."))

# §7 ───────────────────────────────────────────────────────────────────────────
add(P("7  Time-span: which blobs are heads", H1))
add(P("Each blob's prominence is an unnormalised weighted sum, smoothed per blob by timespan.smoothing:"))
add(eq("raw = w_ip·a + w_depth·d + w_coup·c + w_rec·r + w_en·e + w_surf·½(on_beat + in_field) + ½·persistence/max persistence"))
addall(bullets([
    "<b>a, integrated persistence</b>: the blob's accumulated persistence × time, divided by the largest ever recorded.",
    "<b>d, tree depth</b>: 1 − depth/max depth, so blobs near the merge-tree root are heads (unplaced blobs count as "
    "deepest here).",
    "<b>c, coupling</b>: |correlation| of the blob's vertical velocity with the aggregate flux over 64 frames — a blob "
    "moving with the convection.",
    "<b>r, recurrence</b>: meant to mark a blob re-identified after a dropout (an id seen before, tracker age under 5 "
    "frames). Because every id joins seen_ids on its first frame, it is in practice 1 for any blob from its second to its "
    "fifth frame of age: a brief newborn bonus (§18).",
    "<b>e, energy</b>: accumulated ½·area·speed² × time, divided by the largest ever recorded.",
    "<b>surface</b>: on_beat (the clock is near a strong beat — the same for every blob) plus in_field (the pitch class "
    "the blob sounded last frame is in the current field).",
]))
add(P("Blobs are ranked: prominence_rank = 1 for the head down to 0 for the most ornamental. The top third "
      "(⌈0.33·n⌉, at least one) are paired_ids and carry the articulated second voice. <b>What you hear</b>: "
      "PROMINENCE_RANK → AMP (+0.35) and → CUTOFF (+1500 Hz); the VoiceManager mixer scales amplitude by "
      "1 − 0.5·score_gain·(1 − rank); harmonic gravitation is weaker for heads (pull × (1 − 0.6·rank), so heads keep "
      "licensed dissonance); ornamental hits are louder for low-rank blobs (amp × (0.45 + 0.55·(1 − rank))) and "
      "accented by rank."))

# §8 ───────────────────────────────────────────────────────────────────────────
add(P("8  Prolongation: tension and ambiguity", H1))
add(eq("tension_raw = [w_s·min(1, surprisal/6) + w_eq·min(1, 2·w_equilibrium) + w_ke·min(1, KE/KE_ref) + w_ce·H_norm] / Σw<br/>"
       "tension ← smoothing·tension + (1 − smoothing)·tension_raw"))
addall(bullets([
    "<b>surprisal</b> (bits): −log₂ P(this macrostate symbol | the previous one) under the Markov model; 6 bits or more "
    "counts as fully surprising.",
    "<b>w_equilibrium</b>: an earth mover's distance (EMD, marginal approximation) between the current occupancy grid "
    "and the equilibrium grid — the first non-empty grid of the session, so \"far from rest\" means far from how the "
    "lamp looked when the governor started.",
    "<b>KE/KE_ref</b>: kinetic energy over its running maximum (which decays with a ~46 s half-life).",
    "<b>H_norm</b>: conditional entropy of the next symbol given the current one, divided by log₂ of the observed "
    "alphabet size (v4.6; it used to saturate). The same quantity is ScoreState.ambiguity.",
]))
add(P("Because the composite divides by Σw, only the proportions of the four weights matter. <b>Ambiguity</b> also sets "
      "the pitch field's added tones and the gravitation (§9). <b>roughness_target</b> = min(1, 0.6·roughness of the "
      "pitch field + 0.4·tension). ScoreState.hazard (gap since the last lifecycle event over its running mean) is a "
      "legacy readout that no sound module reads."))
add(P("<b>What you hear.</b> TENSION → DRIVE (+0.55) and → CUTOFF (+2200 Hz); the score layer adds 0.20·tension of noise "
      "and 0.35·roughness_target of detune; the pattern layer drops fewer hits, arpeggiates over more degrees and "
      "doubles speed above 0.7; hit cutoff and drive rise; the paired voice fills its rests; in the rich palette the hall "
      "opens above 0.35 and damping falls. SURPRISAL → SHIMMER (+0.6); AMBIGUITY → NOISE (+0.40), longer reverb tails "
      "and more pitch classes."))

# §9 ───────────────────────────────────────────────────────────────────────────
add(P("9  Harmony: a governed walk on the Tonnetz", H1))
add(P("The harmonic field is a major or minor triad. The neo-Riemannian transformations move it by the smallest "
      "voice-leading: <b>P</b> (parallel: C major ↔ C minor), <b>L</b> (leading-tone exchange: C major ↔ E minor), "
      "<b>R</b> (relative: C major ↔ A minor); compounds such as PL or RP move two steps. Home is C major; "
      "distance_home is the Tonnetz path length from home."))
add(P("<b>The step budget.</b> Each frame budget += w_diagram × step_rate_gain × dt, where w_diagram is the Wasserstein "
      "distance between consecutive persistence diagrams — how fast the lamp's topology is changing. The budget resets "
      "to 0 whenever the field moves. The step_gate rule turns it into permission: a move scores min(1, budget), staying "
      "scores 1 − 0.6·min(1, budget). Harmonic rhythm therefore follows topological change only while the budget usually "
      "sits below 1; if it saturates within a fraction of a second, the gate is always open and the other rules decide "
      "alone."))
add(P("<b>Candidates</b>: stay, plus P, L, R, plus the six compounds when max(tension, surprisal/6) &gt; 0.5; ranked by "
      "score with stay always kept, beam 5. <b>Rules</b>: parsimony (1/(1 + steps)); step_gate; direction (the trend of "
      "w_equilibrium over the last 30 frames — leaving equilibrium favours moves away from home, returning favours moves "
      "toward it, neither when the trend is within ±0.15); size_license (compound moves score by max(tension, "
      "surprisal/6)); content_fit (fit to recently sounding pitch classes — inert in this build, §18)."))
add(P("<b>Outputs.</b> pitch_field = the triad plus added tones as ambiguity rises: root+10 (♭7) from 0.35, root+2 (9th) "
      "from 0.6, root+5 (11th) from 0.85. gravitation = 0.3 + 0.6·(1 − ambiguity). predicted_triad = the walker's own "
      "deterministic preview of its next move (shortest step home when returning, otherwise the move that best fits the "
      "direction) — not necessarily the decoder's runner-up. harmony_posterior_other = 1 − posterior of the committed "
      "triad (Table 3.2)."))
add(P("<b>What you hear.</b> Each sustained voice's frequency is pulled toward the nearest field pitch by "
      "gravitation × (1 − 0.6·rank) × score_gain before smoothing, so a harmony change is a glide of every voice into "
      "the new triad; the melody engine rebuilds its five-note scale from the field at the next beat; ornamental hits take "
      "their root from the field; in the rich palette the predicted triad sounds as a quiet pad whose gain is "
      "harmony_posterior_other — loudest when the decoder is least sure."))

# §10 ──────────────────────────────────────────────────────────────────────────
add(P("10  Schema succession", H1))
add(P("Twelve voice-leading frames (Table B): four Gjerdingen skeletons and eight convection gestures. The base "
      "succession table discourages immediate repeats (×0.35) and favours resolving → tension and tension → resolving "
      "(×1.6), closing → opening (×2.0) and rising → descending (×1.3). At each committed boundary the governor calls "
      "bias_from_state, which resets the table and multiplies tagged columns: tension frames by 0.6 + 1.2·tension, "
      "resolving frames by 1.6 − tension, dense by 0.5 + H, sparse by 1.4 − H; merge cues ×3 converging, split cues ×3 "
      "diverging, and — because \"boundary\" is always appended — opening frames (romanesca) ×2 every time. Then next() "
      "samples the successor."))
add(P("<b>Where it is heard.</b> Only through the melody engine: FieldScale builds the melody's five-note scale from "
      "the triad plus the two non-chord degrees the current schema's contour uses most (Table B, last column), applied "
      "on the next beat. realize() and schema_patterns(), which would play the schema's own melody and bass, are "
      "defined but not called."))
add(warn("H in bias_from_state is the <b>raw</b> conditional entropy in bits (summ.cond_entropy), not the normalised "
         "ambiguity. Whenever it exceeds 1.4 bits the factor 1.4 − H is negative, which makes plateau's probability "
         "negative: plateau can then never be drawn, and swarm is boosted by 0.5 + H. Passing s.ambiguity (or "
         "normalised_conditional_entropy) instead restores the intended 0–1 range.", title="Defect: schema bias uses unnormalised entropy"))

# §11 ──────────────────────────────────────────────────────────────────────────
add(P("11  The pattern layer", H1))
add(P("Each blob owns a Euclidean rhythm E(k, n) — k hits spread as evenly as possible over n slots — built from "
      "3 s moving averages of its own geometry and transformed by governor state (a serialisable spec):"))
addall(bullets([
    "<b>n</b> = beats in one of the blob's own rise-and-fall cycles (its period over the tactus, halved until ≤ 16), "
    "clamped 3–16, one slot per beat; without a resolved period, 4 + 8 × normalised persistence.",
    "<b>k</b> = round(1 + 3·area_n + 0.25·n), clamped 2–n: bigger blobs strike more; density per beat falls as n grows.",
    "<b>rotation</b> = blob id mod n (fixed per blob, so the rhythm does not churn).",
    "<b>spec</b>: degrade with probability 0.55·(1 − tension); arp over degrees [1, 3, 5, 8][:max(2, 1 + 3·tension)]; "
    "velocity 0.55 + 0.45·rank; swing 0.35·elongation; slow(n / beats per bar) so the cycle spans n beats; ply(2) on a "
    "boundary frame; fast(2) above tension 0.7.",
]))
add(P("Hits are rendered 0.30 s ahead each frame (progress tracked in seconds, which survive clock re-anchoring), pulled "
      "by the elastic clock, and sent as timestamped OSC (Open Sound Control) bundles to \\mpeHit, each hit lasting half "
      "its slot. Amplitude = pattern_gain (0.35) × (0.45 + 0.55·(1 − rank)): ornaments louder than heads, the "
      "Schenkerian foreground/background made audible. Extra parameters: cutoff 900 + 3500·tension, drive "
      "0.1 + 0.5·tension, noise 0.03 + 0.25·ambiguity, filter mode 0.15 + 0.5·roughness."))
add(P("<b>Paired voices</b> (top third by prominence): the same note as the blob's sustained voice an octave lower "
      "(read back from score_freq_hz after gravitation), on E(k, 2·beats) with k = round(2·beats·(0.5 + 0.25·tension)) — "
      "tap-rest-tap at rest, gaps filling with tension — rotated by phrase position, degraded 0.30·(1 − tension), each "
      "hit 0.42 of its slot so there is real silence between hits; amplitude pattern_gain × 0.55. These constants are code "
      "attributes, not JSON weights (Appendix)."))

# §12 ──────────────────────────────────────────────────────────────────────────
add(P("12  Roles: who governs, and what that changes", H1))
add(P("Raw role scores per contributor: <b>grouping</b> = closeness to the merge-tree root (sys:tree = bias × 1, or "
      "× 0.3 if the tree is flat); <b>meter</b> = periodicity of the blob's height history (sys:signal = bias × "
      "periodicity strength); <b>timespan</b> = prominence; <b>prolongation</b> = permutation entropy of the height "
      "history, i.e. erraticness (sys:signal = bias × spectral flatness); <b>harmony</b> = slowness, 1 − speed/4 "
      "(sys:equilibrium = bias). bias = roles.virtual_signal_bias."))
add(P("<b>What the weights change in this build.</b> Two things: the meter election multiplies each proposed period's "
      "strength by 0.5 + its proposer's meter weight (§6.1), and each blob is stamped with score_role_weight = its "
      "largest weight over the five roles, which routing exposes as the ROLE_WEIGHT source — with no default routing. "
      "blend_by_role() exists but nothing calls it, and the grouping, time-span, prolongation and harmony weights have no "
      "other consumer. roles.temperature and virtual_signal_bias are therefore meter-election and ROLE_WEIGHT controls."))

# §13 ──────────────────────────────────────────────────────────────────────────
add(P("13  From ScoreState to sound", H1))
add(P("There are four routes, all additive: (1) eight stamped Sources in routing.py, ten of whose routings are on by "
      "default; (2) the VoiceManager score layer, applied after routing and before smoothing, scaled by score_gain "
      "(1.0) and only for voices bound to a blob; (3) the pattern scheduler; (4) the melody engine and, with the rich "
      "palette, the master space and pre-sound. score_gain scales route 2 only — the default routings of governor "
      "Sources stay active at score_gain 0; use --no-governor to remove the governor entirely."))
_ss = [["ScoreState field", "Consumer", "What you hear"],
       ["tension", "TENSION → DRIVE +0.55, CUTOFF +2200 (sqrt); score layer noise +0.20·g·t; pattern spec; hit cutoff/drive; "
        "paired density; master damp, drive, hall; harmony size licence; schema bias", "saturation, brightness and busier "
        "rhythm as the lamp tenses"],
       ["beat_phase / clock", "BEAT_PHASE → AMP −0.28, CUTOFF −1400 (s-curve); pattern timing; melody onset pull and scale latch",
        "periodic accent on sustained voices; hits on the projected grid"],
       ["prominence_rank, paired_ids", "PROMINENCE_RANK → AMP +0.35, CUTOFF +1500; mixer; gravitation strength; hit amp and "
        "velocity; paired voice selection", "heads forward and freer in pitch; ornaments recede, louder in the hit layer"],
       ["phrase_position", "PHRASE_POSITION → WAVE_POS +0.45; paired rotation; master wet", "timbre drifts across a phrase and "
        "resets at a boundary"],
       ["surprisal", "stamped as min(1, bits/6): SURPRISAL → SHIMMER +0.6 (sqrt); score layer drive +0.15·g; master hall "
        "feedback; tension; size licence", "shimmer and grit on unexpected transitions"],
       ["ambiguity", "AMBIGUITY → NOISE +0.40; pitch-field added tones; gravitation; hit noise; master T60",
        "airier, more pitch classes, looser tuning, longer tails"],
       ["depth (stamped from the merge tree)", "DEPTH → PITCH +12 (0 for unplaced blobs since v4.9.4)", "deep leaves an octave up"],
       ["role_weight", "ROLE_WEIGHT Source (not routed by default)", "nothing unless routed"],
       ["pitch_field, gravitation", "score layer pull to the nearest field pitch; melody FieldScale; hit root",
        "voices settle into the triad; melody scale follows it"],
       ["roughness_target", "score layer detune +0.35·g; hit filter mode; paired detune", "beating that tracks dissonance"],
       ["boundary, strength, depth", "phrase reset, schema step, ply, attack reset, reverb bloom, phrase learning", "see §5.5"],
       ["predicted_triad, harmony_posterior_other", "rich palette pre-sound pad (nodes 901–903)", "a quiet anticipation of the next chord"],
       ["schema", "melody FieldScale non-chord tones", "melodic colour changes at phrase boundaries"],
       ["count_smooth, kuramoto, register_center", "master size, modulation depth, high cut (rich palette); clock elasticity",
        "room shrinks with more blobs, steadies with synchrony"],
       ["density_ceiling, hazard, meter posterior", "nothing", "—"]]
add(table(_ss, [1.55 * inch, 3.25 * inch, PW - 4.8 * inch]))

# §14 ──────────────────────────────────────────────────────────────────────────
add(P("14  Crossfades are a byproduct, not a mechanism", H1))
add(P("No module contains ramp, fade or handover code; continuity comes from the probability models and the "
      "smoothing they already need. What produces it in this build: softmax role weights (a dying blob's share decays "
      "while the others rise); the particle-filter tempo, which drifts; exponential smoothing of tension, prominence and "
      "pattern features; the harmony posterior, which leaks onto rival triads before a change (the pre-sound); "
      "VoiceManager's first-order smoothing and SuperCollider's lagged controls, which turn a discrete change of pitch "
      "field into a glide. What no longer does: grouping commits discrete events (its smoothness is the phrase_position "
      "ramp), and the meter posterior is not blended by anything."))

# §15 ──────────────────────────────────────────────────────────────────────────
add(P("15  Weight files, the EDIT surface and what applies when", H1))
addall(bullets([
    "<b>governor_weights.json</b> — hand-set initial values, read once at start. Written from DEFAULT_WEIGHTS only if "
    "missing or its _version is below 3; a current-version file is never overwritten. Keys absent from it fall back to "
    "the code defaults, so new parameters (count_change, phrase_floor_secs, …) work with an old file.",
    "<b>governor_runtime.json</b> — rewritten every 5 s and on every governor edit: the live weight store, committed "
    "candidates, posteriors, the grouping beam, phrase and evidence models, role weights, prominence. "
    "<b>governor_log.txt</b> gets one flattened JSON line per write.",
    "<b>EDIT surface</b> — the controller's g family cycles 19 governor paths (Table D, \"EDIT\" column); arrows step by "
    "the fine step (×10 coarse), r restores the code default (or, on reset_learning, resets). Any SET_PARAM whose param "
    "starts with gov. is consumed by the governor, so MIDI-learn can bind other paths too.",
    "<b>Bounds</b> — every edit is clamped: rule weights 0–10; by key name, prior_phrase_secs 3–300, evidence_rate "
    "0.001–0.2, prior_strength 1–1000, phrase_floor_secs 0–60, hazard_cap_per_sec 0.01–1, min_cue_age_secs 0–30, the "
    "three tau keys 0.1–30, switch_cost 0–10, forget 0.5–1, temperature 0.05–5, pf_mix 0–1, smoothing 0–0.999, "
    "virtual_signal_bias 0–3, step_rate_gain 0–40, n_particles 16–1000.",
    "<b>Edits are not saved to governor_weights.json.</b> They live in the store and the runtime file; to keep them, "
    "copy the values from governor_runtime.json's \"weights\" block into governor_weights.json before the next run.",
    "<b>Live versus restart.</b> Module attributes (switch_cost, forget, temperature, rule weights, the grouping "
    "duration and evidence settings, beam_size, commit_lag_secs) are updated in place; everything read through the "
    "store each frame (roles.*, meter.pf_mix, timespan.*, prolongation.*, harmony.step_rate_gain, patterns.tau_secs, "
    "min_cue_age_secs, pers_tau_secs, count_tau_secs) applies on the next frame. meter_pf.n_particles and bocpd.* are "
    "read at construction and need a restart.",
]))

# ═════════════════════════════════════════════════════════════════════════════
# §16 parameter reference: Table D + in-depth entries + rule tables
# ═════════════════════════════════════════════════════════════════════════════

add(PageBreak())
add(P("16  Parameter reference", H1))
add(P("Table D lists every key in DEFAULT_WEIGHTS plus the two grouping keys that are read from JSON but have no "
      "default entry (beam_size, commit_lag_secs). <i>Applies</i>: live = takes effect next frame when edited; "
      "restart = read at construction. <i>EDIT</i>: the fine arrow step if the path is on the controller's g family "
      "(coarse = ×10). <i>3 Nov</i>: the value in the uploaded governor_runtime.json, i.e. what the 3 November run "
      "actually used. §16.2 explains each structural parameter in depth; §16.3 gives the rule weights module by module."))

D = [  # path, default, role, applies, edit step, 3 Nov
    ("ROLES — softmax governance weights (§3.4, §12)", None),
    ("roles.temperature", "0.6", "Sharpness of each role's softmax: low = one contributor dominates, high = shared. In this build it "
     "shapes the meter election and the ROLE_WEIGHT stamp only.", "live", "0.02", "0.65"),
    ("roles.virtual_signal_bias", "0.5", "Weight of system-wide signals (sys:ke, sys:flux, …) against individual blobs as "
     "role contributors; higher = tempo follows the whole lamp rather than particular blobs.", "live", "0.02", "0.35"),
    ("roles.init.{grouping, meter, timespan, prolongation, harmony}", "1.0", "Placeholders: not read by any code.", "—", "—", "—"),
    ("GROUPING — phrase boundaries as hazard × evidence events (§5)", None),
    ("grouping.prior_phrase_secs", "25", "Phrase length the model assumes before it has heard any; the mean of the Gamma "
     "prior. Sets how often boundaries come.", "live", "1 s", "9"),
    ("grouping.prior_strength", "20", "How many phrases' worth of belief the prior carries; higher = phrase length adapts "
     "to the lamp more slowly.", "live*", "—", "20"),
    ("grouping.reset_learning", "action", "Not a value: press r on it to forget learned phrase lengths and the evidence "
     "baseline, restoring the prior (§5.8). Shows the number of resets.", "live", "r key", "12 resets"),
    ("grouping.phrase_floor_secs", "8", "The learned mean phrase length never drops below this; guards against a runaway "
     "boundary rate.", "live", "0.5 s", "8"),
    ("grouping.hazard_cap_per_sec", "0.25", "Most probability per second that duration alone can give a boundary (neutral "
     "evidence). Binding only for phrase means below ~14 s.", "live", "0.01", "0.25"),
    ("grouping.evidence_rate", "0.01", "How fast the evidence baseline (median, MAD) re-learns 'normal'; higher = only the "
     "onset of a change counts as evidence.", "live", "0.002", "0.04"),
    ("grouping.min_cue_age_secs", "3", "Deaths, merges and splits count as cues only if the blob concerned is at least this "
     "old; filters detection flicker.", "live", "—", "3"),
    ("grouping.pers_tau_secs", "3", "Time constant of each blob's persistence average in the effective count; how long a "
     "new blob takes to count.", "live", "—", "3"),
    ("grouping.count_tau_secs", "2", "Smoothing of the effective blob count used by count_change, the macrostate symbol and "
     "meter cardinality.", "live", "—", "2"),
    ("grouping.beam_size", "6 (code)", "Rival segmentations kept by the decoder. 6 can freeze (§5.7); 24 is recommended.",
     "restart*", "—", "6"),
    ("grouping.commit_lag_secs", "1.5 (code)", "How long a boundary must survive on the best path before it fires; the delay "
     "of every boundary effect.", "restart*", "—", "1.5"),
    ("grouping.rules.{gap, change, saddle, changepoint, regime, relational, coincidence, count_change}",
     "1.5, 2.0, 2.0, 2.5, 1.0, 1.0, 1.5, 1.0", "Composition of the boundary evidence: which kinds of event make a "
     "boundary convincing (Table 16.1). Only ratios matter.", "live", "0.1 (saddle, changepoint, change)",
     "0.8, 3.0, 1.7, 3.0, 1.2, 1.2, 0.8, 1.0"),
    ("METER — tempo and bar (§6)", None),
    ("meter.switch_cost", "3.0", "Hysteresis a rival (period, beats) must overcome; a latency, not a lock (Table 3.1).",
     "live", "0.1", "1.0"),
    ("meter.forget", "0.98", "Memory of the meter decode, ≈ 1/(1 − f) frames (3.3 s); lower = quicker, more restless.",
     "live", "—", "0.94"),
    ("meter.temperature", "1.0", "Softness of the meter posterior. Diagnostic only: nothing consumes it.", "live", "—", "1.0"),
    ("meter.pf_mix", "0.5", "Share of the onset-tracking particle filter in the clock's tempo versus the beam's "
     "signal-derived period.", "live", "0.02", "0.65"),
    ("meter.rules.{periodicity, london_prior, cardinality, ratio_evidence}", "2.0, 1.0, 1.0, 1.0", "What makes a tempo and bar "
     "plausible: signal periodicity, a 0.7 s preference, blob count, blob period ratios (Table 16.2).", "live",
     "0.1 (periodicity)", "2.0, 0.4, 1.6, 1.4"),
    ("meter_pf.n_particles", "150", "Size of the particle cloud tracking period and phase.", "restart", "—", "150"),
    ("meter_pf.rules.{onset_alignment, pf_continuity, pf_london}", "2.0, 1.0, 0.5", "How particles are scored: blob "
     "turnarounds on the beat, agreement with the beam, the London prior.", "live", "—", "2.5, 0.6, 0.3"),
    ("TIME-SPAN — prominence of each blob (§7)", None),
    ("timespan.smoothing", "0.9", "Per-blob smoothing of prominence (τ ≈ 0.67 s); higher = heads and pairs change less often.",
     "live", "—", "0.75"),
    ("timespan.rules.{integrated_persistence, tree_depth, coupling, recurrence, energy, surface}", "1.0, 1.0, 0.8, 0.6, 0.6, 1.2",
     "What makes a blob a head: long life, closeness to the tree root, moving with the flow, re-identification, "
     "accumulated energy, sounding in the field on strong beats (Table 16.3).", "live", "0.1 (surface)", "0.4, 1.2, 0.8, 0.4, 1.0, 2.0"),
    ("PROLONGATION — tension (§8)", None),
    ("prolongation.smoothing", "0.92", "Smoothing of tension (τ ≈ 0.83 s); higher = slower swells, less jitter.", "live",
     "0.005", "0.8"),
    ("prolongation.rules.{surprisal, w_equilibrium, ke, cond_entropy}", "1.0, 1.0, 0.8, 0.8", "Proportions of tension's four "
     "sources: unexpectedness, distance from rest, energy, uncertainty (Table 16.4).", "live",
     "0.1 (surprisal, w_equilibrium)", "1.8, 0.5, 1.4, 0.4"),
    ("HARMONY — the Tonnetz walk (§9)", None),
    ("harmony.switch_cost", "2.0", "Hysteresis before the field moves; also lowers the pre-sound's resting level.", "live",
     "—", "1.2"),
    ("harmony.forget", "0.95", "Memory of the harmony decode (≈ 1.3 s).", "live", "—", "0.90"),
    ("harmony.temperature", "0.8", "Softness of the harmony posterior: sets how loud the pre-sound is when nothing is "
     "changing (Table 3.2).", "live", "—", "1.1"),
    ("harmony.step_rate_gain", "4.0", "How fast topological change (diagram distance) earns permission to move; the "
     "harmonic-rhythm knob.", "live", "0.25", "6.0"),
    ("harmony.rules.{parsimony, step_gate, direction, size_license, content_fit}", "2.0, 2.0, 1.5, 1.0, 1.0", "Which move wins: "
     "small steps, earned steps, away/toward home with the lamp, big steps only when tense, fit to sounding notes "
     "(Table 16.5).", "live", "0.1 (direction)", "1.4, 1.5, 1.5, 1.8, 0.8"),
    ("EVIDENCE AND PATTERNS", None),
    ("bocpd.hazard", "0.0083", "Prior changepoint rate per frame for the five detectors (one per ~8 s); higher = changepoints "
     "reported more readily.", "restart", "—", "0.025"),
    ("bocpd.signals", "ke, occupancy_entropy, flux, pair_dist_var, coherence", "Which signals get a changepoint detector.",
     "restart", "—", "same"),
    ("patterns.tau_secs", "3", "Smoothing of the blob features each rhythm is built from; lower = rhythms follow the blob "
     "more closely and change more often.", "live", "—", "3"),
]
_rows, _bands = [["Parameter (JSON path)", "Default", "Role", "Applies", "EDIT", "3 Nov"]], []
for r in D:
    if r[1] is None:
        _bands.append(len(_rows))
        _rows.append([r[0]])
    else:
        _rows.append(list(r))
add(P("Table D — Every tunable governor parameter: default, role, and how to change it", ParagraphStyle("H2n", parent=H2, keepWithNext=0)))
add(table(_rows, [1.75 * inch, 0.72 * inch, 2.75 * inch, 0.58 * inch, 0.55 * inch, 0.65 * inch], band_rows=_bands))
add(P("* prior_strength, beam_size and commit_lag_secs are applied live by set_weight when they arrive as gov.* "
      "SET_PARAM events, but they are not on the controller's g family; from JSON they take effect at the next start. "
      "beam_size and commit_lag_secs must be added to governor_weights.json by hand (they have no DEFAULT_WEIGHTS entry).", SMM))

# ── §16.2 in-depth entries ─────────────────────────────────────────────────────
add(P("16.2  The structural parameters in depth", H2))
add(P("Each entry: what the parameter is mechanically, what moving it up or down does to the model, what you hear, "
      "and notes. Rule weights follow in §16.3."))


def entry(path, meta, mech, up, down, hear, notes=None):
    rows = [[P(f"<b>{path}</b>  ·  <font color='#5a6070'>{meta}</font>", SM), ""],
            [P("Mechanism", SMB), P(mech, SM)],
            [P("Raise", SMB), P(up, SM)],
            [P("Lower", SMB), P(down, SM)],
            [P("You hear", SMB), P(hear, SM)]]
    if notes:
        rows.append([P("Notes", SMB), P(notes, SM)])
    t = Table(rows, colWidths=[1.0 * inch, PW - 1.0 * inch])
    t.setStyle(TableStyle([("SPAN", (0, 0), (-1, 0)), ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE), ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0)]))
    add(KeepTogether([t, Spacer(1, 5)]))


add(P("Roles", H3))
entry("roles.temperature", "default 0.6 · live · EDIT 0.02 · 3 Nov 0.65",
      "Temperature T of the softmax that turns each role's smoothed contributor scores (all in [0, 1]) into weights. At "
      "T = 0.6 a score lead of 0.3 is a weight ratio of e^0.5 ≈ 1.6; at T = 0.2 it is e^1.5 ≈ 4.5.",
      "Weights flatten toward 1/N. Every proposer's meter multiplier tends to the same 0.5 + 1/N, so the election "
      "depends only on raw periodicity strength; ROLE_WEIGHT values converge.",
      "One contributor per role takes most of the weight. The most periodic blob or signal gets up to ×1.5 on its "
      "proposed period, the rest ×0.5: the tempo follows one leader.",
      "Indirectly: which tempo the meter picks and how strongly it sticks to one source. No effect on boundaries, "
      "harmony, tension or prominence in this build (§12).",
      "Only matters when contributors' scores differ; if every blob is equally periodic, T changes little.")
entry("roles.virtual_signal_bias", "default 0.5 · live · EDIT 0.02 · 3 Nov 0.35",
      "Multiplier on the raw scores of the system contributors — sys:ke, sys:flux, sys:occupancy_entropy, "
      "sys:kuramoto (meter and prolongation), sys:tree (grouping), sys:equilibrium (harmony) — before the softmax.",
      "Whole-lamp oscillations (the overturn in flux or energy) win more meter weight, so their periods get the larger "
      "multiplier and the tempo follows the lamp's breathing.",
      "Blobs' own periods dominate the election: the tempo follows whichever blobs oscillate most clearly.",
      "Whether the pulse tracks the lamp as a whole or particular blobs.",
      "com_y (centre-of-mass height) proposes periods but is never a role contributor, so it always gets the 0.2 default "
      "weight whatever this is set to.")

add(P("Grouping", H3))
entry("grouping.prior_phrase_secs", "default 25 · live · EDIT 1 s (coarse 10 s) · 3 Nov 9",
      "Mean of the Gamma(4) prior on phrase length. It is the phrase mean until boundaries are observed and keeps at "
      "least ~9 % of the weight afterwards (prior_strength 20 against at most 200 effective observations).",
      "The hazard rises later and more slowly: fewer, longer phrases; early-phrase evidence is discounted more; "
      "phrase_position ramps more slowly, so the wavetable drift of each phrase is slower.",
      "Shorter phrases. Below about 14 s the hazard cap becomes reachable and duration starts ending phrases on its own, "
      "with or without evidence (Table 5.2).",
      "How often the boundary effects of §5.5 happen — the timbre reset, the schema change and its melodic colour, the "
      "reverb bloom. In the synthetic test a 25 s prior gave median phrases of ~20–25 s and 9 s gave ~6–9 s.",
      "The one grouping number that carries a musical opinion; reason about it in seconds. Learned intervals still pull "
      "the mean toward the lamp's recent phrases. After widening the beam (§5.7) raise it somewhat, since the wider "
      "beam finds more boundaries.")
entry("grouping.prior_strength", "default 20 · live via SET_PARAM (not on the g family) · 3 Nov 20",
      "Pseudo-observation count of the prior. Prior share = n0 / (n0 + n), with n the forgotten count of observed "
      "intervals (saturating at 200).",
      "The learned mean leaves the prior slowly; at 200 the prior keeps half its weight even at saturation, so the "
      "piece barely learns its own phrasing.",
      "The model adopts the lamp's phrase lengths within a few boundaries — and can run away: v4.9.3 raised it from 2 "
      "after noisy evidence dragged the mean below a second.",
      "How much phrase length adapts to the piece over a session.")
entry("grouping.phrase_floor_secs", "default 8 · live · EDIT 0.5 s · 3 Nov 8",
      "Floor on the fitted mean. While the floor is active the shape is capped at the prior's 4, keeping a soft "
      "refractory tail rather than a near-periodic wall at the floor.",
      "A firmer minimum for the typical phrase; with the floor near the prior, learning can only lengthen phrases.",
      "Relaxes the guard; 0 disables it.",
      "A ceiling on how fast phrases come <i>on average</i>. It is not a hard minimum: strong evidence can still place "
      "boundaries a few seconds apart (re-placements within 1 s are absorbed).",
      "floor_active staying true in governor_runtime.json (the 3 Nov run: raw mean 5.5 s against an 8 s floor) means the "
      "evidence is firing boundaries faster than the floor allows; prefer lowering the evidence rules or raising "
      "prior_strength to raising the floor.")
entry("grouping.hazard_cap_per_sec", "default 0.25 · live · EDIT 0.01 · 3 Nov 0.25",
      "Caps the duration hazard rate at −ln(1 − cap), so at neutral evidence an overdue phrase ends with at most this "
      "probability per second. Evidence multiplies the odds on top.",
      "Overdue phrases end sooner without needing an event.",
      "An overdue phrase waits for the lamp to do something; at 0.05 duration alone almost never ends a phrase.",
      "Whether long quiet passages are cut into phrases anyway or held as one.",
      "Only binding when the phrase mean is below ~14 s: a shape-4 Gamma's hazard levels off at 4/mean, under the cap "
      "rate for longer means. The flat hazard it creates is one ingredient of the beam freeze (§5.7).")
entry("grouping.evidence_rate", "default 0.01 · live · EDIT 0.002 · 3 Nov 0.04",
      "Step rate of the evidence median (sign steps of rate × MAD) and of the MAD average. At 0.01 'normal' re-adapts "
      "over ~100 frames (6.7 s); at 0.04 over ~25 frames (1.7 s).",
      "The baseline catches up quickly, so a sustained burst of activity stops counting as evidence within seconds: "
      "boundaries mark the <i>onset</i> of a change.",
      "Long memory: a busy passage keeps reading as unusual for a long time, so boundaries cluster inside busy passages.",
      "Whether a phrase boundary marks only the start of a change, or keeps recurring while the change lasts.")
entry("grouping.min_cue_age_secs · pers_tau_secs · count_tau_secs", "defaults 3, 3, 2 s · live (read each frame) · not on the g family",
      "The lifecycle gate's minimum blob age, and the two time constants of the effective blob count (§4.3).",
      "min_cue_age: only established blobs' deaths, merges and splits count as cues. pers_tau: a new blob takes longer "
      "to count. count_tau: count changes are smoother — weaker count_change evidence, later symbol and cardinality "
      "changes.",
      "min_cue_age 0 restores the pre-v4.9.3 behaviour in which detection flicker fires cues; small taus let the count "
      "track flicker.",
      "Fewer spurious phrase boundaries from blobs that flicker at the detection threshold.")
entry("grouping.beam_size · commit_lag_secs", "code defaults 6 and 1.5 s · from JSON at start; live only via SET_PARAM",
      "beam_size: rival segmentation hypotheses kept, one per 250 ms of boundary time. commit_lag_secs: how old a "
      "boundary on the best path must be before it fires.",
      "beam_size: more alternatives survive long enough to win; fixes the freeze at 24 (§5.7), at ~4× the grouping CPU. "
      "commit_lag: boundaries are revised more and heard later.",
      "beam_size below 6 makes the freeze more likely. commit_lag: boundaries land closer to their moment but are less "
      "often corrected by what follows.",
      "commit_lag is the delay between the event and every audible consequence of the boundary.")

add(P("Meter", H3))
entry("meter.switch_cost", "default 3.0 · live · EDIT 0.1 · 3 Nov 1.0",
      "Log-score penalty for leaving the committed (period, beats) candidate. Because rivals always sit within one "
      "switch cost of the incumbent, it sets <i>how long</i> a better rival waits, not whether it can win (Table 3.1).",
      "Slower, steadier tempo and bar changes; brief periodicities in the lamp no longer flip the meter.",
      "Faster changes. Near 0 the decode becomes a per-frame argmax and the meter can switch several times a second.",
      "Whether the pulse and bar length feel stable or restless.",
      "A quarter-better rival wins after ~0.9 s at 3.0 and ~0.3 s at 1.0. Before v4.9.5 this parameter had almost no "
      "effect because the incumbent fell out of the beam.")
entry("meter.forget", "default 0.98 · live · not on the g family · 3 Nov 0.94",
      "Multiplies every path score each frame: the decode remembers ~1/(1 − f) frames (50 frames, 3.3 s at 0.98; 1.1 s at 0.94).",
      "Longer memory; together with switch_cost, slower changes.",
      "Shorter memory and faster changes; 0.94 roughly halves the default latencies.",
      "Stability of the meter, like switch_cost.",
      "Raise switch_cost first: it is easier to reason about. forget below ~0.9 makes switch_cost nearly irrelevant.")
entry("meter.pf_mix", "default 0.5 · live · EDIT 0.02 · 3 Nov 0.65",
      "period = (1 − pf_mix)·beam period + pf_mix·particle-filter period. The beam's period comes from autocorrelation "
      "of system signals and blob periods; the filter's from blob turnaround onsets.",
      "Tempo follows the moments blobs actually turn, drifting continuously.",
      "Tempo follows the signal-derived beam: steadier, changing in steps when the beam switches.",
      "Whether the pulse breathes with individual blob motions or holds the lamp's overall periodicity.",
      "Only the filter's period is used; its phase estimate is not applied to the clock.")
entry("meter_pf.n_particles", "default 150 · restart",
      "Number of (period, phase) particles.",
      "Smoother, more reliable estimate; more CPU (each particle is scored every frame).",
      "Noisier estimate; fewer than ~50 makes the filter erratic.",
      "Little directly; through pf_mix, steadiness of the tempo.")

add(P("Time-span, prolongation, harmony, evidence and patterns", H3))
entry("timespan.smoothing", "default 0.9 · live · 3 Nov 0.75",
      "Per-blob exponential smoothing of prominence (τ ≈ 0.67 s at 0.9, 0.27 s at 0.75).",
      "Head/ornament ranks change less often, so the paired voices and the mixer move less.",
      "Ranks follow momentary changes; the paired voice hops between blobs.",
      "How stable the foreground is.")
entry("prolongation.smoothing", "default 0.92 · live · EDIT 0.005 · 3 Nov 0.8",
      "Smoothing of tension (τ ≈ 0.83 s at 0.92; 2.2 s at 0.97; 6.7 s at 0.99).",
      "Tension swells and relaxes slowly — phrase-scale arcs.",
      "Tension tracks each surprise and energy spike frame by frame: jittery drive, cutoff and rhythm density.",
      "The time scale of every tension-driven change (drive, brightness, hit density, hall).",
      "The v4.4 companion's \"about 4 s\" for 0.92 was wrong; it is under a second at 15 fps.")
entry("harmony.switch_cost · harmony.forget", "defaults 2.0, 0.95 · live · not on the g family · 3 Nov 1.2, 0.90",
      "As for meter, for the triad decode (memory 1.3 s at 0.95). switch_cost also lowers the pre-sound's resting level, "
      "because rivals sit further below the incumbent.",
      "Chord changes need more sustained support; the field moves less often; quieter pre-sound at rest.",
      "Quicker, more frequent chord changes; louder pre-sound at rest.",
      "Harmonic rhythm and the resting level of the anticipation pad.",
      "The step budget usually decides <i>when</i> a move is licensed; these decide how much support it then needs.")
entry("harmony.temperature", "default 0.8 · live · not on the g family · 3 Nov 1.1",
      "Temperature of the harmony posterior, whose mass off the committed triad is the pre-sound gain.",
      "More mass on rivals: the pre-sound is louder and more constant. With rivals at 0.8× the incumbent's score the "
      "resting gain is about 0.18 at the defaults and 0.48 at the 3 Nov settings (switch cost, forget and temperature "
      "together; Table 3.2).",
      "The pre-sound is near silent until a change is genuinely close.",
      "Only the pre-sound pad (rich palette). The committed harmony itself does not depend on it.")
entry("harmony.step_rate_gain", "default 4.0 · live · EDIT 0.25 · 3 Nov 6.0",
      "budget += w_diagram × gain × dt; a move is fully licensed at budget 1 and the budget resets on every move.",
      "Topological change licenses moves sooner; at high values the budget saturates and the gate stops gating.",
      "Moves wait for more accumulated topological change; harmonic rhythm slows and tracks big reconfigurations.",
      "How often the harmonic field changes — the most direct harmonic-rhythm control.",
      "Watch the triad in the runtime JSON: if it moves every second or two, the budget is saturating; an earlier "
      "session suggested ~1 for this lamp.")
entry("bocpd.hazard · bocpd.signals", "defaults 0.0083 and five signals · restart · 3 Nov 0.025",
      "Prior changepoint probability per frame for each detector, and which signals get one.",
      "Detectors expect change and report it more readily: more changepoint evidence, more boundaries where "
      "changepoint is weighted.",
      "Only large, sustained regime changes register.",
      "Boundary placement, through the changepoint rule.",
      "0.025 (3 Nov) expects a change every 2.7 s, which makes the changepoint rule fire often.")
entry("patterns.tau_secs", "default 3 s · live",
      "Time constant of the moving averages of area, persistence, elongation and period from which each blob's E(k, n), "
      "swing and slot count are built.",
      "Rhythms change rarely, following only slow trends in a blob's shape.",
      "Rhythms follow the blob closely; below ~1 s a flickering blob can change its pattern every few beats.",
      "How stable each blob's rhythmic figure is.")

# ── §16.3 rule tables ─────────────────────────────────────────────────────────
add(P("16.3  Rule weights, module by module", H2))
add(P("Within a module only ratios matter (§3.1). Each table gives the rule's score for the boundary or candidate, "
      "and what making it count more does."))
_gr = [["Rule", "Default (3 Nov)", "Score for a boundary", "Raising it makes boundaries…"],
       ["gap", "1.5 (0.8)", "min(1, time since boundary / phrase mean) × min(1, n_cues): zero without a cue, grows through the phrase",
        "favour cues that come late in a phrase (partly duplicates the hazard)"],
       ["change", "2.0 (3.0)", "clip((max |z| of KE, occupancy, flux, coherence − 1)/3, 0, 1): 0 below 1σ, 1 at 4σ",
        "land on surges and collapses of activity"],
       ["saddle", "2.0 (1.7)", "strength of a new merge-tree saddle (absorbed persistence/60)",
        "land where blobs join in the topology"],
       ["changepoint", "2.5 (3.0)", "min(1, 2 × max BOCPD changepoint probability)",
        "land on statistical regime changes of the five monitored signals"],
       ["regime", "1.0 (1.2)", "clip((max z of conditional entropy, diagram distance − 1)/3)",
        "land where predictability or topology shifts"],
       ["relational", "1.0 (1.2)", "min(1, (pair-distance-variance z − 1)/3 + 0.6·midline crossing + 0.4·collinearity event)",
        "land on configuration changes: spreading, crossing the midline, lining up"],
       ["coincidence", "1.5 (0.8)", "clip((n_cues − 1)/3): 0 for one cue, 1 for four or more",
        "require several cues at once; isolated cues count less"],
       ["count_change", "1.0 (1.0)", "clip((|effective count z| − 1)/3)",
        "land when the number of established blobs changes"],
       ["regularity", "(1.5)", "registered, ignored by HazardGroupingModule (superseded by the hazard)", "—"]]
add(P("<i>Table 16.1 — grouping.rules.</i> Rules that are usually zero and occasionally spike move z most; rules "
      "that are partly on all the time mostly move the median.", SMM))
add(table(_gr, [0.85 * inch, 0.8 * inch, 3.05 * inch, PW - 4.7 * inch]))
_mr = [["Rule", "Default (3 Nov)", "Score for a (period, beats) candidate", "Raising it…"],
       ["periodicity", "2.0 (2.0)", "strongest proposed period within 0.12 octave at ×1, ×2, ×½, ×3, ×⅓ (clipped to 1)",
        "makes the meter follow the clearest periodicity"],
       ["london_prior", "1.0 (0.4)", "exp(−ln²(period/0.7)/0.72): 1 at 0.7 s, 0.65 at 0.4 s, 0.22 at 2.0 s",
        "pulls the tactus toward 0.6–0.8 s"],
       ["cardinality", "1.0 (1.6)", "1 if beats = clamp(round(effective count), 2, 6), else 0.5 (neutral with ≥ 5 blobs: 5 and 6 are never proposed)",
        "makes the bar length follow the number of blobs"],
       ["ratio_evidence", "1.0 (1.4)", "slowest/fastest blob period near 3:2 → 1 for 3 beats; otherwise 1 for 2 or 4 beats, 0.4 for the rest",
        "favours triple meter when blobs cycle in 3:2"],
       ["onset_alignment (pf)", "2.0 (2.5)", "mean over onsets of the last 8 s of 1 − 2·distance to the particle's nearest beat",
        "ties the filter's tempo to blob turnarounds"],
       ["pf_continuity (pf)", "1.0 (0.6)", "exp(−log₂²(period/beam period)/0.5)", "keeps the filter near the beam's period"],
       ["pf_london (pf)", "0.5 (0.3)", "London prior on the particle period", "pulls the filter toward 0.7 s"]]
add(P("<i>Table 16.2 — meter.rules and meter_pf.rules.</i>", SMM))
add(table(_mr, [1.1 * inch, 0.8 * inch, 3.0 * inch, PW - 4.9 * inch]))
_tr = [["Rule", "Default (3 Nov)", "Term", "Raising it makes heads of…"],
       ["integrated_persistence", "1.0 (0.4)", "accumulated persistence × time / the largest ever recorded", "long-lived, clear blobs"],
       ["tree_depth", "1.0 (1.2)", "1 − merge-tree depth / max depth", "blobs near the root (background masses)"],
       ["coupling", "0.8 (0.8)", "|corr(blob vertical velocity, aggregate flux)| over 64 frames", "blobs moving with the convection"],
       ["recurrence", "0.6 (0.4)", "intended: 1 for a re-identified id under 5 frames of age; in practice every blob's 2nd–5th frame", "newborn blobs, briefly (see §18)"],
       ["energy", "0.6 (1.0)", "accumulated ½·area·speed² × time / the largest ever recorded", "big, fast blobs"],
       ["surface", "1.2 (2.0)", "½(near a strong beat + last pitch in the field); the beat term is the same for every blob",
        "blobs already sounding chord tones (the beat term shifts everyone equally)"]]
add(P("<i>Table 16.3 — timespan.rules.</i> The two accumulated terms are normalised by all-time maxima that are never "
      "pruned, so over a long session they fade for new blobs (§18).", SMM))
add(table(_tr, [1.25 * inch, 0.8 * inch, 3.0 * inch, PW - 5.05 * inch]))
_pr = [["Rule", "Default (3 Nov)", "Term", "Raising it makes tension follow…"],
       ["surprisal", "1.0 (1.8)", "min(1, surprisal bits / 6)", "unexpected transitions of the lamp's coarse state"],
       ["w_equilibrium", "1.0 (0.5)", "min(1, 2 × EMD to the equilibrium grid)", "distance from how the lamp looked at the start"],
       ["ke", "0.8 (1.4)", "min(1, KE / running max KE)", "sheer activity"],
       ["cond_entropy", "0.8 (0.4)", "normalised conditional entropy (= ambiguity)", "uncertainty about what comes next"]]
add(P("<i>Table 16.4 — prolongation.rules.</i> Normalised by Σw: proportions only.", SMM))
add(table(_pr, [1.1 * inch, 0.8 * inch, 2.4 * inch, PW - 4.3 * inch]))
_hr = [["Rule", "Default (3 Nov)", "Score for a candidate triad", "Raising it…"],
       ["parsimony", "2.0 (1.4)", "1/(1 + number of P/L/R steps); stay = 1", "prefers staying or single steps"],
       ["step_gate", "2.0 (1.5)", "move: min(1, budget); stay: 1 − 0.6·min(1, budget)", "ties chord changes to accumulated topological change"],
       ["direction", "1.5 (1.5)", "w_equilibrium trend away (+) / toward (−) home: 1 if the move agrees (or stays), 0.2 if not; 0.7/0.5 when the trend is flat",
        "makes harmonic distance from home mirror the lamp's distance from rest"],
       ["size_license", "1.0 (1.8)", "compound moves: max(tension, surprisal/6); primitive: 1 − 0.3 × that", "licenses big leaps under tension"],
       ["content_fit", "1.0 (0.8)", "0.3 + 0.7 × share of sounding pitch classes in the triad; 0.6 when none are reported", "nothing in this build (no pitch classes are reported)"]]
add(P("<i>Table 16.5 — harmony.rules.</i>", SMM))
add(table(_hr, [0.95 * inch, 0.8 * inch, 3.15 * inch, PW - 4.9 * inch]))

# ═════════════════════════════════════════════════════════════════════════════
# §17 tuning, §18 gaps & corrections, Tables A–G, appendix, glossary, build
# ═════════════════════════════════════════════════════════════════════════════

add(P("17  Tuning: from symptom to parameter", H1))
add(P("Change one family at a time, listen for a few minutes, and read governor_runtime.json (written every 5 s) "
      "rather than guessing. diagnose_score_grammar.py checks the wiring end to end before you start."))
_tg = [["What you notice", "What to check in governor_runtime.json", "What to change"],
       ["No phrase boundaries for minutes; timbre never resets", "grouping.n_boundaries flat; every beam t0 old",
        "the beam freeze (§5.7): grouping.beam_size 24 in the JSON, restart"],
       ["Boundaries every few seconds; schema and melody colour churn", "phrase_model.floor_active true, raw_mean_secs low",
        "raise prior_phrase_secs; lower change/changepoint weights; bocpd.hazard back to 0.0083; reset_learning"],
       ["Boundaries ignore obvious events (a big merge, a surge)", "evidence z at the event; n_cues_gated rising",
        "raise that event's rule (saddle, change, count_change); lower min_cue_age_secs if real blobs are being gated"],
       ["Boundaries keep coming all through a busy passage", "evidence median lagging the activity",
        "raise evidence_rate (0.02–0.04)"],
       ["Tempo or bar flips restlessly", "meter.switches climbing quickly",
        "raise meter.switch_cost; raise forget toward 0.98; lower pf_mix"],
       ["Tempo never changes", "one committed period for minutes", "lower switch_cost; raise pf_mix"],
       ["Tempo follows one blob, not the lamp", "roles.meter dominated by one id",
        "raise virtual_signal_bias; raise roles.temperature"],
       ["Chords change every second or two", "triad history; budget saturating",
        "lower harmony.step_rate_gain (≈ 1); raise step_gate; raise harmony.switch_cost"],
       ["Harmony wanders and never comes home", "distance_home stays high while the lamp settles", "raise harmony.rules.direction"],
       ["Pre-sound pad always audible", "harmony posterior off the committed triad ≥ 0.4 at rest",
        "lower harmony.temperature; raise harmony.switch_cost"],
       ["Tension jittery or pinned", "tension trace", "raise prolongation.smoothing; rebalance the four tension weights"],
       ["Paired voice hops between blobs", "prominence ranks swapping", "raise timespan.smoothing; lower surface"],
       ["Each blob's rhythm keeps changing", "—", "raise patterns.tau_secs"],
       ["Governor right but inaudible", "—", "routing depths, VoiceManager.score_gain, pattern_gain (stage 5, §2)"]]
add(table(_tg, [2.0 * inch, 2.15 * inch, PW - 4.15 * inch]))
add(P("<b>Starting points.</b> The 3 November values (Table D, last column) made every decoder roughly twice as quick as the "
      "defaults and set a 9 s phrase prior and a BOCPD hazard of 0.025, so every structural layer moved faster than "
      "the defaults intend. An earlier session recommended moving back toward a ~22 s prior, a 10 s floor, step_rate_gain ≈ 1 and "
      "harmony.forget 0.98. With the beam widened to 24, a reasonable start is the code defaults with prior_phrase_secs "
      "around 30 (the wider beam shortens phrases, Table 5.3), then adjust by ear."))

# §18 ──────────────────────────────────────────────────────────────────────────
add(P("18  Known gaps, inert parameters and corrections", H1))
add(P("18.1  Defects found while writing this edition", H2))
addall(bullets([
    "<b>Grouping beam freeze</b> (§5.7) — boundaries can stop for good. Workaround: beam_size 24. Fix: age-banded pruning.",
    "<b>Schema bias with raw entropy</b> (§10) — bias_from_state receives conditional entropy in bits; above 1.4 bits "
    "plateau's probability goes negative. Fix: pass the normalised ambiguity.",
]))
add(P("18.2  Computed but not consumed (or only partly)", H2))
_gap = [["Item", "Status in the uploaded code", "Consequence"],
        ["roles.init.*", "never read", "editing them does nothing"],
        ["role weights for grouping, time-span, prolongation, harmony", "computed; only the max over roles is stamped as "
         "ROLE_WEIGHT, which has no default routing; blend_by_role() is never called", "roles.temperature and "
         "virtual_signal_bias act only on the meter election (and ROLE_WEIGHT)"],
        ["meter.temperature, meter posterior", "logged only", "diagnostic"],
        ["particle-filter phase", "estimated, not applied", "the clock's phase is its own; onsets affect tempo only"],
        ["meter cardinality ≥ 5 blobs; 6-beat bars", "5 and 6 beats are never proposed", "cardinality is neutral with five or "
         "more blobs; ratio_evidence can only favour 3"],
        ["content_fit", "set_sounding_pcs() is never called", "the rule returns 0.6 for every candidate: a constant"],
        ["density_ceiling", "computed every frame, read by nothing", "no density cap exists (the v4.10 companion was wrong "
         "to say it caps hits)"],
        ["schema realize() / schema_patterns()", "defined, never called", "schemas are heard only through the melody scale"],
        ["ScoreState.hazard", "legacy event-gap ratio, read by no sound module", "—"],
        ["boundary ply and attack reset", "applied for one frame", "doubling touches only ~67 ms of rendered hits; the "
         "attack only matters for a voice starting that frame"],
        ["integrated_persistence, energy normalisers", "per-id dictionaries never pruned; divided by all-time maxima",
         "over a long session these two terms fade toward 0 for new blobs"],
        ["surface on_beat", "global, not per blob", "adds the same beat-synchronous amount to every prominence"],
        ["recurrence term", "seen_ids gains every id on its first frame", "1 for every blob from its 2nd to 5th frame of age: "
         "a newborn bonus, not re-identification"],
        ["prominence scale", "unnormalised sum (values above 1 are normal)", "only ranks are used downstream"],
        ["equilibrium grid", "the first non-empty occupancy grid", "'distance from rest' is distance from the opening state"],
        ["predicted_triad", "the walker's own preview, not the decoder's runner-up", "the pre-sound can anticipate a "
         "triad the decoder is not currently weighing"],
        ["bias_from_state tension", "uses the previous frame's tension", "negligible"]]
add(table(_gap, [1.9 * inch, 2.55 * inch, PW - 4.45 * inch]))
add(P("18.3  Corrections to earlier companions", H2))
addall(bullets([
    "<b>v4.2:</b> grouping beam (2 candidates), commit_threshold, grouping switch_cost/forget/temperature, the 1.5 s "
    "refractory and the regularity weight were removed in v4.4. The macrostate symbol has 81 values, not ≤ 243 (the "
    "occupancy-entropy digit was dropped in v4.6), and ambiguity is normalised by the observed alphabet, not divided by 3. "
    "The blob pattern takes n from the blob's own period and rotation from its id (v4.9.3), not n from persistence and "
    "rotation from beat phase; the look-ahead is 0.30 s, not 250 ms. The period ratio is slowest to fastest blob, not the "
    "two slowest. The 'Tension phase' driven by hazard and the 'density ceiling' as a governed parameter are not wired. "
    "The Kuramoto order no longer reads ~1 permanently (fixed in v4.3).",
    "<b>v4.4:</b> tension smoothing 0.92 is τ ≈ 0.83 s, not \"about 4 s\". The particle filter's phase does not lock "
    "the clock to physical events. The caveat that beams evict their incumbent was fixed in v4.9.5.",
    "<b>v4.10:</b> density_ceiling does not cap hit density; surprisal is in bits, not nats.",
]))

# ── Landscape reference tables ────────────────────────────────────────────────
add(NextPageTemplate("land"))
add(PageBreak())
add(P("Table A — Pattern protocol, primitives, transformations, queries", H1))
_ta = [["Name", "Signature", "Semantics", "Used by the governor"],
       ["PROTOCOL / TYPES (pattern_language.py)"],
       ["Span", "Span(start, end)", "Time span in cycles (one cycle = one bar). cycles(), intersect().", "core"],
       ["Event", "Event(start, end, value, velocity, degree, tags)", "A hit: discrete onset with duration, accent [0, 1], optional scale degree, free tags.", "core"],
       ["Pattern", "query(span) → [Event]", "The protocol: any object with query() is a pattern (Tidal's model: a function from span to events).", "core"],
       ["FnPattern", "FnPattern(fn, label); p >> tf", "Pattern from a query function; fluent transform application with >>.", "core"],
       ["PRIMITIVES"],
       ["silence / pure", "silence(); pure(value, velocity)", "No events / one whole-cycle event per cycle.", "—"],
       ["steps", "steps([1, 0, 1, 1])", "Subdivide each cycle into equal slots; falsy = rest.", "via euclid"],
       ["euclid", "euclid(k, n, rotation)", "E(k, n): k hits as evenly as possible over n slots (Bjorklund/Toussaint); E(3, 8) = tresillo.", "every blob pattern and paired pattern"],
       ["from_events / sequence / stack", "from_events(evs, period); sequence(p1, …); stack(p1, …)", "Explicit repeating events; one pattern per cycle in turn (Tidal cat); superimpose.", "— (schemas would use from_events)"],
       ["TRANSFORMATIONS (21 registered; Pattern → Pattern; composable via compose() and apply_spec())"],
       ["fast / slow", "fast(f); slow(f)", "Speed up (density up) / slow down by a factor.", "fast(2) above tension 0.7; slow(n / beats) on every blob pattern"],
       ["rotate / rev / iter / palindrome", "rotate(steps, n); rev(); iter(n); palindrome()", "Shift earlier by steps/n of a cycle; reverse each cycle; progressive rotation; alternate forward and reversed cycles.", "—"],
       ["degrade", "degrade(p, seed)", "Drop hits with probability p (deterministic per position and seed).", "ornamental 0.55(1 − tension); paired 0.30(1 − tension)"],
       ["mask / superimpose / every / chunk / off", "mask(m); superimpose(f); every(n, f); chunk(n, f); off(t, f)", "Boolean AND with a mask; stack with a transformed copy; apply f every n-th cycle; apply f to a rotating 1/n; delayed transformed copy (canon).", "—"],
       ["swing", "swing(amount, subdiv)", "Delay every second subdivision by amount of a slot.", "0.35 × elongation, subdivided by n"],
       ["ply", "ply(n)", "Repeat each hit n times within its own duration.", "ply(2) on a boundary frame (ornamental; paired if strength > 0.6)"],
       ["accent / velocity", "accent(pattern, floor); velocity(k)", "Multiply velocity by an accent pattern / by k.", "velocity 0.55 + 0.45·rank"],
       ["transpose / invert / arp", "transpose(n); invert(pivot); arp(degrees)", "Shift degrees; mirror degrees; assign successive degrees to successive hits.", "arp([1, 3, 5, 8][: 2–4 by tension])"],
       ["tag / density", "tag(label); density(d)", "Attach a tag; keep a fraction d of hits ranked by velocity.", "—"],
       ["QUERIES AND SCHEDULING"],
       ["look-ahead render", "PatternScheduler.render(slot, pattern, clock, now)", "Renders events from the last rendered second to now + 0.30 s; progress tracked in seconds so clock re-anchoring cannot silence a slot; onsets pulled by the elastic clock; timestamped OSC bundles to \\mpeHit.", "every frame (tick_patterns)"],
       ["spec", "apply_spec(p, [(\"degrade\", 0.3, id), (\"ply\", 2)])", "Serialisable transform list the governor emits.", "pattern_for_blob, paired_pattern_for_blob"],
       ["blob pattern", "ScoreGovernor.pattern_for_blob(blob)", "E(k, n): n = beats in the blob's own cycle (3–16), k from area and n, rotation = id mod n; spec from tension, rank, elongation, boundary.", "yes"],
       ["paired pattern", "paired_pattern_for_blob(blob)", "E(round(2·beats·(0.5 + 0.25·tension)), 2·beats), rotated by phrase position.", "yes (top third by prominence)"],
       ["schema pattern", "ScoreGovernor.schema_patterns()", "(melody, bass) patterns of the current schema with neighbour-tone ornament = tension.", "not called"]]
_bands_a = [i for i, r in enumerate(_ta) if len(r) == 1]
add(table(_ta, [1.75 * inch, 2.35 * inch, 3.6 * inch, LW - 7.7 * inch], band_rows=_bands_a))

add(PageBreak())
add(P("Table B — Schema lexicon, succession and where each schema is heard", H1))
_tb = [["Schema", "Origin", "Melody degrees", "Bass degrees", "Beats · tension profile", "Tags", "Description", "Melody scale colour"]]
for (name, origin, mel, bass, ten, tags, doc) in LEX:
    _tb.append([f"<b>{name}</b>", origin, str(list(mel)).replace("None", "–"), str(list(bass)).replace("None", "–"),
                f"{len(mel)} · {', '.join(f'{x:g}' for x in ten)}", ", ".join(tags), doc,
                "+ degrees " + " and ".join(str(d) for d in field_neighbours(name))])
add(table(_tb, [0.75 * inch, 0.7 * inch, 1.05 * inch, 1.05 * inch, 1.6 * inch, 0.95 * inch, 2.45 * inch, LW - 8.55 * inch]))
_bt = schema_base_table()
_cad = sorted(_bt["cadence"].items(), key=lambda kv: -kv[1])
_bias_lo = schema_biased_row("cadence", tension=0.2, H=0.6)
_bias_hi = schema_biased_row("cadence", tension=0.8, H=0.6)
add(Spacer(1, 4))
add(P("<b>Succession.</b> Base table (rows sum to 1): immediate repeat ×0.35; resolving → tension ×1.6; tension → "
      "resolving ×1.6; closing → opening ×2.0; rising → descending ×1.3. Base row after cadence: "
      + ", ".join(f"{k} {v:.2f}" for k, v in _cad[:6]) + " …  At a boundary bias_from_state reweights tagged columns "
      "(tension 0.6 + 1.2·t, resolving 1.6 − t, dense 0.5 + H, sparse 1.4 − H, opening ×2 always, converging ×3 on a "
      "merge cue, diverging ×3 on a split cue). Example, after cadence with H = 0.6 bits: at tension 0.2 the most likely "
      "successors are " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(_bias_lo.items(), key=lambda kv: -kv[1])[:4])
      + "; at tension 0.8, " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(_bias_hi.items(), key=lambda kv: -kv[1])[:4])
      + ". <b>Melody scale colour</b>: the two non-chord degrees FieldScale adds to the triad (the schema's most used, "
      "ties broken in the order 2, 6, 4, 7), mapped through the Ionian or Aeolian mode by the triad's quality.", SM))

add(PageBreak())
add(P("Table C — System state, the Markov expectation model, and the non-tonal definitions", H1))
_tc2 = [["Element", "Definition / computation", "Measures", "Feeds"],
        ["MACROSTATE SCALARS (SystemSummary; the 8-vector)"],
        ["occupancy_entropy", "Shannon entropy of the area-weighted 8 × 6 occupancy grid over the ROI, normalised", "spatial disorder", "z-score and BOCPD signal; change rule"],
        ["persistence_entropy", "entropy of normalised H0 lifetimes", "topological evenness", "history only"],
        ["coherence", "|Σ v| / Σ |v| over moving blobs (Vicsek order)", "collective motion", "symbol digit; z-score; BOCPD"],
        ["ke_total", "Σ ½·area·speed²", "activity", "symbol digit (÷ KE_ref); log(1 + KE) z-score and BOCPD; tension"],
        ["w_equilibrium", "marginal EMD between the occupancy grid and the equilibrium grid (first non-empty grid)", "distance from rest", "tension; harmony direction"],
        ["w_diagram", "2-Wasserstein distance between consecutive persistence diagrams (Hungarian with diagonal; gudhi/POT if present)", "rate of topological change", "harmony step budget; regime rule"],
        ["blob_count", "tracked blobs (raw); the symbol uses the effective count", "population", "symbol digit (effective count)"],
        ["tree_depth", "maximum depth of the merge tree", "hierarchy depth", "sys:tree role score"],
        ["EXTRAS (each frame; not in the symbol)"],
        ["kinematic", "height and vertical velocity history per id; phase and period from zero crossings of detrended height", "oscillation", "meter proposals; Kuramoto; role scores; pattern n"],
        ["relational", "pair-distance mean and variance, clustering, collinearity (SVD), hull area, centre of mass, Kuramoto order over true phases (0 if fewer than two resolved)", "constellation", "relational rule; elastic strength; master space"],
        ["aggregate", "KE, vertical flux (area-weighted, + = rising), coherence, centre-of-mass height, mean speed", "whole lamp", "evidence; register_center"],
        ["permutation entropy", "ordinal-pattern entropy (order 3) of KE and flux windows; per blob of height", "regularity", "prolongation role score"],
        ["MARKOV EXPECTATION (MarkovExpectation)"],
        ["symbol", "4 base-3 digits: effective count {≤ 1.5 | ≤ 3.5 | more}, coherence {0.35, 0.7}, KE/KE_ref {0.15, 0.5}, flux {−0.05, 0.05} → 81 symbols", "coarse macrostate", "transition counts"],
        ["counts", "Dirichlet prior 0.05 per observed symbol; a row decays ×0.999 each time it is visited", "learned transitions", "all of the below"],
        ["surprisal", "−log₂ P(symbol_t | symbol_t−1), bits", "unexpectedness", "tension; SURPRISAL source (÷ 6); size licence; master"],
        ["conditional entropy", "H(next | current), bits; normalised by log₂(observed alphabet) = ambiguity", "local uncertainty", "ambiguity: pitch field, gravitation, noise, tension; raw: regime rule, schema bias"],
        ["entropy rate · predicted next entropy · recurrence", "Σ π(s) H(next | s); Σ P(t | s) H(next | t); nearest past summary", "global uncertainty; form", "runtime state only"],
        ["TONIC, CHORD, DISTANCE, DISSONANCE"],
        ["tonic", "home triad C major, paired with the equilibrium grid", "home", "TonnetzWalker.home"],
        ["chord", "current triad + ♭7, 9, 11 added at ambiguity 0.35, 0.6, 0.85", "pitch field", "gravitation; melody scale; hit root"],
        ["distance from tonic", "Tonnetz path length to home (harmonic) and w_equilibrium (physical), linked by the direction rule", "far from home ⇔ far from rest", "direction rule; distance_home"],
        ["dissonance", "Plomp–Levelt-shaped interval roughness of the pitch-class set, blended 0.6/0.4 with tension", "sensory roughness", "roughness_target → detune, filter mode"],
        ["tension", "weighted, normalised composite of four terms, smoothed (§8)", "prolongational scalar", "TENSION source and everything in §8"]]
_bands_c = [i for i, r in enumerate(_tc2) if len(r) == 1]
add(table(_tc2, [1.6 * inch, 4.4 * inch, 1.4 * inch, LW - 7.4 * inch], band_rows=_bands_c))

add(PageBreak())
add(P("Table E — Governor modules, candidates and rules", H1))
_te = [["Module", "Type / rule", "Candidates or rule semantics", "Weight (3 Nov)"],
       ["grouping", "HazardGroupingModule — HSMM, beam Viterbi (6)", "hypotheses 'last boundary at t0'; P from Gamma hazard × evidence LR; commit after 1.5 s; re-placement within 1.0 s", "—"],
       ["", "gap · change · saddle · changepoint", "late-phrase cue · |z| surge · tree saddle · BOCPD (Table 16.1)", "1.5 (0.8) · 2.0 (3.0) · 2.0 (1.7) · 2.5 (3.0)"],
       ["", "regime · relational · coincidence · count_change", "entropy/diagram z · configuration · several cues · effective count z", "1.0 (1.2) · 1.0 (1.2) · 1.5 (0.8) · 1.0 (1.0)"],
       ["meter", "MeterModule — Viterbi, beam 5, incumbent kept, 6 % period tolerance", "(period, beats ∈ {2, 3, 4}) for the top 3 proposed periods + incumbent; clock period mixed with the filter", "switch 3.0 (1.0), forget 0.98 (0.94)"],
       ["", "periodicity · london_prior · cardinality · ratio_evidence", "Table 16.2", "2.0 (2.0) · 1.0 (0.4) · 1.0 (1.6) · 1.0 (1.4)"],
       ["meter_pf", "MeterParticleFilter — 150 particles", "(period 0.4–2.0 s, phase); jitter 0.02 / 0.03 s; resample at ESS &lt; N/2", "—"],
       ["", "onset_alignment · pf_continuity · pf_london", "Table 16.2", "2.0 (2.5) · 1.0 (0.6) · 0.5 (0.3)"],
       ["harmony", "HarmonyModule — Viterbi, beam 5, stay always kept", "current triad + P, L, R (+ PL, LP, PR, RP, LR, RL when max(tension, surprisal/6) > 0.5); commit = Tonnetz move, budget reset", "switch 2.0 (1.2), forget 0.95 (0.90), T 0.8 (1.1)"],
       ["", "parsimony · step_gate · direction · size_license · content_fit", "Table 16.5", "2.0 (1.4) · 2.0 (1.5) · 1.5 (1.5) · 1.0 (1.8) · 1.0 (0.8)"],
       ["timespan", "weighted sum per blob, EMA", "no beam; rank → prominence_rank, top third → paired_ids", "smoothing 0.9 (0.75)"],
       ["", "integrated_persistence · tree_depth · coupling · recurrence · energy · surface", "Table 16.3", "1.0 (0.4) · 1.0 (1.2) · 0.8 (0.8) · 0.6 (0.4) · 0.6 (1.0) · 1.2 (2.0)"],
       ["prolongation", "normalised weighted composite, EMA", "no beam; tension; ambiguity = normalised conditional entropy", "smoothing 0.92 (0.8)"],
       ["", "surprisal · w_equilibrium · ke · cond_entropy", "Table 16.4", "1.0 (1.8) · 1.0 (0.5) · 0.8 (1.4) · 0.8 (0.4)"],
       ["schema", "SchemaMarkov — first-order table, biased at boundaries", "12 frames (Table B); next() at each committed boundary", "—"],
       ["roles", "softmax per role over blobs and sys:* contributors", "grouping root proximity; meter periodicity; timespan prominence; prolongation erraticness; harmony slowness", "T 0.6 (0.65), bias 0.5 (0.35)"],
       ["NOT IMPLEMENTED (candidates for later)"],
       ["register · texture · density", "beam over bands / archetypes; particle filter over events per second", "evidence: centre-of-mass height, hull, tree balance; Colless index, persistence entropy; count, KE, ambiguity", "—"],
       ["schema as a rule module · form", "replace Markov sampling; beam over section labels", "tag fit to tension, footprint vs phrase length; A/B/A′ from nearest_past_state()", "—"]]
_bands_e = [i for i, r in enumerate(_te) if len(r) == 1]
add(table(_te, [1.0 * inch, 2.75 * inch, 4.0 * inch, LW - 7.75 * inch], band_rows=_bands_e))

add(PageBreak())
add(P("Table F — Signal election (elect signals, not blobs)", H1))
_tf = [["Signal", "Drawn from", "Analysis", "What it decides", "Implemented"],
       ["METER CANDIDATE BANK (autocorrelation peak over 256 frames, every 6 frames; lag folded into 0.4–2.0 s by halving)"],
       ["ke", "aggregate Σ ½·area·speed² (÷ KE_ref)", "periodicity_strength", "candidate period; strength × (0.5 + meter weight of sys:ke)", "yes"],
       ["flux", "area-weighted vertical velocity", "same", "the convection overturn as master period", "yes"],
       ["occupancy_entropy", "distributional", "same", "breathing of spatial disorder", "yes"],
       ["kuramoto", "relational synchronisation", "same; also sets elastic k = 0.15 + 0.85·R", "candidate period; grid strength", "yes"],
       ["com_y", "centre-of-mass height", "same (never a role contributor: weight 0.2)", "bulk oscillation period", "yes"],
       ["per-blob height", "kinematic", "zero-crossing period (≥ 3 crossings)", "candidate periods at 0.6 × (0.5 + blob weight); slowest/fastest ratio near 3:2 favours 3 beats", "yes"],
       ["blob turnarounds", "kinematic events (direction changes)", "onset list, last 8 s", "particle-filter alignment", "yes"],
       ["OTHER ROLES"],
       ["prolongation ← sys:*", "ke, flux, occupancy, kuramoto", "spectral flatness × bias", "a share of the prolongation role (not consumed)", "computed"],
       ["grouping ← sys:tree", "merge-tree depth", "bias × 1 (depth > 1) or × 0.3", "a share of the grouping role (not consumed)", "computed"],
       ["harmony ← sys:equilibrium", "w_equilibrium", "constant bias", "a share of the harmony role (not consumed); the trend itself drives the direction rule", "computed"],
       ["POTENTIAL — NOT IMPLEMENTED"],
       ["relative phase (pairs)", "relational", "phase difference", "strong-beat placement; metric tension", "no"],
       ["elongation breathing", "geometry", "autocorrelation of elongation", "subdivision evidence", "no"],
       ["transfer-entropy hub", "information", "directional influence graph", "prominence; role weight", "no"],
       ["persistence-entropy cycle", "topological", "periodicity of persistence entropy", "texture pulse", "no"],
       ["spectral peak", "any", "peak-to-flatness instead of autocorrelation", "alternative strength", "no"]]
_bands_f = [i for i, r in enumerate(_tf) if len(r) == 1]
add(table(_tf, [1.5 * inch, 1.9 * inch, 2.2 * inch, 3.2 * inch, LW - 8.8 * inch], band_rows=_bands_f))

add(PageBreak())
add(P("Table G — Files and integration points (as uploaded, 5 November 2026)", H1))
_tgf = [["File", "Version", "Contents / hook"],
        ["score_governor.py", "v4.9.5", "ScoreState; all rules; MeterModule, MeterParticleFilter, HarmonyModule; roles; evidence and gating; prominence; tension; pattern and paired voices; DEFAULT_WEIGHTS; EDIT handling with bounds; per-blob stamping"],
        ["hazard_grouping.py", "v4.9.3", "GammaIntervalModel, RobustStandardiser, HazardGroupingModule (HSMM beam decode, commit lag, revision window, reset_learning)"],
        ["preference_rules.py", "v4.9.5", "Rule, RuleRegistry (copies per instance), WeightStore, PreferenceRuleModule (_beam, same_candidate, incumbent entry), ParticleFilterModule, softmax_weights"],
        ["system_state.py", "v4.9.3", "SystemSummary, entropies, EMD and diagram Wasserstein, BOCPD, MarkovExpectation, SystemStateTracker (count_override), periodicity and spectral flatness"],
        ["harmony_tonnetz.py", "v4.2", "Triad, P/L/R and compounds, Tonnetz distance and paths, TonnetzWalker (pitch_field, predict), roughness_proxy"],
        ["schema_lexicon.py", "v4.2", "12 schemas, SchemaMarkov (bias, bias_from_state, next), realize(), degree_to_freq"],
        ["pattern_language.py", "v4.2", "Span/Event/Pattern, primitives, 21 transforms, apply_spec, PatternScheduler (seconds-based progress, timed OSC bundles)"],
        ["elastic_clock.py", "v4.2", "ElasticClock (phase-preserving set_period, London bounds, pull, strong beats)"],
        ["melody_rhythm.py", "v4.9.3", "FieldScale (scale from pitch field + schema, latched on the beat), onset pull from the clock"],
        ["voice_manager.py", "v4.9.x", "score_state / score_gain; score layer in _compute_targets (gravitation, mixer, roughness, boundary attack); stamps score_freq_hz"],
        ["routing.py", "v4.10.1", "eight governor Sources; ten default governor routings; Y_NORM fix"],
        ["controller.py", "v4.9.5", "g family (19 governor paths), fine/coarse steps, r = reset, PARAM_DOCS one-liners"],
        ["synth_palette.py · blob_synth_rich.scd", "v4.10.6", "master space mapping from ScoreState, reverb bloom on boundaries, pre-sound of the predicted triad"],
        ["audible_lava.py", "v4.11", "governor construction (fps 15), tick_patterns, gov.* SET_PARAM routing, RAVE layer, k (respawn) and p (palette) keys"],
        ["diagnose_score_grammar.py", "—", "end-to-end wiring check: stamping, routing, voice layer, silent failures"],
        ["governor_weights.json · governor_runtime.json · governor_log.txt", "_version 3", "initial values (written if missing) · live state every 5 s · one JSON line per write"],
        ["tests", "—", "test_score_grammar, test_hazard_grouping, test_beam_incumbent, test_v493_changes, test_v49_wiring and others"]]
add(table(_tgf, [2.6 * inch, 0.8 * inch, LW - 3.4 * inch]))

add(PageBreak())
add(P("Appendix — Code constants that are not JSON weights", H1))
_ap = [["Constant (file)", "Value", "Effect"],
       ["TARGET_FPS (audible_lava)", "15", "governor update rate; every time constant in this document assumes it"],
       ["pattern_gain · orn_dur_scale (score_governor)", "0.35 · 0.5", "ornamental hit level (0 disables the layer) · hit length as a share of its slot"],
       ["PAIR_FRACTION · pair_octaves · pair_gain · pair_dur_scale", "0.33 · 1 · 0.55 · 0.42", "share of blobs paired · octave below · level relative to pattern_gain · hit length"],
       ["scheduler look-ahead", "0.30 s", "how far ahead hits are rendered and bundled"],
       ["period_every", "6 frames", "how often periodicity analyses run"],
       ["PERS_GATE_LO · PERS_GATE_W · PERS_REF_TAU · COUNT_SD_MIN", "0.10 · 0.30 · 30 s · 0.15", "effective-count gate and count z floor (§4.3)"],
       ["_z α · clip", "0.02 · 3σ", "rolling z-scores (§4.1)"],
       ["LR_MIN · LR_MAX · REVISION_WINDOW_S · t0 bin", "0.05 · 20 · 1.0 s · 250 ms", "grouping evidence bounds, re-placement window, beam resolution"],
       ["prior shape · interval forget · standardiser CLIP / warm-up", "4 · 0.995 · 4 MAD / 30 and 10 samples", "duration model and evidence standardiser (§5.2–5.3)"],
       ["MeterModule PERIOD_TOL · beam (meter, harmony)", "6 % · 5", "same-hypothesis tolerance · candidates kept"],
       ["particle jitter · bounds", "0.02 s / 0.03 s · period 0.4–2.0 s, phase 0–4 s", "particle-filter exploration"],
       ["TACTUS_MIN/MAX · SUBDIV_MIN_S · BAR_MAX_S · elastic", "0.4/2.0 s · 0.1 s · 6 s · 0.15 + 0.85·R", "London bounds and grid pull"],
       ["Markov prior · forgetting · quantisation edges", "0.05 · 0.999 · see Table C", "expectation model"],
       ["compound-move threshold · added-tone thresholds · gravitation", "0.5 · 0.35/0.6/0.85 · 0.3 + 0.6(1 − ambiguity)", "harmony"],
       ["roughness_target · density_ceiling", "0.6·roughness + 0.4·tension · clip(4 + 8(1 − amb) + 4·tension, 2, 16)", "dissonance target · computed, unused"],
       ["VoiceManager.score_gain", "1.0", "scales the score layer only"],
       ["MasterSpace bloom threshold (synth_palette)", "boundary strength ≥ 0.3", "one reverb swell per boundary"]]
add(table(_ap, [3.2 * inch, 2.6 * inch, LW - 5.8 * inch]))

add(Spacer(1, 10))
add(P("Glossary", H2))
_gl = [["Term", "Meaning"],
       ["BOCPD", "Bayesian Online Changepoint Detection (Adams & MacKay 2007)"],
       ["EDIT surface", "the controller's on-screen parameter editor; the g family holds the governor paths"],
       ["EMA", "exponential moving average"],
       ["EMD", "earth mover's distance (here a marginal approximation on occupancy grids)"],
       ["ESS", "effective sample size of a particle cloud, 1/Σw²"],
       ["GTTM", "A Generative Theory of Tonal Music (Lerdahl & Jackendoff 1983)"],
       ["H0", "zeroth persistent homology: connected components of the thresholded image, born and dying with threshold"],
       ["HSMM", "hidden semi-Markov model: a hidden-state model with explicit state durations"],
       ["HUD", "head-up display: the on-screen status overlay"],
       ["IDyOM", "Information Dynamics of Music, Pearce's variable-order expectation model"],
       ["KE", "kinetic energy, Σ ½·area·speed² over blobs"],
       ["Kuramoto order", "|mean of e^(i·phase)| over oscillators: 1 = in lockstep, 0 = spread"],
       ["LR", "likelihood ratio"],
       ["MAD", "median absolute deviation; 1.4826·MAD estimates σ for normal data"],
       ["OSC", "Open Sound Control, the messaging protocol between Python and SuperCollider"],
       ["P, L, R", "neo-Riemannian parallel, leading-tone exchange and relative transformations"],
       ["RAVE", "Realtime Audio Variational autoEncoder (the neural audio layer)"],
       ["ROI", "region of interest: the cropped lamp image"],
       ["Tonnetz", "the lattice of pitch classes (fifths, major and minor thirds) on which triads are triangles"]]
add(table(_gl, [1.4 * inch, LW - 1.4 * inch]))


# ── build ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    doc = make_doc(OUT)
    doc.build(STORY)
    print("wrote", OUT, "(unicode font)" if UNICODE else "(ASCII fallback)")
