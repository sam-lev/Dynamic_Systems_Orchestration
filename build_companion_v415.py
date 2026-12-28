#!/usr/bin/env python3
# build_companion_v415.py -- Audible Lava / DSO v4.15 companion PDF (light theme)
#   python build_companion_v415.py   ->  DSO_v4_15_RAVE_Lead_Voices_Companion.pdf

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

OUT = "DSO_v4_15_RAVE_Lead_Voices_Companion.pdf"
INK, DIM, RULE, HEAD_BG, ACCENT = (colors.HexColor(c) for c in
                                   ("#1d2230", "#5a6070", "#c9ced8", "#eef1f6", "#b4441c"))

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6,
                      leading=13.4, textColor=INK, alignment=TA_LEFT, spaceAfter=6)
SM = ParagraphStyle("sm", parent=BODY, fontSize=8.4, leading=11.2, spaceAfter=0)
SMB = ParagraphStyle("smb", parent=SM, fontName="Helvetica-Bold")
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=17, leading=21,
                    spaceAfter=4, textColor=INK)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=9.6, textColor=DIM, spaceAfter=14)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=11.6, leading=15,
                    spaceBefore=10, spaceAfter=5, textColor=ACCENT)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=9.6, textColor=INK,
                      backColor=HEAD_BG, borderPadding=6, leftIndent=4, rightIndent=4,
                      spaceBefore=4, spaceAfter=10)
PW = letter[0] - 1.6 * inch

S = []
P = Paragraph


def table(rows, widths=None, head=True):
    data = [[P(c, SMB if (head and r == 0) else SM) if isinstance(c, str) else c for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths or [PW / len(rows[0])] * len(rows[0]), repeatRows=1 if head else 0)
    style = [("BOX", (0, 0), (-1, -1), 0.5, RULE), ("INNERGRID", (0, 0), (-1, -1), 0.4, RULE),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
             ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        style.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 8)])


S.append(P("Audible Lava / DSO v4.15: RAVE lead voices", H1))
S.append(P("Dynamical Systems Orchestration (DSO) · companion to rave_lead.py, "
           "blob_synth_rave_lead.scd and the v4.15 wiring in audible_lava.py and controller.py · Nov 2026", SUB))

S.append(P("1. What this release does", H2))
S.append(P(
    "The v4.11 layer runs RAVE (Realtime Audio Variational autoEncoder, Caillon &amp; Esling at IRCAM, the Institut de Recherche et Coordination Acoustique/Musique) on the "
    "<b>whole</b> lava mix: every voice, hit, note and pad is summed on bus 0 and each active model encodes and "
    "decodes that sum. v4.15 adds a second, separate path. The few voices the score governor currently hears as "
    "predominant are isolated from the sum, and each goes through its <b>own</b> model instance (a "
    "<i>lead lane</i>). A model then sees one sustained voice, a single pitch line, which is what the "
    "instrumental models were trained on, instead of a chord of drones. The full-mix bank is unchanged and "
    "independent; both can run at once. The lanes are off by default."))
S.append(P(
    "Nothing in voice_manager, rave_layer, synth_palette or the score grammar changes. The voices keep their "
    "SynthDefs, node ids and Open Sound Control (OSC) traffic; the new module only moves their nodes in "
    "SuperCollider's (SC's) execution order and sets controls on its own nodes."))

S.append(P("2. Signal path", H2))
S.append(Preformatted(
"""[voices, hits, pads ... at the HEAD]                       -> bus 0
lane 0   \\raveLeadTapIn   940   bus 0 -> stash 80          (mix before the lane)
         [lead voice + its pad, moved here with /n_before]   -> bus 0
         \\raveLeadTapOut  941   lead = bus 0 - stash       (exactly those voices)
                                lead -> lead bus 82          (sanitised, send)
                                bus 0 = stash + lead * dry   (the voice's own level)
lane 1   942 / [voices] / 943   stash 84, lead bus 86        ... up to 4 lanes
\\raveSplit        910           the bank's copy of the mix (hears leads at their dry level)
\\raveXfer_<key>   920..938      the v4.11 bank, unchanged
\\raveXfer_<key>   860..899      one LEAD model per active lane: In.ar(lead bus) -> RAVE
\\lavaMaster       900           the space hears dry + bank + leads""", CODE))
S.append(P(
    "<b>Why a difference tap.</b> \\mpeVoiceRich has an <i>out</i> argument, but \\blobAngle(Rich) and the bass "
    "voice write bus 0 directly, and redirecting a voice's output makes it silent whenever the receiving node is "
    "missing (SC rebooted, file not evaluated, a failed /s_new). Within one block Out.ar accumulates on a bus, so "
    "bus 0 after the lane's voices minus bus 0 before them is exactly their contribution, for any SynthDef on "
    "either palette. The tap pair fails open: with no taps the node moves fail with a post-window line and every "
    "voice keeps sounding on bus 0 as before. The float error of the subtraction is below −140 dB of the mix."))
S.append(P(
    "The lead models reuse the \\raveXfer_&lt;key&gt; SynthDefs blob_synth_rave.scd already builds, with "
    "<i>inBus</i> set to the lane's lead bus, so no model code is new. They sit after the split, so the bank "
    "never re-encodes a lead's wet output (the same reason v4.11 rejected a series chain)."))

S.append(P("3. Who is a lead", H2))
S.append(P(
    "The governor already decides this continuously. ScoreState.role_weights[\"timespan\"] is a softmax, at "
    "temperature roles.temperature (0.6 by default), over each blob's smoothed time-span prominence p. That "
    "softmax is deliberately flat because it shares roles. For lanes it is re-tempered rather than re-derived:"))
S.append(Preformatted(
"""w_i  ~  exp(p_i / T_gov)                       (the governor's time-span role weight)
s_i  =  (w_i / w_max) ** (T_gov / T_lead)  =  exp((p_i - p_max) / T_lead)""", CODE))
S.append(P(
    "So the top blob has s = 1, and a blob 0.15 of prominence below it has s = e<super>−1</super> ≈ 0.37 at "
    "T_lead = 0.15. T_gov is read live from the governor's weights, so a retuned roles.temperature changes "
    "nothing here. If the time-span role is empty (first frames) ScoreState.prominence is used with the same "
    "mapping; with the governor off, each tracked blob's persistence, smoothed the way the governor smooths role "
    "scores and normalised by the largest."))
S.append(table([
    ["Constant", "Default", "Meaning"],
    ["ENTER", "0.35", "lead weight at which a live voice takes a free lane (prominence within ~0.16 of the top)"],
    ["LEAVE", "0.12", "below this the lane is given up (prominence ~0.32 below the top); the gap is the hysteresis"],
    ["LEAD_TEMPERATURE", "0.15", "temperature of the lane competition"],
    ["SETTLE_S", "0.4 s", "an evicted lane is transparent this long before its nodes move back to the head"],
    ["DRAIN_MAX_S", "4.0 s", "a voice that died, was zombified or merged away frees its lane by then at the latest"],
    ["DRY_HOLD_S", "0.8 s", "a dry decrease in the tap waits this long, the model's latency (section 5)"],
], [1.6 * inch, 0.6 * inch, PW - 2.2 * inch]))
S.append(P(
    "Eligible voices are bound and sounding (BLOB_ONLY or HYBRID with a node) and not fading after a merge. "
    "Lanes are sticky: a voice keeps its lane until its weight falls below LEAVE, and when there are more "
    "predominant voices than lanes the extra ones wait. In a lane the voice's dry level is 1 − mix·s and its "
    "model's level mix·s, so it crossfades into and out of its own model as its weight rises and falls. The "
    "handover is the governor's softmax, not a timer. When a palette switch or a bass-stutter swap replaces a "
    "lane voice's node, the new node follows into the lane and the old one finishes its release there."))
S.append(P(
    "In a two-minute simulation with four blobs whose prominence drifts and crosses on the lamp's timescale, "
    "the lanes changed hands 8 times, each at a threshold, with no flip-flopping."))

S.append(P("4. Controls", H2))
S.append(table([
    ["Where", "Key / flag", "Effect"],
    ["RAVE tab", "SHIFT + model key", "lead model (every lane uses the same model); the bank's listing marks it '&lt; lead'"],
    ["RAVE tab", "V", "lead lanes on / off"],
    ["RAVE tab", "[ / ]", "lead mix −/+ 0.05"],
    ["RAVE tab", ", / .", "lanes −/+ 1 (1 to 4): how many model instances run"],
    ["RAVE tab", "left / right", "the bank's input gain, which also drives the lead models"],
    ["video window", "l", "lead lanes on / off"],
    ["command line", "--lead-on / --no-lead", "start with the lanes on / leave the taps out entirely"],
    ["audible_lava.py", "LEAD_LANES, LEAD_MODEL, LEAD_MIX", "2, solord (top of the v4.14 ranking), 0.7"],
], [1.05 * inch, 1.75 * inch, PW - 2.8 * inch]))
S.append(P(
    "Plain model keys still toggle the bank, and none of the new keys is a model key. The tab shows a status "
    "line in place of the blank after the model list (lanes as S03#12 0.92, a trailing ~ while one drains) and "
    "one key hint; it still fits the default 880 × 440 window in two columns, TAB line included. Each lane "
    "change prints a line in the console (~ lead L0 &lt;- S03 #12 ...)."))

S.append(P("5. Files, load order, node and bus map", H2))
S.append(table([
    ["File", "Status", "What"],
    ["rave_lead.py", "new", "lanes, lead weights, node moves, crossfade levels, tab decoration, heads-up display (HUD) line"],
    ["blob_synth_rave_lead.scd", "new", "\\raveLeadTapIn, \\raveLeadTapOut (stock unit generators only)"],
    ["test_rave_lead.py", "new", "24 tests, with a stand-in scsynth that keeps node order and runs the tap arithmetic"],
    ["controller.py", "edited", "RAVE_LEAD_* events, rave_lead_event_for (pure key mapping), the RAVE-tab branch"],
    ["audible_lava.py", "edited", "install after the bank, per-frame update, dispatch, 'l', HUD, shutdown order"],
    ["rave_layer.py, *.scd", "unchanged", "the lead models are the bank's \\raveXfer_&lt;key&gt; SynthDefs"],
], [1.6 * inch, 0.7 * inch, PW - 2.3 * inch]))
S.append(KeepTogether(Preformatted(
"""SC load order:  blob_synth.scd -> blob_synth_hits.scd -> melody_hit.scd -> blob_synth_rich.scd
                -> blob_synth_rave.scd -> blob_synth_rave_lead.scd

nodes   taps 940..947 (lane k: 940+2k in, 941+2k out)     lead models 860..899 (rotating ids)
        master 900, pre-sound 901-903, split 910, bank 920..938, bench 950+, voices 1000+
buses   lane k: stash 80+4k, lead 82+4k (stereo each), 80..95; the bank uses 64/65""", CODE)))
S.append(P(
    "Shutdown: the lead models are gated with the bank's (1 s fade, self-free) and the lanes go transparent; "
    "after the 3.5 s wait the taps are freed in one /n_free with every tap-out before every tap-in, then the "
    "split. A tap-out must never run without its tap-in: it would read an empty stash and treat the whole mix "
    "as lead."))

S.append(P("6. Risks and tradeoffs", H2))
S.append(table([
    ["Risk", "Assessment / mitigation"],
    ["Central processing unit (CPU) load",
     "Each active lane runs one model instance (one inference thread) whether or not a voice is in it, so a "
     "lead sounds the moment it arrives instead of after the 1.3–2.9 s model load. Two lanes cost what two "
     "bank models cost. On the Intel Mac, choppy output is inference underrun as before: keep the bank small "
     "while lanes run, or drop to one lane with ','. An empty lane cannot be made free of cost without "
     "re-introducing the load gap."],
    ["Latency and the dry hold",
     "The wet trails the dry by the model latency: ~raveBufferSize/48 k (0.17 s at 8192) plus RAVE's "
     "cached-convolution delay (~0.65 s, non-causal v2). The tap holds a dry decrease back by DRY_HOLD_S = 0.8 s "
     "and passes an increase at once, so entry and exit do not dip. It is one estimate for all models; if a "
     "model's latency differs much, entry shows a short dip or a short doubling. Retune DRY_HOLD_S if you change "
     "~raveBufferSize."],
    ["Entry step",
     "A voice enters at weight ≥ 0.35, so its dry target drops by up to mix × 0.35 (about 2.4 dB at mix 0.7) "
     "at once, smoothed by the 0.3 s lag and the hold. Lowering ENTER softens this but admits weaker voices."],
    ["Pad included",
     "The voice's \\blobAngle pad (1.5 × pitch, 0.3 × amplitude) moves with it, so the blob's balance is kept, "
     "but the model hears a fifth-above doubling. include_pad=False sends the main voice alone."],
    ["SC reboot",
     "As with the bank: scsynth loses the taps and the lead models, so restart Python after any SC reboot. "
     "Without taps nothing breaks; the voices just stay on bus 0."],
    ["Sample rate",
     "Unchanged from v4.11: mrp and vctk (and possibly some of the IRCAM ACIDS team's models; ACIDS = Artificial Creative Intelligence and Data Science) are 44.1 kHz models run at 48 kHz; "
     "the tab still flags them."],
], [1.45 * inch, PW - 1.45 * inch]))

S.append(P("7. Tests", H2))
S.append(P(
    "test_rave_lead.py (no SC, camera or pygame) covers: the bus and node map against every other range; tap "
    "placement before the split in lane order and transparency; the re-tempering identity for T_gov 0.6 and 0.65 "
    "and the fallbacks; that only the predominant voice and its pad land between its taps and that the server "
    "stand-in isolates exactly that signal on the lead bus; close competitors taking a lane each; hysteresis and "
    "the settled eviction; waiting when lanes are full; live lane count and on/off; a respawned node following "
    "its voice; draining and timeouts; eligibility; model switches with fresh node ids; pan and input gain; "
    "controller events and key mapping (including SHIFT through a stand-in pygame); the panel fitting 880 × 440; "
    "shutdown ordering; the SynthDef argument contract parsed from the .scd; and the main-loop wiring read from "
    "audible_lava.py. test_rave_layer.py (18 tests) passes unchanged against the edited controller.py."))

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                        title="DSO v4.15 RAVE lead voices", author="Audible Lava / DSO")
doc.build(S)
print("wrote", OUT)
