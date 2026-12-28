#!/usr/bin/env python3
# build_companion_v416.py -- Audible Lava / DSO v4.16 companion PDF (light theme)
#   python build_companion_v416.py   ->  DSO_v4_16_Score_Grammar_Fixes_Companion.pdf

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

OUT = "DSO_v4_16_Score_Grammar_Fixes_Companion.pdf"
INK, DIM, RULE, HEAD_BG, ACCENT = (colors.HexColor(c) for c in
                                   ("#1d2230", "#5a6070", "#c9ced8", "#eef1f6", "#b4441c"))

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6,
                      leading=13.4, textColor=INK, alignment=TA_LEFT, spaceAfter=6)
SM = ParagraphStyle("sm", parent=BODY, fontSize=8.4, leading=11.2, spaceAfter=0)
SMB = ParagraphStyle("smb", parent=SM, fontName="Helvetica-Bold")
CAP = ParagraphStyle("cap", parent=SM, textColor=DIM, spaceAfter=10)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=17, leading=21,
                    spaceAfter=4, textColor=INK)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=9.6, textColor=DIM, spaceAfter=14)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=11.6, leading=15,
                    spaceBefore=10, spaceAfter=5, textColor=ACCENT, keepWithNext=1)
H3 = ParagraphStyle("h3", parent=BODY, fontName="Helvetica-Bold", fontSize=9.8, leading=13,
                    spaceBefore=6, spaceAfter=3, textColor=INK, keepWithNext=1)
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


def code(txt):
    return KeepTogether(Preformatted(txt, CODE))


S.append(P("Audible Lava / DSO v4.16: score-grammar fixes", H1))
S.append(P("Dynamical Systems Orchestration (DSO) · companion to hazard_grouping.py, score_governor.py, "
           "schema_lexicon.py, controller.py and rave_lead.py · Nov 2026", SUB))

# 1 ───────────────────────────────────────────────────────────────────────────
S.append(P("1. What this release fixes", H2))
S.append(P(
    "Three reported problems, and one request: (a) phrase boundaries could stop for the rest of a run; "
    "(b) the schema choice was biased by the conditional entropy in bits where a 0–1 ambiguity was expected; "
    "(c) roles.init, meter.temperature, content_fit and the density ceiling did nothing, and the roles only "
    "affected which tempo the meter picked. The request was to wire the grouping and prolongation roles too, "
    "and to look into what roles.temperature and roles.init should do. Every change can be switched back."))
S.append(table([
    ["Problem", "Fix", "To get the v4.15 behaviour back"],
    ["Grouping beam freezes", "Age-banded pruning; a boundary the decoder moves is a re-placement, not a "
     "new boundary; one vectorised hazard call per frame", "\"age_bands\": 0 under grouping"],
    ["Schema bias given bits", "Schema step after tension and ambiguity, both 0–1 and from this frame; "
     "the lexicon clamps its inputs", "(none: the old input was a bug)"],
    ["meter.temperature inert", "Meter confidence (from its posterior) scales the elastic pull",
     "meter.confidence_pull = 0"],
    ["content_fit inert", "Reads the pitch classes the voices sounded, weighted by harmony role",
     "harmony.rules.content_fit = 0"],
    ["Density ceiling unused", "Caps expected ornamental hits per bar", "patterns.density_cap = 0"],
    ["roles.init unused", "Newcomer share per role, ramping to 1 over roles.init_secs",
     "leave roles.init at 1.0 (the default)"],
    ["Roles govern only tempo", "Grouping role weights lifecycle cues; prolongation role nudges tension; "
     "harmony role weights content_fit; per-role temperature", "roles.govern = 0"],
], [1.45 * inch, 3.15 * inch, PW - 4.6 * inch]))

# 2 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("2. Phrase boundaries could stop for good", H2))
S.append(P("2.1 Why the beam froze", H3))
S.append(P(
    "Grouping is decoded as a hidden semi-Markov model (HSMM): each hypothesis in the beam says \"the last "
    "boundary was at t0\" and carries the log-probability of its whole segmentation. Every frame each "
    "hypothesis continues (paying ln(1 − p)) or spawns a \"boundary now\" child (paying ln p), where p combines "
    "the Gamma hazard with the evidence likelihood ratio (LR). At neutral evidence p is about 0.02 per frame "
    "even at the hazard cap (15 frames per second), so a child starts about 4 nats behind its parent."))
S.append(P(
    "Pruning kept the 6 best paths. A burst of evidence plants several sibling hypotheses a quarter-second "
    "apart; they age together and fill the beam within a nat or so of each other. Once they are all overdue "
    "they sit at the hazard cap, pay exactly the same continue cost every frame, and their gaps never change. "
    "A new child, 4 nats down (about 1.3 nats down even at the largest LR), never ranks above the 6th, so it "
    "is pruned on every frame. No new boundary can be decoded again: the beam is frozen."))
S.append(P("2.2 The fix", H3))
S.append(P(
    "<b>Age-banded pruning.</b> Exact semi-Markov decoding keeps the best path for every possible boundary "
    "time, so a young hypothesis always survives long enough to overtake an overdue one (a young segment pays "
    "almost nothing to continue; an overdue one pays the capped hazard every frame). The beam now keeps the "
    "6 best paths <i>and</i> the best hypothesis in each age band: 0–0.5, 0.5–1, 1–2, 2–4, 4–8, 8–16, 16–32, "
    "32–64 s and 64 s or older. That is at most 15 hypotheses, still one per 250 ms of boundary time, still "
    "sorted by score with the best at 0. It needs no new tuning value; beam_size keeps its meaning."))
S.append(P(
    "<b>A moved boundary is a re-placement.</b> Unfreezing the decoder exposed a second fault that a wide beam "
    "has too. The decoder often decides that the boundary it committed actually fell later, and its best path "
    "drops the old boundary for the new one. v4.15 fired that as another boundary unless the two were under "
    "1 s apart. Measured on the same activity: under steady churn (1 s of strong evidence every 3 s) 178 of "
    "179 commits were such moves, sliding one boundary along burst by burst; on the autoregressive runs below, "
    "about half. Now a commit fires only if the best path still runs through the previously committed "
    "boundary, or if the boundary has moved at least the phrase floor (phrase_floor_secs, 8 s) from where it "
    "fired; otherwise its time is updated and nothing fires (counted in n_replacements)."))
S.append(P(
    "<b>Vectorised hazard.</b> The hazard for the whole beam is one call (scipy.special, the functions "
    "scipy.stats.gamma uses internally) instead of two scipy.stats calls per hypothesis. The values are "
    "identical to the old ones (checked to 1e-9 relative)."))
S.append(P("2.3 Results", H3))
S.append(P(
    "The same test as the report: made-up activity where the grouping rule sum is a first-order "
    "autoregressive process, AR(1), with correlation 0.9 per frame and unit variance, optionally with a 1 s "
    "burst at random intervals (mean 40 s); prior phrase 25 s or 9 s; four 15-minute runs per setting, "
    "16 runs per configuration. A run counts as frozen when its last boundary is 150 s or more before the end."))
S.append(Image("fig_v416_gaps.png", width=PW, height=PW * 2.9 / 6.6))
S.append(P("Each dot is one run. Circles: prior phrase 25 s; squares: 9 s.", CAP))
S.append(table([
    ["Configuration", "Frozen runs", "Longest gap", "Boundaries / min", "Phrases under 4 s",
     "CPU per frame"],
    ["v4.15, beam 6", "10 of 16 (one stopped at 10 s)", "890 s", "2.0", "11 %", "0.72 ms"],
    ["v4.15, beam 24 (the workaround)", "0 of 16", "55 s", "6.0", "22 %", "2.46 ms"],
    ["v4.16, beam 6 + age bands", "0 of 16", "50 s", "4.4", "6 %", "0.12 ms"],
], [1.75 * inch, 1.35 * inch, 0.75 * inch, 0.95 * inch, 0.9 * inch, PW - 5.7 * inch]))
S.append(P(
    "CPU is central processing unit time for the grouping update alone, on this test machine. Per prior: "
    "v4.16 gives 3.3 boundaries per minute at prior 25 s (learned mean about 20 s) and 5.4 at 9 s; the "
    "workaround gave 3.8 and 8.2, with 30 % of phrases under 4 s at 9 s. The v4.15 beam-6 rate looks lower "
    "only because frozen runs contribute nothing."))
S.append(table([
    ["Steady churn, 10 min (test hg_07c)", "Boundaries / min", "Phrases under 4 s", "Shortest phrase"],
    ["v4.15, beam 6", "6.2", "29 %", "2.5 s"],
    ["v4.15, beam 24", "17.9", "97 %", "3.0 s"],
    ["v4.16", "6.1", "0 %", "9.0 s"],
], [2.6 * inch, 1.3 * inch, 1.3 * inch, PW - 5.2 * inch]))
S.append(P(
    "So the beam-24 workaround un-freezes the decoder but, under steady churn, fires a boundary every 3 s "
    "(the existing churn test fails with it). That is the re-placement fault, not the beam width."))
S.append(P("2.4 What to do with governor_weights.json", H3))
S.append(P(
    "Remove \"beam_size\": 24 if you added it: 6 is enough now, and 24 would mean up to 33 hypotheses. "
    "Boundaries come somewhat more often than v4.15 at the same prior, because v4.15's average included long "
    "frozen stretches. If phrases feel too short, raise prior_phrase_secs: in the same test 35 s gave 2.7 per "
    "minute (learned mean 26 s) and 45 s gave 2.3 (33 s), with no frozen runs. If you already raised it after "
    "the workaround, keep that value. \"age_bands\": 0 restores the old pruning for comparison; it is not a "
    "default key, so existing files are untouched and _version stays 3."))

# 3 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("3. The schema bias", H2))
S.append(P(
    "On a boundary the governor reweights the schema succession table and draws the next schema. It passed "
    "summary.cond_entropy, the conditional entropy in bits, where bias_from_state expects the 0–1 ambiguity, "
    "and it passed last frame's tension because the call sat in the grouping section, before tension was "
    "computed. The \"sparse\" factor is 1.4 − ambiguity, so above 1.4 bits it went negative: \"plateau\" got "
    "a negative probability and could never be drawn, and next() could fall through the row. Below 1.4 bits "
    "the bias was still on the wrong scale, leaning toward the dense schemas (in a synthetic run the "
    "entropy's median was 0.6 bits against an ambiguity of 0.12)."))
S.append(table([
    ["Input given as ambiguity", "v4.15: P(plateau after prinner)", "picked in 3000 draws", "v4.16"],
    ["0.5", "+0.061", "164", "+0.061, 164"],
    ["1.4", "0.000", "0", "+0.026, 71 (clamped to 1)"],
    ["3.0 (bits)", "−0.099", "0", "+0.026, 71"],
], [1.6 * inch, 1.8 * inch, 1.2 * inch, PW - 4.6 * inch]))
S.append(P(
    "The schema step now runs after the prolongation section with s.tension and s.ambiguity from the same "
    "frame. schema_lexicon.bias_from_state clamps both to 0–1 and bias() never applies a negative factor, "
    "so the lexicon is safe whatever it is given."))

# 4 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("4. Settings that did nothing", H2))
S.append(P("4.1 meter.temperature", H3))
S.append(P(
    "The meter beam's temperature only shaped its posterior, softmax(V / T), and nothing read the meter "
    "posterior. Now its confidence, (p_committed − 1/n) / (1 − 1/n), from 0 for a uniform posterior to 1 "
    "when all mass is on the committed candidate, loosens the clock's elastic pull:"))
S.append(code("elastic = (0.15 + 0.85 * kuramoto) * (1 - confidence_pull * (1 - confidence))\n"
              "confidence_pull = 0.5 by default; 0 gives the v4.15 pull"))
S.append(table([
    ["meter.temperature", "0.2", "1.0 (default)", "5.0"],
    ["mean confidence", "0.99", "0.77", "0.15"],
    ["mean elastic pull", "0.47", "0.42", "0.27"],
    ["with confidence_pull = 0", "0.47", "0.47", "0.47"],
], [1.9 * inch] + [(PW - 1.9 * inch) / 3] * 3))
S.append(P(
    "A meter that is unsure of itself pulls onsets toward its grid less, which is Hasty's point that a weak "
    "projection binds less. At the default temperature this lowers the pull by about a tenth. ScoreState "
    "carries meter_confidence; the runtime JSON (JavaScript Object Notation) file shows it."))
S.append(P("4.2 content_fit", H3))
S.append(P(
    "The harmony rule read sounding_pcs, which only set_sounding_pcs() fills and nothing called, so it "
    "returned 0.6 for every candidate. It now reads the pitch classes the voices sounded last frame "
    "(score_freq_hz, which voice_manager stamps on each blob), each weighted by that blob's harmony-role "
    "share. A triad containing what is sounding scores higher, so the walk prefers fields the texture "
    "already supports; parsimony and the step gate still dominate (weights 2.0 against 1.0). If "
    "set_sounding_pcs() is called and no blob carries a pitch, its list is used as before."))
S.append(P("4.3 The density ceiling", H3))
S.append(P(
    "density_ceiling = 4 + 8·(1 − ambiguity) + 4·tension, clipped to 2–16, was computed and never used; the "
    "v4.10 companion's statement that it limits hits was wrong until now. tick_patterns now estimates the "
    "ornamental layer's expected hits per bar (k·beats/n per blob, thinned by degrade, doubled by ply and "
    "fast) and, when the sum exceeds the ceiling, adds the same extra degrade q = 1 − ceiling / expected to "
    "every blob's pattern. With the ceiling forced to 3 and 12 blobs expecting 7.9 hits per bar, 2.2 per bar "
    "sounded (7.3 with the cap off). The cap holds on average, not bar by bar, and applies to the ornamental "
    "layer only: the paired articulated voices are the heads' own notes and are not thinned. It engages "
    "only in dense scenes (in the synthetic test scenes the layer was over the ceiling on few frames, with an average extra degrade under 0.02)."))
S.append(P("4.4 roles.init", H3))
S.append(P(
    "roles.init.&lt;role&gt; (default 1.0 for all five) was never read. It is now the share of its own score "
    "a newly seen contributor carries in that role, rising linearly to its full score over roles.init_secs "
    "(3 s). At 1.0 nothing changes. Section 6 shows where it matters."))

# 5 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("5. What each role now governs", H2))
S.append(table([
    ["Role", "A contributor scores high when", "Used for (v4.15)", "Added in v4.16"],
    ["grouping", "it is near the merge-tree root", "nothing", "weight of the lifecycle cue: an event "
     "(death, merge, split) from that blob counts N·w, capped at 1"],
    ["meter", "its motion is periodic", "period support: strength × (0.5 + w)", "unchanged"],
    ["timespan", "it is prominent", "score_role_weight routing source; the v4.15 lead lanes", "unchanged"],
    ["prolongation", "its motion is erratic", "nothing", "a tension term: role-weighted erraticness, "
     "z-scored against its own running mean"],
    ["harmony", "it moves slowly", "nothing", "weight of its pitch in content_fit"],
], [0.85 * inch, 1.55 * inch, 1.75 * inch, PW - 4.15 * inch]))
S.append(P(
    "N is the number of contributors in the role, so N·w is 1 for an average share. With no merge tree every "
    "blob scores the same in the grouping role, N·w = 1, and the cues behave exactly as before. The tension "
    "term is baseline-neutral: its long-run mean is near 0, so it moves tension up when the governing "
    "contributors are more erratic than usual and down when more regular, without shifting the average "
    "(weight prolongation.rules.erratic 0.8 against 3.6 for the other four; in a test the mean tension moved "
    "by less than 0.03). roles.govern (0–1, default 1) scales all three additions; 0 gives v4.15."))

# 6 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("6. roles.temperature and roles.init: what they do", H2))
S.append(P(
    "Role weights are a softmax, at temperature T, over each contributor's smoothed score (0–1 for blobs, "
    "0–0.5 for the system signals at virtual_signal_bias 0.5). A score gap of d gives a weight ratio of "
    "exp(d / T): at most 5.3 at the default 0.6, about 800 at 0.15, 1.5 at 2.4. A synthetic scene with "
    "6 blobs, a stand-in merge tree (blob i at depth i) and four system signals gave:"))
S.append(table([
    ["roles.temperature", "0.15", "0.3", "0.6", "1.2", "2.4"],
    ["timespan: effective contributors (of 6)", "1.8", "2.7", "4.3", "5.4", "5.9"],
    ["grouping: effective contributors (of 7)", "1.8", "3.5", "5.5", "6.6", "6.9"],
    ["meter: effective contributors (of 10)", "6.2", "7.4", "8.8", "9.6", "9.9"],
    ["meter period multiplier, min–max", "0.50–0.70", "0.51–0.67", "0.53–0.64", "0.56–0.62", "0.58–0.61"],
    ["lifecycle cue by depth 0…5", "1, 1, .35, .09, .02, .01", "1, 1, .84, .43, .22, .11",
     "1, 1, 1, .74, .53, .38", "1, 1, 1, .89, .75, .64", "1, 1, 1, .95, .87, .80"],
    ["harmony pitch weight, max / min", "62", "7.1", "2.6", "1.6", "1.3"],
], [1.95 * inch] + [(PW - 1.95 * inch) / 5] * 5))
S.append(P(
    "Effective contributors is 1 / (sum of w<super>2</super>), the number of equal shares the weights amount to. What this shows:"))
S.append(table([
    ["Finding", "Consequence"],
    ["The meter role hardly concentrates at any temperature: meter scores (periodicity strength) are similar "
     "across contributors, and the multiplier is 0.5 + w.", "roles.temperature is a weak tempo lever. The "
     "meter switched 9–10 times in 75 s at every temperature and the period spread did not change."],
    ["timespan, grouping and harmony respond strongly.", "T now matters through score_role_weight routing, "
     "the lifecycle cues and content_fit."],
    ["The v4.15 lead lanes undo the governor's temperature and re-apply their own (0.15).", "Lead selection "
     "does not depend on roles.temperature; it now reads the time-span temperature per role."],
    ["The prolongation term is z-scored.", "T changes which contributors set the term, not its size."],
], [3.1 * inch, PW - 3.1 * inch]))
S.append(P(
    "<b>Per-role temperature.</b> roles.temperatures.&lt;role&gt; in governor_weights.json overrides "
    "roles.temperature for one role (ScoreGovernor.role_temperature). For example "
    "\"temperatures\": {\"grouping\": 0.3} makes only events from blobs near the root count fully, while the "
    "other roles keep 0.6. The EDIT handler also accepts gov.roles.temperatures.&lt;role&gt; (bounded like "
    "the temperature; reset returns it to the global value), though it is not in the keyboard cycle."))
S.append(P(
    "<b>roles.init.</b> A newcomer's share at 0.5, 1.5, 3 and 6 s after it appears, for a slow blob that "
    "appears at the tree root next to three established ones:"))
S.append(table([
    ["Role", "init 1.0 (default)", "init 0.3"],
    ["grouping", "0.36, 0.36, 0.36, 0.36", "0.16, 0.21, 0.32, 0.36"],
    ["harmony", "0.37, 0.29, 0.30, 0.31", "0.18, 0.17, 0.27, 0.31"],
    ["prolongation", "0.23, 0.16, 0.18, 0.12", "0.14, 0.14, 0.17, 0.12"],
    ["timespan", "0.01, 0.03, 0.10, 0.16", "0.00, 0.01, 0.06, 0.16"],
    ["meter", "0.05, 0.06, 0.11, 0.16", "0.05, 0.06, 0.10, 0.16"],
], [1.3 * inch, (PW - 1.3 * inch) / 2, (PW - 1.3 * inch) / 2]))
S.append(P(
    "Grouping, harmony and prolongation scores are instantaneous (tree position, speed, and a 0.5 default "
    "erraticness until 12 samples exist), so a blob takes those roles the frame it is born. Time-span and "
    "meter scores need history, so a newcomer already starts low there and init changes little. "
    "<b>Recommendation:</b> roles.init.grouping and roles.init.harmony at 0.3–0.5 if newborn blobs (often "
    "detection flicker) should not grab those roles at once; leave timespan and meter at 1.0. The defaults "
    "stay 1.0 so nothing changes until you choose."))

# 7 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("7. Corrections to earlier companions", H2))
S.append(table([
    ["Earlier statement", "Status in v4.16"],
    ["v4.10: the density ceiling limits hits", "True now, on average, for the ornamental layer; it was not "
     "true before."],
    ["meter.temperature tunes the meter", "It shaped an unused posterior; now it scales the elastic pull."],
    ["roles.init sets initial role weights", "Unread before; now the newcomer ramp of section 4.4."],
    ["content_fit fits harmony to the sounding texture", "Constant before; live now."],
    ["All blobs govern", "Only through the meter (and the score_role_weight routing source); now through "
     "four roles plus routing."],
    ["The workaround: \"beam_size\": 24", "Stops the freeze but fires re-placed boundaries again and again "
     "under churn; superseded by age bands."],
], [2.4 * inch, PW - 2.4 * inch]))

# 8 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("8. Files, settings and tests", H2))
S.append(table([
    ["File", "Change"],
    ["hazard_grouping.py", "age bands, _prune, path re-placement (last_fired_t, n_replacements), "
     "hazard_rates / hazards; state() adds n_hyp, age_bands, n_replacements"],
    ["score_governor.py", "schema step moved; meter_confidence and elastic; sounding_pc_weights and "
     "content_fit; density cap in tick_patterns (_pattern_parts, expected_hits_per_bar); role_temperature, "
     "roles.init ramp, lifecycle_cue, erratic tension term, roles_govern; defaults, bounds, runtime JSON"],
    ["schema_lexicon.py", "bias_from_state clamps; bias() never negative"],
    ["controller.py", "six new g-family parameters with steps and one-line docs"],
    ["rave_lead.py", "_gov_temperature reads the time-span role temperature"],
    ["test_v416_fixes.py", "18 new tests (below)"],
], [1.35 * inch, PW - 1.35 * inch]))
S.append(code(
"""New defaults (code fallbacks; your governor_weights.json keeps its values, _version stays 3)
  roles.init_secs 3.0   roles.govern 1.0   meter.confidence_pull 0.5
  prolongation.rules.erratic 0.8   patterns.density_cap 1.0
Optional, not default keys:  grouping.age_bands (1)   roles.temperatures.<role>
EDIT surface (g family):  gov.roles.govern  gov.roles.init_secs  gov.meter.temperature
  gov.meter.confidence_pull  gov.prolongation.rules.erratic  gov.patterns.density_cap
Runtime JSON adds:  role_temperatures roles_govern meter_confidence erratic_dev
  lifecycle_cue density{expected, ceiling, extra_degrade}  grouping.n_replacements"""))
S.append(P(
    "<b>Tests</b> (no SuperCollider, camera or pygame). test_v416_fixes.py: the vectorised hazard against "
    "scipy.stats; age-band composition every frame; the freeze reproduced with age bands off and absent with "
    "them on (seeds that froze v4.15); prior-25 runs with bursts never stalling; re-placements under churn; "
    "the weights-file switch; schema clamping and the governor's inputs on forced boundaries; meter "
    "temperature moving the pull, and confidence_pull 0 restoring it; content_fit's weighted form and the "
    "governor feeding role-weighted pitch classes; expected hits per bar against counted pattern hits; the "
    "density cap; per-role temperature (including the lead lanes); the init ramp; lifecycle-cue weighting; "
    "the baseline-neutral tension term; the EDIT surface. Existing suites: test_hazard_grouping.py 32 of 32 "
    "(about 3× faster), test_score_grammar.py 20 of 21, test_paired_voice.py 12 of 13, test_rave_lead.py "
    "24 of 24. The two misses import routing, lamp_profile and voice_manager, which were not in this "
    "workspace; they fail identically on the unmodified files."))

# 9 ───────────────────────────────────────────────────────────────────────────
S.append(CondPageBreak(1.6 * inch)); S.append(P("9. Risks and tradeoffs", H2))
S.append(table([
    ["Risk", "Assessment"],
    ["More boundaries at the same prior", "3.3 per minute at 25 s against v4.15's frozen-diluted 2.0. Raise "
     "prior_phrase_secs (section 2.4). Re-placements are counted in the runtime JSON if you want to see how "
     "often the decoder changes its mind."],
    ["A boundary that moves less than the floor never fires twice", "Intended. A genuinely new phrase "
     "shorter than the phrase floor after a moved boundary is absorbed; ordinary new boundaries on the same "
     "path are unaffected (only the 1 s revision window applies to them)."],
    ["Elastic pull lower at the default", "About 10 % at meter.temperature 1.0; set confidence_pull 0 for "
     "the old pull, or lower meter.temperature."],
    ["content_fit favours the sounding field", "Its weight (1.0) is half of parsimony's or the step gate's; "
     "set harmony.rules.content_fit to 0 if the harmony walks less than you like."],
    ["Synthetic evidence", "The freeze, churn and role figures come from made-up activity and synthetic blobs, "
     "not your lamp. The mechanisms are general; the exact rates on a lamp will differ."],
], [1.9 * inch, PW - 1.9 * inch]))

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                        title="DSO v4.16 score-grammar fixes", author="Audible Lava / DSO")
doc.build(S)
print("wrote", OUT)
