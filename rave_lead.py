# rave_lead.py -- Audible Lava / DSO v4.15 "RAVE lead voices"
#
# Additive module. The v4.11 RAVE bank (rave_layer.py) re-synthesises the
# whole lava mix: every voice, hit, note and pad is summed on bus 0 first and
# each active model encodes / decodes that sum. This module adds a second,
# separate path: the few voices the score governor currently hears as
# PREDOMINANT are taken out of the sum and each is sent through its OWN
# instance of a RAVE (Realtime Audio Variational autoEncoder) model, so a
# model sees one sustained voice -- a single pitch line, which is what the
# instrumental models were trained on -- instead of a chord of drones.
#
# Nothing in voice_manager / rave_layer / synth_palette changes. The voices
# keep their SynthDefs, node ids and OSC; this module only MOVES their nodes
# in scsynth's execution order and sets controls on its own nodes.
#
# ── SIGNAL PATH (order of nodes in group 0 = execution order) ──────────────
#
#   [voices, hits, pads ... at the HEAD]                      -> bus 0
#   lane 0:  \raveLeadTapIn   940   copy bus 0 -> stash 80
#            [lead voice nodes of lane 0, moved here]          -> bus 0
#            \raveLeadTapOut  941   lead = bus 0 - stash  (= exactly those voices)
#                                   send lead -> lead bus 82
#                                   bus 0 = stash + lead * dry
#   lane 1:  942 / [voices] / 943   stash 84, lead bus 86      (... up to 4 lanes)
#   \raveSplit        910           the v4.11 bank's copy (hears the lead
#                                   voices at their lane dry level)
#   \raveXfer_<key>   920..         the v4.11 bank, unchanged
#   \raveXfer_<key>   860..899      one LEAD model instance per active lane,
#                                   In.ar(lead bus) -> RAVE -> Out.ar(0)
#   \lavaMaster       900           the space hears dry + bank + leads
#
# The lead models reuse the \raveXfer_<key> SynthDefs blob_synth_rave.scd
# already builds (inBus = the lane's lead bus), so no model code is new. The
# two tap SynthDefs live in blob_synth_rave_lead.scd and need nothing but
# stock UGens.
#
# WHY A DIFFERENCE TAP, NOT AN `out` ARGUMENT
#   \mpeVoiceRich has an `out` argument, but \blobAngle(Rich) and the bass
#   voice write bus 0 directly, and redirecting a voice's output makes it
#   SILENT if the lane node is missing (SC rebooted, .scd not evaluated, a
#   failed /s_new). The tap pair isolates whatever runs between them by
#   subtraction, works for every SynthDef on either palette, and fails open:
#   with no taps the moves fail with a post-window line and every voice keeps
#   sounding on bus 0 exactly as before. Float error of the subtraction is
#   below -140 dB relative to the mix.
#
# ── WHO IS A LEAD (the "observed as predominant" few) ──────────────────────
#   The governor already decides this, continuously: ScoreState.role_weights
#   ["timespan"] is a softmax (temperature roles.temperature, 0.6 default)
#   over each blob's smoothed time-span prominence. That softmax is flat by
#   design (it shares roles). For lanes it is re-tempered, not re-derived:
#       s_i = (w_i / w_max) ** (T_gov / T_lead) = exp((p_i - p_max) / T_lead)
#   so the top blob has s = 1 and a blob 0.15 of prominence below it has
#   s = e^-1 at the default T_lead = 0.15. Fallbacks, in order: ScoreState
#   .prominence (same mapping), then -- governor off -- each tracked blob's
#   smoothed topological persistence, normalised by the largest.
#
#   Lanes are sticky. A bound, live voice (BLOB_ONLY or HYBRID, not fading
#   out after a merge) takes a free lane when s >= ENTER (0.35); it keeps the
#   lane until s < LEAVE (0.12). While in a lane its dry level is 1 - mix*s
#   and its model's wet level mix*s, so the voice crossfades into and out of
#   its own model as its prominence weight rises and falls -- the handover
#   is the governor's softmax, not a timer. The tap holds a dry DECREASE back
#   by the model's latency (DRY_HOLD_S, 0.8 s) and lets an increase through
#   at once, so the voice never dips while its model's output is still on
#   the way (on entry) or already cut (on exit). Eviction first makes the lane
#   transparent (dry -> 1, wet -> 0 through the SC-side 0.3 s lags) and moves
#   the nodes back to the head SETTLE_S (0.4 s) later, so leaving a lane
#   never steps the level. A voice that dies, is zombified or merges away
#   drains on its decaying weight (or after DRAIN_MAX_S) before its lane
#   frees. More predominant voices than lanes: the extra ones wait.
#
# ── COST AND LATENCY ────────────────────────────────────────────────────────
#   Each ACTIVE lane runs one model instance (one nn.ar inference thread)
#   whether or not a voice is in it, so a lead is heard the moment it
#   arrives instead of after the 1.3-2.9 s model load. Two lanes cost what
#   two bank models cost; on the Intel Mac keep the bank small while lanes
#   run, or drop to one lane with ',' in the RAVE tab. Latency is the bank's
#   (~0.7 s for non-causal v2 models plus ~raveBufferSize).
#
# ── CONTROLS (RAVE tab, controller.py v4.15) ───────────────────────────────
#   SHIFT + model key   lead model (all lanes use the same model)
#   V                   lead lanes on / off ('l' on the video window too)
#   [ / ]               lead mix -/+ 0.05
#   , / .               lanes -/+ 1 (1 .. MAX_LANES)
#   The bank's input gain (left / right) also drives the lead models.
#
# Tests: test_rave_lead.py (no SuperCollider, camera or pygame).

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from controller import (RAVE_LEAD_TOGGLE, RAVE_LEAD_MODEL, RAVE_LEAD_SET,
                        RAVE_MODEL_KINDS)
from rave_layer import MODELS, MODEL_BY_KEY, SPLIT_NODE, RAVE_BUS

# ── Configuration ────────────────────────────────────────────────────────────
MAX_LANES        = 4
LEAD_BUS_BASE    = 80          # lane k: stash 80+4k, lead bus 82+4k (2 ch each); 80..95
TAP_NODE_BASE    = 940         # lane k: tap-in 940+2k, tap-out 941+2k; 940..947
MODEL_NODE_LO    = 860         # lead model nodes rotate through 860..899
MODEL_NODE_HI    = 899         #   (bank 920..938, master 900-903, bench 950+)
TAP_IN_SYNTHDEF  = "raveLeadTapIn"
TAP_OUT_SYNTHDEF = "raveLeadTapOut"
DEFAULT_MODEL    = "solord"    # best fit for the lamp in the v4.14 ranking
LIVE_STATES      = ("BLOB_ONLY", "HYBRID")

ENTER            = 0.35        # lead weight to take a free lane
LEAVE            = 0.12        # lead weight below which a lane is given up
LEAD_TEMPERATURE = 0.15        # softmax temperature of the lane competition
SETTLE_S         = 0.4         # transparent this long before nodes move out
DRY_HOLD_S       = 0.8         # tap-out: a dry decrease waits this long (model latency)
DRAIN_MAX_S      = 4.0         # a vanished voice frees its lane by then at the latest
GOV_TEMPERATURE_DEFAULT = 0.6  # score_governor DEFAULT_WEIGHTS roles.temperature


def stash_bus(k: int) -> int:
    return LEAD_BUS_BASE + 4 * int(k)


def lead_bus(k: int) -> int:
    return LEAD_BUS_BASE + 4 * int(k) + 2


def tap_in_node(k: int) -> int:
    return TAP_NODE_BASE + 2 * int(k)


def tap_out_node(k: int) -> int:
    return TAP_NODE_BASE + 2 * int(k) + 1


# ── Lead weights ─────────────────────────────────────────────────────────────

def _blob_key(k) -> Optional[int]:
    """role_weights keys are str(blob id) or 'sys:<signal>'; only blobs count."""
    try:
        return int(k)
    except (TypeError, ValueError):
        return None


def lead_weights_from_roles(role_weights, gov_temperature: float = GOV_TEMPERATURE_DEFAULT,
                            lead_temperature: float = LEAD_TEMPERATURE) -> Dict[int, float]:
    """Re-temper the governor's time-span softmax: w_i ~ exp(p_i / T_gov), so
    (w_i / w_max) ** (T_gov / T_lead) = exp((p_i - p_max) / T_lead).
    Top blob -> 1.0. Empty dict when there is no time-span role yet."""
    tw = (role_weights or {}).get("timespan") or {}
    w: Dict[int, float] = {}
    for k, v in tw.items():
        bid = _blob_key(k)
        if bid is None:
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if x > 0.0:
            w[bid] = x
    if not w:
        return {}
    wmax = max(w.values())
    factor = max(float(gov_temperature), 1e-6) / max(float(lead_temperature), 1e-6)
    return {b: (x / wmax) ** factor for b, x in w.items()}


def lead_weights_from_scores(scores, lead_temperature: float = LEAD_TEMPERATURE) -> Dict[int, float]:
    """exp((score - max) / T_lead) over raw [0, 1] scores (prominence, or
    normalised persistence). Top blob -> 1.0."""
    sc: Dict[int, float] = {}
    for k, v in (scores or {}).items():
        bid = _blob_key(k)
        if bid is None:
            continue
        try:
            sc[bid] = float(v)
        except (TypeError, ValueError):
            continue
    if not sc:
        return {}
    smax = max(sc.values())
    t = max(float(lead_temperature), 1e-6)
    return {b: math.exp((s - smax) / t) for b, s in sc.items()}


def lane_levels(weight: float, mix: float) -> Tuple[float, float]:
    """(dry, wet) for a voice of lead weight `weight` in a lane: its own dry
    level 1 - mix*w and its model's level mix*w."""
    w = max(0.0, min(1.0, float(weight)))
    m = max(0.0, min(1.0, float(mix)))
    return round(1.0 - m * w, 4), round(m * w, 4)


class PersistenceScores:
    """Governor-off fallback: each tracked blob's persistence, smoothed the way
    the governor smooths role scores (EMA 0.15 per frame; absent blobs decay
    by 0.9 per frame), normalised by the largest -> [0, 1]."""

    def __init__(self, alpha: float = 0.15, decay: float = 0.9):
        self.alpha = float(alpha)
        self.decay = float(decay)
        self.ema: Dict[int, float] = {}

    def update(self, tracked: Iterable) -> Dict[int, float]:
        seen = set()
        for b in tracked or []:
            bid = getattr(b, "id", None)
            if bid is None:
                continue
            p = max(0.0, float(getattr(b, "persistence", 0.0) or 0.0))
            prev = self.ema.get(bid, p)
            self.ema[bid] = (1.0 - self.alpha) * prev + self.alpha * p
            seen.add(bid)
        for bid in list(self.ema):
            if bid not in seen:
                self.ema[bid] *= self.decay
                if self.ema[bid] < 1e-3:
                    del self.ema[bid]
        top = max(self.ema.values()) if self.ema else 0.0
        if top <= 0.0:
            return {}
        return {b: v / top for b, v in self.ema.items()}


# ── Lanes ────────────────────────────────────────────────────────────────────

@dataclass
class Lane:
    index:       int
    blob_id:     Optional[int] = None
    slot_id:     Optional[int] = None
    nodes:       List[int] = field(default_factory=list)   # moved in, still the slot's current nodes
    weight:      float = 0.0
    pan:         float = 0.0
    since:       float = 0.0
    drain_since: Optional[float] = None
    evict_at:    Optional[float] = None
    reason:      str = ""
    model_node:  Optional[int] = None
    model_key:   Optional[str] = None
    sent_tap:    Dict[str, float] = field(default_factory=dict)
    sent_model:  Dict[str, float] = field(default_factory=dict)

    @property
    def occupied(self) -> bool:
        return self.blob_id is not None


class RaveLeadLanes:
    """Owns the tap nodes (two per lane), one lead model node per active lane,
    and the assignment of predominant voices to lanes.

    Construct AFTER rave_layer.install (the taps go before its split) and
    therefore after VoiceManager (its /g_freeAll 0 would free them). Call
    update(score_state, tracked) once per frame after voices.process_frame.
    """

    def __init__(self, voices, *, rave=None, master_node: Optional[int] = None,
                 split_node: Optional[int] = SPLIT_NODE,
                 send: Optional[Callable[[str, list], None]] = None,
                 enabled: bool = False, model_key: str = DEFAULT_MODEL,
                 mix: float = 0.7, lanes: int = 2, max_lanes: int = MAX_LANES,
                 in_gain: float = 1.0, include_pad: bool = True,
                 enter: float = ENTER, leave: float = LEAVE,
                 lead_temperature: float = LEAD_TEMPERATURE,
                 settle_s: float = SETTLE_S, drain_max_s: float = DRAIN_MAX_S,
                 dry_hold_s: float = DRY_HOLD_S,
                 fade_in: float = 3.0, fade_out: float = 1.0,
                 eps: float = 0.004, pan_eps: float = 0.02,
                 clock: Callable[[], float] = time.time):
        self.voices      = voices
        self.rave        = rave
        if send is None:
            if rave is not None and getattr(rave, "_send", None) is not None:
                send = rave._send
            else:
                send = lambda addr, args: voices.osc.send_message(addr, args)
        self._send       = send
        self.master_node = master_node
        self.split_node  = split_node
        self.max_lanes   = max(1, min(MAX_LANES, int(max_lanes)))
        self.n_lanes     = max(1, min(self.max_lanes, int(lanes)))
        self.enabled     = bool(enabled)
        self.model_key   = model_key if model_key in MODEL_BY_KEY else DEFAULT_MODEL
        self.mix         = float(max(0.0, min(1.0, mix)))
        self._in_gain    = float(max(0.1, min(4.0, in_gain)))
        self.include_pad = bool(include_pad)
        self.enter       = float(enter)
        self.leave       = float(min(leave, enter))
        self.lead_temperature = float(lead_temperature)
        self.settle_s    = float(settle_s)
        self.drain_max_s = float(drain_max_s)
        self.dry_hold_s  = float(max(0.0, min(2.0, dry_hold_s)))
        self.fade_in     = float(fade_in)
        self.fade_out    = float(fade_out)
        self.eps         = float(eps)
        self.pan_eps     = float(pan_eps)
        self._clock      = clock
        self.lanes: List[Lane] = [Lane(index=k) for k in range(self.max_lanes)]
        self.taps_spawned = False
        self._pers       = PersistenceScores()
        self._next_model = MODEL_NODE_LO
        self._gated: Dict[int, float] = {}             # model node -> time it was gated
        self.weights: Dict[int, float] = {}
        self.source      = ""
        self.last_msg    = ""
        self.entries = self.exits = self.moves = 0

    # ── helpers ──
    @property
    def in_gain(self) -> float:
        if self.rave is not None and getattr(self.rave, "in_gain", None) is not None:
            return float(self.rave.in_gain)
        return self._in_gain

    def _active(self, k: int) -> bool:
        return self.enabled and k < self.n_lanes

    def _try(self, addr: str, args: list) -> bool:
        try:
            self._send(addr, args)
            return True
        except Exception:
            return False

    def _gov_temperature(self) -> float:
        """Temperature the governor used for the time-span role weights, so
        they can be turned back into scores. v4.16: per-role temperatures
        (roles.temperatures.timespan) via ScoreGovernor.role_temperature."""
        gov = getattr(self.voices, "score_governor", None)
        try:
            if hasattr(gov, "role_temperature"):
                return float(gov.role_temperature("timespan"))
            return float(gov.weights.get("roles.temperature", GOV_TEMPERATURE_DEFAULT))
        except Exception:
            return GOV_TEMPERATURE_DEFAULT

    def _model_status(self) -> str:
        st = getattr(self.rave, "status", None)
        if st is None or not getattr(st, "models", None):
            return "unknown"
        try:
            return st.of(self.model_key).status
        except Exception:
            return "unknown"

    def _live_voices(self) -> Dict[int, object]:
        """blob id -> voice for every voice that may hold a lane: bound to a
        blob, sounding (BLOB_ONLY / HYBRID with a node), not fading after a merge."""
        pending = getattr(self.voices, "_pending_merge_release", None) or {}
        out: Dict[int, object] = {}
        for v in getattr(self.voices, "voices_by_slot", []) or []:
            st = getattr(getattr(v, "state", None), "name", "")
            if st not in LIVE_STATES or v.blob_id is None or v.sc_node is None:
                continue
            if v.slot_id in pending:
                continue
            out[v.blob_id] = v
        return out

    def _current_nodes(self) -> set:
        cur = set()
        for v in getattr(self.voices, "voices_by_slot", []) or []:
            for n in (getattr(v, "sc_node", None), getattr(v, "angle_node", None)):
                if n is not None:
                    cur.add(n)
        return cur

    def _voice_nodes(self, v) -> List[int]:
        nodes = [v.sc_node]
        if self.include_pad and getattr(v, "angle_node", None) is not None:
            nodes.append(v.angle_node)
        return [n for n in nodes if n is not None]

    # ── placement ──
    def _place_taps(self) -> List[int]:
        if self.split_node is not None:
            return [2, int(self.split_node)]        # addBefore the bank's split
        if self.master_node is not None:
            return [2, int(self.master_node)]       # addBefore the master
        return [1, 0]                               # tail of group 0

    def _place_model(self) -> List[int]:
        if self.master_node is not None:
            return [2, int(self.master_node)]       # after the split, before the master
        return [1, 0]

    # ── taps ──
    def spawn_taps(self) -> None:
        """Two nodes per lane, in lane order, each added just before the split:
        tap-in 0, tap-out 0, tap-in 1, tap-out 1, ... Both start transparent."""
        place = self._place_taps()
        ok = True
        for k in range(self.max_lanes):
            ok &= self._try("/s_new", [TAP_IN_SYNTHDEF, tap_in_node(k)] + place +
                            ["stash", stash_bus(k)])
            ok &= self._try("/s_new", [TAP_OUT_SYNTHDEF, tap_out_node(k)] + place +
                            ["stash", stash_bus(k), "leadBus", lead_bus(k),
                             "send", 0.0, "dry", 1.0, "hold", self.dry_hold_s])
            self.lanes[k].sent_tap = {"send": 0.0, "dry": 1.0}
        self.taps_spawned = ok

    def free_taps(self) -> None:
        """One /n_free with every tap-out before every tap-in, so no tap-out
        ever runs without its tap-in (it would then read the whole mix as lead)."""
        if not self.taps_spawned:
            return
        ids = [tap_out_node(k) for k in range(self.max_lanes)] + \
              [tap_in_node(k) for k in range(self.max_lanes)]
        self._try("/n_free", ids)
        self.taps_spawned = False

    # ── model nodes ──
    def _next_model_node(self) -> int:
        now = self._clock()
        in_use = {l.model_node for l in self.lanes if l.model_node is not None}
        span = MODEL_NODE_HI - MODEL_NODE_LO + 1
        for _ in range(span):
            nid = self._next_model
            self._next_model = MODEL_NODE_LO + ((nid - MODEL_NODE_LO + 1) % span)
            gated = self._gated.get(nid)
            if nid in in_use or (gated is not None and now - gated < self.fade_out + 2.0):
                continue
            return nid
        return self._next_model                     # all busy (cannot happen with <= 4 lanes)

    def _spawn_model(self, lane: Lane) -> None:
        m = MODEL_BY_KEY[self.model_key]
        nid = self._next_model_node()
        g = float(self.in_gain)
        args = [m.synthdef, nid] + self._place_model() + [
            "inBus", lead_bus(lane.index), "out", 0,
            "amp", 0.0, "inGain", g, "pan", float(lane.pan),
            "fadeIn", float(self.fade_in), "fadeOut", float(self.fade_out),
            "gate", 1]
        if self._try("/s_new", args):
            lane.model_node, lane.model_key = nid, self.model_key
            lane.sent_model = {"amp": 0.0, "inGain": g, "pan": float(lane.pan)}

    def _gate_model(self, lane: Lane) -> None:
        if lane.model_node is None:
            return
        self._try("/n_set", [lane.model_node, "gate", 0])      # fade, then self-free
        self._gated[lane.model_node] = self._clock()
        lane.model_node, lane.model_key, lane.sent_model = None, None, {}

    def _sync_models(self) -> None:
        """One model node per active lane, on the current lead model."""
        for lane in self.lanes:
            want = self._active(lane.index)
            if want and (lane.model_node is None or lane.model_key != self.model_key):
                self._gate_model(lane)
                self._spawn_model(lane)
            elif not want and lane.model_node is not None:
                self._gate_model(lane)

    # ── lane bookkeeping ──
    def _review(self, lane: Lane, live: Dict[int, object], now: float, log: List[str]) -> None:
        """Decide whether an occupied lane keeps its voice; finish evictions."""
        if not lane.occupied:
            return
        lane.weight = float(self.weights.get(lane.blob_id, 0.0))
        if lane.evict_at is not None:
            if now >= lane.evict_at:
                self._evict(lane, log)
            return
        v = live.get(lane.blob_id)
        reason = ""
        if not self._active(lane.index):
            reason = "lane off"
        elif v is None:
            if lane.drain_since is None:
                lane.drain_since = now
            if lane.weight < self.leave:
                reason = "voice gone"
            elif now - lane.drain_since >= self.drain_max_s:
                reason = "voice gone (timeout)"
        else:
            lane.drain_since = None
            if lane.weight < self.leave:
                reason = f"receded {lane.weight:.2f}"
        if reason:
            lane.evict_at = now + self.settle_s
            lane.reason = reason

    def _evict(self, lane: Lane, log: List[str]) -> None:
        """Move the lane's voice back to the head of group 0 (its controls have
        been transparent for settle_s). Nodes no longer current for any slot
        are dying (gated) and are left where they are to finish."""
        current = self._current_nodes()
        for n in lane.nodes:
            if n in current:
                self._try("/g_head", [0, n])
                self.moves += 1
        log.append(f"L{lane.index} -> S{lane.slot_id if lane.slot_id is not None else -1:02d} "
                   f"#{lane.blob_id} left ({lane.reason})")
        lane.blob_id = lane.slot_id = None
        lane.nodes = []
        lane.weight = 0.0
        lane.drain_since = lane.evict_at = None
        lane.reason = ""
        self.exits += 1

    def _admit(self, live: Dict[int, object], now: float, log: List[str]) -> None:
        free = [l for l in self.lanes[:self.n_lanes] if not l.occupied]
        if not free:
            return
        taken = {l.blob_id for l in self.lanes if l.occupied}
        ranked = sorted((b for b in live
                         if b not in taken and self.weights.get(b, 0.0) >= self.enter),
                        key=lambda b: (-self.weights[b], b))
        for lane, b in zip(free, ranked):
            v = live[b]
            lane.blob_id, lane.slot_id = b, v.slot_id
            lane.nodes, lane.since = [], now
            lane.weight = float(self.weights[b])
            lane.drain_since = lane.evict_at = None
            lane.pan = float(getattr(getattr(v, "synth", None), "c_pan", lane.pan) or 0.0)
            self.entries += 1
            log.append(f"L{lane.index} <- S{v.slot_id:02d} #{b} (lead weight {lane.weight:.2f})")

    def _sync_nodes(self, lane: Lane, v) -> None:
        """Move the voice's current nodes into the lane (just before its tap-out).
        A node the slot replaced (palette switch, bass-stutter swap) is gated
        and dying: it stays in the lane and is forgotten."""
        want = self._voice_nodes(v)
        for n in want:
            if n not in lane.nodes:
                self._try("/n_before", [n, tap_out_node(lane.index)])
                self.moves += 1
        lane.nodes = want
        lane.slot_id = v.slot_id

    # ── controls ──
    def _set_if_changed(self, node: int, sent: Dict[str, float], values: Dict[str, float]) -> None:
        args: list = [node]
        for k, val in values.items():
            tol = self.pan_eps if k == "pan" else self.eps
            prev = sent.get(k)
            if prev is None or abs(prev - val) > tol or (val in (0.0, 1.0) and prev != val):
                args += [k, float(val)]
                sent[k] = float(val)
        if len(args) > 1:
            self._try("/n_set", args)

    def _push_controls(self, lane: Lane, live: Dict[int, object]) -> None:
        on = lane.occupied and lane.evict_at is None and self._active(lane.index)
        if on:
            dry, wet = lane_levels(lane.weight, self.mix)
            v = live.get(lane.blob_id)
            if v is not None:
                pan = getattr(getattr(v, "synth", None), "c_pan", lane.pan)
                lane.pan = max(-1.0, min(1.0, float(pan if pan is not None else lane.pan)))
        else:
            dry, wet = 1.0, 0.0
        if self.taps_spawned:
            self._set_if_changed(tap_out_node(lane.index), lane.sent_tap,
                                 {"dry": dry, "send": 1.0 if on else 0.0})
        if lane.model_node is not None:
            self._set_if_changed(lane.model_node, lane.sent_model,
                                 {"amp": wet, "pan": round(lane.pan, 3), "inGain": float(self.in_gain)})

    def _push_all(self) -> None:
        live = self._live_voices()
        for lane in self.lanes:
            self._push_controls(lane, live)

    # ── weights ──
    def _weights(self, score_state, tracked) -> Tuple[Dict[int, float], str]:
        if score_state is not None:
            w = lead_weights_from_roles(getattr(score_state, "role_weights", None),
                                        self._gov_temperature(), self.lead_temperature)
            if w:
                return w, "time-span roles"
            prom = getattr(score_state, "prominence", None) or {}
            if prom:
                return lead_weights_from_scores(prom, self.lead_temperature), "prominence"
        scores = self._pers.update(tracked or [])
        return lead_weights_from_scores(scores, self.lead_temperature), "persistence"

    # ── per frame ──
    def update(self, score_state=None, tracked=None) -> List[str]:
        """Re-weigh, evict, admit, move nodes, push levels. Returns one log
        line per lane change (the main loop prints them)."""
        now = self._clock()
        log: List[str] = []
        self.weights, self.source = self._weights(score_state, tracked)
        live = self._live_voices()
        for lane in self.lanes:
            self._review(lane, live, now, log)
        if self.enabled:
            self._admit(live, now, log)
        for lane in self.lanes:
            if lane.occupied and lane.evict_at is None and self._active(lane.index):
                v = live.get(lane.blob_id)
                if v is not None:
                    self._sync_nodes(lane, v)
            self._push_controls(lane, live)
        return log

    # ── public controls ──
    def set_enabled(self, on: bool) -> bool:
        self.enabled = bool(on)
        self._sync_models()
        self._push_all()                 # lanes go transparent at once; nodes move out after settle_s
        st = self._model_status()
        note = "" if st in ("loaded", "unknown") else f"  ({self.model_key} {st} in SC)"
        self.last_msg = (f"lead lanes {'ON' if self.enabled else 'OFF'}"
                         f"  ({self.n_lanes} x {self.model_key}){note}")
        return self.enabled

    def toggle_enabled(self) -> bool:
        return self.set_enabled(not self.enabled)

    def set_model(self, index: int) -> bool:
        if not (0 <= int(index) < len(MODELS)):
            return False
        self.model_key = MODELS[int(index)].key
        self._sync_models()
        self._push_all()
        st = self._model_status()
        note = "" if st in ("loaded", "unknown") else f"  ({st} in SC)"
        self.last_msg = f"lead model -> {MODELS[int(index)].label}{note}"
        return True

    def set_mix(self, mix: float) -> float:
        self.mix = float(max(0.0, min(1.0, mix)))
        self._push_all()
        self.last_msg = f"lead mix -> {self.mix:.2f}"
        return self.mix

    def set_lanes(self, n: int) -> int:
        self.n_lanes = max(1, min(self.max_lanes, int(round(n))))
        self._sync_models()
        self._push_all()
        self.last_msg = f"lead lanes -> {self.n_lanes} (model instances)"
        return self.n_lanes

    def handle_controller_event(self, ev) -> bool:
        t = getattr(ev, "type", None)
        if t == RAVE_LEAD_TOGGLE:
            self.toggle_enabled()
            return True
        if t == RAVE_LEAD_MODEL:
            self.set_model(int((getattr(ev, "extras", {}) or {}).get("index", -1)))
            return True
        if t == RAVE_LEAD_SET:
            p = getattr(ev, "param", None)
            v = float(getattr(ev, "value", 0.0) or 0.0)
            rel = bool((getattr(ev, "extras", {}) or {}).get("relative", True))
            if p == "mix":
                self.set_mix((self.mix + v) if rel else v)
                return True
            if p == "lanes":
                self.set_lanes((self.n_lanes + v) if rel else v)
                return True
        return False

    # ── GUI ──
    def lane_summary(self) -> str:
        parts = []
        for lane in self.lanes[:self.n_lanes]:
            if lane.occupied:
                tag = "~" if lane.evict_at is not None or lane.drain_since is not None else ""
                parts.append(f"S{lane.slot_id if lane.slot_id is not None else -1:02d}"
                             f"#{lane.blob_id} {lane.weight:.2f}{tag}")
            else:
                parts.append("-")
        return "  ".join(parts)

    def status_line(self) -> str:
        m = MODEL_BY_KEY[self.model_key]
        st = self._model_status()
        note = "" if st in ("loaded", "unknown") else f" ({st})"
        return (f"LEAD voices {'ON ' if self.enabled else 'OFF'}  {m.label}{note}  "
                f"mix {self.mix:.2f}  lanes {self.n_lanes}/{self.max_lanes}   "
                f"{self.lane_summary()}")

    def panel_rows(self, rows: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """Decorate the bank's panel rows: mark the lead model's row, put the
        lead status where the blank after the model list was, and add one key
        hint. Keeps the two-column layout fitting the default 880 x 440 window."""
        out = list(rows)
        idx = [i for i, (_t, k) in enumerate(out) if k in RAVE_MODEL_KINDS]
        status = (self.status_line(), "title")
        if len(idx) == len(MODELS):
            j = [m.key for m in MODELS].index(self.model_key)
            t, k = out[idx[j]]
            out[idx[j]] = (t + "  < lead", k)
            after = idx[-1] + 1
            if after < len(out) and out[after] == ("", ""):
                out[after] = status
            else:
                out.insert(after, status)
        else:
            out.append(status)
        out.append(("SHIFT+model key  lead model    V  lead on/off    [ ]  lead mix    "
                    ", .  lead lanes", "hint"))
        return out

    def panel(self, base: Callable[[], List[Tuple[str, str]]]) -> Callable[[], List[Tuple[str, str]]]:
        """The callable to give KeyboardController.enable_rave_tab."""
        return lambda: self.panel_rows(base())

    def hud_line(self) -> str:
        if not self.enabled:
            return "LEAD off"
        return f"LEAD on {self.model_key} [{self.lane_summary()}] via {self.source or '-'}"

    # ── shutdown ──
    def close(self) -> None:
        """Gate the lead models (fade, self-free) and make every lane
        transparent. Voices may stay between the taps: transparent taps pass
        them unchanged. Call free_taps() once the fades are through."""
        self.enabled = False
        for lane in self.lanes:
            self._gate_model(lane)
        self._push_all()


def install(voices, rave=None, *, master_node: Optional[int] = None, enabled: bool = False,
            model_key: str = DEFAULT_MODEL, mix: float = 0.7, lanes: int = 2,
            send=None, **kw) -> RaveLeadLanes:
    """One call from the main loop, after rave_layer.install. Spawns the taps
    (transparent) and, if `enabled`, the lead model nodes."""
    lead = RaveLeadLanes(voices, rave=rave, master_node=master_node,
                         split_node=SPLIT_NODE if rave is not None else None,
                         send=send, enabled=enabled, model_key=model_key,
                         mix=mix, lanes=lanes, **kw)
    lead.spawn_taps()
    lead._sync_models()
    return lead
