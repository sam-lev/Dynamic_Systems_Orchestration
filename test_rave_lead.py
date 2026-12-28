#!/usr/bin/env python3
# test_rave_lead.py -- Audible Lava / DSO v4.15 "RAVE lead voices"
# Tests for rave_lead.py, the lead keys in controller.py and the contract with
# blob_synth_rave_lead.scd. No SuperCollider, camera or pygame: OSC goes to a
# small scsynth stand-in that keeps group 0's execution order and runs the tap
# arithmetic (stash, subtraction, dry/send) on constant per-node signals, so
# the tests check what the server would compute, not only what was sent.
#   python test_rave_lead.py

from __future__ import annotations

import math
import os
import re
import sys
import tempfile
import types

import rave_lead as rl
from rave_lead import (RaveLeadLanes, install, lead_weights_from_roles, lead_weights_from_scores,
                       lane_levels, stash_bus, lead_bus, tap_in_node, tap_out_node,
                       TAP_IN_SYNTHDEF, TAP_OUT_SYNTHDEF, MAX_LANES, MODEL_NODE_LO, MODEL_NODE_HI)
from rave_layer import (RaveLayer, MODELS, MODEL_BY_KEY, RAVE_BUS, SPLIT_NODE, MODEL_NODE_BASE)
from controller import (ControllerEvent, RAVE_LEAD_TOGGLE, RAVE_LEAD_MODEL, RAVE_LEAD_SET,
                        RAVE_TOGGLE_MODEL, RAVE_TOGGLE, RAVE_MODE, RAVE_MODEL_KEYS,
                        RAVE_MODEL_KINDS, rave_panel_layout, rave_lead_event_for)

HERE = os.path.dirname(os.path.abspath(__file__))
MASTER = 900


# ── a scsynth stand-in ───────────────────────────────────────────────────────

class Server:
    """Group 0 only. Keeps node order for /s_new (addAction 0 head, 1 tail,
    2 before, 3 after), /n_before, /g_head, /n_free; records /n_set controls;
    run() evaluates one block with constant mono signals per voice node."""

    def __init__(self):
        self.order = []            # node ids, execution order
        self.defs = {}             # node -> synthdef
        self.ctl = {}              # node -> {control: value}
        self.msgs = []
        self.failures = []

    def __call__(self, addr, args):
        args = list(args)
        self.msgs.append((addr, args))
        if addr == "/s_new":
            name, nid, action, target = args[:4]
            kv = {args[i]: args[i + 1] for i in range(4, len(args) - 1, 2)}
            if action in (2, 3) and target not in self.order:
                self.failures.append((addr, args)); return
            if action == 0:
                self.order.insert(0, nid)
            elif action == 1:
                self.order.append(nid)
            elif action == 2:
                self.order.insert(self.order.index(target), nid)
            else:
                self.order.insert(self.order.index(target) + 1, nid)
            self.defs[nid] = name; self.ctl[nid] = kv
        elif addr == "/n_set":
            nid = args[0]
            if nid not in self.order:
                self.failures.append((addr, args)); return
            for i in range(1, len(args) - 1, 2):
                self.ctl[nid][args[i]] = args[i + 1]
        elif addr == "/n_before":
            n, target = args
            if n not in self.order or target not in self.order:
                self.failures.append((addr, args)); return
            self.order.remove(n)
            self.order.insert(self.order.index(target), n)
        elif addr == "/g_head":
            _g, n = args
            if n not in self.order:
                self.failures.append((addr, args)); return
            self.order.remove(n); self.order.insert(0, n)
        elif addr == "/n_free":
            for n in args:
                if n in self.order:
                    self.order.remove(n)

    # helpers
    def spawn_voice(self, nid, synthdef="mpeVoiceRich"):
        self.order.insert(0, nid); self.defs[nid] = synthdef; self.ctl[nid] = {}

    def between(self, k):
        a, b = self.order.index(tap_in_node(k)), self.order.index(tap_out_node(k))
        return self.order[a + 1:b]

    def of(self, addr):
        return [a for ad, a in self.msgs if ad == addr]

    def clear(self):
        self.msgs = []

    def run(self, sig):
        """One block: bus 0 accumulates voice signals in order; taps act as the
        SynthDefs do; returns (bus0 at the end, {bus: value})."""
        buses = {}
        bus0 = 0.0
        for n in self.order:
            d, c = self.defs.get(n), self.ctl.get(n, {})
            if n in sig:
                bus0 += sig[n]
            elif d == TAP_IN_SYNTHDEF:
                buses[c["stash"]] = bus0
            elif d == TAP_OUT_SYNTHDEF:
                before = buses.get(c["stash"], 0.0)
                lead = bus0 - before
                buses[c["leadBus"]] = lead * c.get("send", 0.0)
                bus0 = before + lead * c.get("dry", 1.0)
        return bus0, buses


# ── voice-pool stand-ins ─────────────────────────────────────────────────────

class St:
    def __init__(self, name): self.name = name

BLOB_ONLY, HYBRID, ZOMBIE, IDLE, KEYBOARD_ONLY = (St(n) for n in
    ("BLOB_ONLY", "HYBRID", "ZOMBIE", "IDLE", "KEYBOARD_ONLY"))


class V:
    def __init__(self, slot_id, blob_id, sc_node, angle_node=None, state=BLOB_ONLY, pan=0.0):
        self.slot_id = slot_id; self.blob_id = blob_id; self.sc_node = sc_node
        self.angle_node = angle_node; self.state = state
        self.synth = types.SimpleNamespace(c_pan=pan)


class Gov:
    def __init__(self, T=0.6): self.weights = {"roles.temperature": T}


class Voices:
    def __init__(self, server, gov_T=0.6):
        self.osc = types.SimpleNamespace(send_message=server)
        self.voices_by_slot = []
        self._pending_merge_release = {}
        self.score_governor = Gov(gov_T)
        self.server = server

    def add(self, slot, blob, node, angle=None, state=BLOB_ONLY, pan=0.0):
        v = V(slot, blob, node, angle, state, pan)
        self.voices_by_slot.append(v)
        self.server.spawn_voice(node)
        if angle is not None:
            self.server.spawn_voice(angle, "blobAngleRich")
        return v


def softmax(d, T):
    m = max(d.values())
    e = {k: math.exp((v - m) / T) for k, v in d.items()}
    z = sum(e.values())
    return {k: v / z for k, v in e.items()}


def ss_from(prom, T=0.6, sys_keys=True):
    """ScoreState look-alike: time-span roles are softmax(prominence / T), keyed
    by str(blob id), plus a system contributor as the governor has for others."""
    tw = {str(b): w for b, w in softmax(prom, T).items()}
    rw = {"timespan": tw}
    if sys_keys:
        rw["meter"] = {"sys:ke": 0.5, str(next(iter(prom))): 0.5}
    return types.SimpleNamespace(role_weights=rw, prominence=dict(prom))


def rig(prom=None, lanes=2, enabled=True, master=MASTER, with_rave=True, **kw):
    """Server + voices + (bank split + master) + lead lanes on a fake clock."""
    srv = Server()
    if master is not None:
        srv("/s_new", ["lavaMaster", master, 1, 0])
    rave = None
    if with_rave:
        rave = RaveLayer(send=srv, master_node=master,
                         status_path=os.path.join(tempfile.mkdtemp(), "rave_status.json"))
        rave.spawn_split()
    vs = Voices(srv)
    t = [100.0]
    lead = install(vs, rave, master_node=master, enabled=enabled, lanes=lanes,
                   send=srv, clock=lambda: t[0], **kw)
    lead._t = t
    return srv, vs, rave, lead


def step(lead, ss, tracked=None, dt=1 / 15.0, n=1):
    log = []
    for _ in range(n):
        lead._t[0] += dt
        log += lead.update(ss, tracked)
    return log


def kv(args, start=1):
    return {args[i]: args[i + 1] for i in range(start, len(args) - 1, 2)}


# ── tests: layout ────────────────────────────────────────────────────────────

def test_bus_and_node_map_is_disjoint_from_everything_else():
    buses = set()
    for k in range(MAX_LANES):
        for b in (stash_bus(k), stash_bus(k) + 1, lead_bus(k), lead_bus(k) + 1):
            assert b not in buses
            buses.add(b)
    assert not buses & {RAVE_BUS, RAVE_BUS + 1}, "clear of the bank's bus"
    assert min(buses) >= 66 and max(buses) < 128, "private buses, well inside 1024"
    taps = {tap_in_node(k) for k in range(MAX_LANES)} | {tap_out_node(k) for k in range(MAX_LANES)}
    bank = set(range(MODEL_NODE_BASE, MODEL_NODE_BASE + len(MODELS)))
    models = set(range(MODEL_NODE_LO, MODEL_NODE_HI + 1))
    fixed = {900, 901, 902, 903, SPLIT_NODE}
    assert not taps & (bank | models | fixed) and not models & (bank | fixed)
    assert max(taps) < 950 and max(models) < 950, "below the bench range (950+)"
    assert max(taps | models) < 1000, "below VoiceManager's ids (1000+)"


def test_taps_go_before_the_split_in_lane_order_and_start_transparent():
    srv, vs, rave, lead = rig(enabled=False)
    o = srv.order
    want = []
    for k in range(MAX_LANES):
        want += [tap_in_node(k), tap_out_node(k)]
    i0 = o.index(tap_in_node(0))
    assert o[i0:i0 + len(want)] == want and o[i0 + len(want)] == SPLIT_NODE, o
    assert o[-1] == MASTER
    for k in range(MAX_LANES):
        c = srv.ctl[tap_out_node(k)]
        assert c["send"] == 0.0 and c["dry"] == 1.0
        assert c["stash"] == stash_bus(k) and c["leadBus"] == lead_bus(k)
        assert srv.ctl[tap_in_node(k)]["stash"] == stash_bus(k)
    assert lead.taps_spawned and not srv.failures
    # voices spawned at the head after install still run before every tap
    vs.add(0, 1, 1000); vs.add(1, 2, 1001)
    bus0, _ = srv.run({1000: 0.2, 1001: 0.3})
    assert abs(bus0 - 0.5) < 1e-12, "taps with nothing between them are transparent"
    # disabled: no model nodes
    assert not [a for a in srv.of("/s_new") if str(a[0]).startswith("raveXfer_")]


def test_placement_without_bank_or_master():
    srv, vs, rave, lead = rig(enabled=True, with_rave=False)      # master but no bank
    assert srv.order.index(tap_out_node(MAX_LANES - 1)) < srv.order.index(MASTER)
    m = [a for a in srv.of("/s_new") if a[0].startswith("raveXfer_")]
    assert m and all(a[2:4] == [2, MASTER] for a in m)
    srv2, vs2, rave2, lead2 = rig(enabled=True, with_rave=False, master=None)
    assert all(a[2:4] == [1, 0] for a in srv2.of("/s_new"))      # tail of group 0


# ── tests: who is a lead ─────────────────────────────────────────────────────

def test_lead_weights_retemper_the_governors_softmax():
    prom = {1: 0.9, 2: 0.75, 3: 0.3}
    for T in (0.6, 0.65):
        w = lead_weights_from_roles(ss_from(prom, T).role_weights, T, 0.15)
        for b, p in prom.items():
            assert abs(w[b] - math.exp((p - 0.9) / 0.15)) < 1e-9, (T, b, w[b])
    assert set(w) == {1, 2, 3}, "only blob contributors, no 'sys:' keys"
    direct = lead_weights_from_scores(prom, 0.15)
    assert all(abs(direct[b] - w[b]) < 1e-9 for b in prom)
    assert lead_weights_from_roles({}, 0.6, 0.15) == {}
    assert lead_weights_from_roles({"timespan": {"sys:x": 1.0}}, 0.6, 0.15) == {}
    assert lane_levels(1.0, 0.7) == (0.3, 0.7) and lane_levels(0.0, 0.7) == (1.0, 0.0)
    assert lane_levels(2.0, 1.5) == (0.0, 1.0)


def test_governor_temperature_is_read_live():
    srv, vs, rave, lead = rig()
    vs.score_governor = Gov(0.65)
    vs.add(0, 1, 1000)
    prom = {1: 0.9, 2: 0.75}
    step(lead, ss_from(prom, 0.65))
    assert abs(lead.weights[2] - math.exp(-0.15 / 0.15)) < 1e-9
    vs.score_governor = None                                    # no governor object: default 0.6
    assert lead._gov_temperature() == 0.6


def test_weight_sources_fall_back_in_order():
    srv, vs, rave, lead = rig()
    step(lead, ss_from({1: 0.9}))
    assert lead.source == "time-span roles"
    step(lead, types.SimpleNamespace(role_weights={}, prominence={1: 0.9, 2: 0.2}))
    assert lead.source == "prominence" and lead.weights[1] == 1.0
    blobs = [types.SimpleNamespace(id=1, persistence=40.0), types.SimpleNamespace(id=2, persistence=10.0)]
    step(lead, None, blobs)
    assert lead.source == "persistence" and lead.weights[1] == 1.0
    assert abs(lead.weights[2] - math.exp((0.25 - 1.0) / 0.15)) < 1e-6
    # persistence is smoothed: a blob that vanishes decays instead of dropping out
    step(lead, None, blobs[:1])
    assert 2 in lead.weights and lead.weights[2] < math.exp((0.25 - 1.0) / 0.15)


# ── tests: lanes ─────────────────────────────────────────────────────────────

def test_the_predominant_voice_alone_enters_its_lane():
    srv, vs, rave, lead = rig(lanes=2, mix=0.7)
    a = vs.add(0, 1, 1000, angle=1001, pan=-0.4)
    vs.add(1, 2, 1002, angle=1003)
    vs.add(2, 3, 1004)
    prom = {1: 0.9, 2: 0.5, 3: 0.3}                 # only blob 1 is within reach of the top
    log = step(lead, ss_from(prom))
    assert srv.between(0) == [1000, 1001], srv.order
    assert srv.between(1) == []
    assert lead.lanes[0].blob_id == 1 and not lead.lanes[1].occupied
    assert log == ["L0 <- S00 #1 (lead weight 1.00)"]
    assert not srv.failures
    # the server isolates exactly that voice (+ its pad) and crossfades it
    sig = {1000: 0.20, 1001: 0.05, 1002: 0.30, 1003: 0.02, 1004: 0.10}
    bus0, buses = srv.run(sig)
    assert abs(buses[lead_bus(0)] - 0.25) < 1e-12, "lead bus = the predominant voice alone"
    assert abs(buses.get(lead_bus(1), 0.0)) < 1e-12
    dry, wet = lane_levels(1.0, 0.7)
    assert abs(bus0 - (0.42 + 0.25 * dry)) < 1e-12
    # model nodes: one per active lane, on the lane's lead bus, before the master
    models = [a for a in srv.of("/s_new") if a[0].startswith("raveXfer_")]
    assert len(models) == 2 and all(m[0] == "raveXfer_solord" and m[2:4] == [2, MASTER] for m in models)
    assert sorted(kv(m, 4)["inBus"] for m in models) == [lead_bus(0), lead_bus(1)]
    m0 = lead.lanes[0].model_node
    assert abs(srv.ctl[m0]["amp"] - wet) < 1e-9 and abs(srv.ctl[m0]["pan"] + 0.4) < 1e-9
    assert srv.ctl[lead.lanes[1].model_node]["amp"] == 0.0
    assert srv.order.index(m0) > srv.order.index(SPLIT_NODE), "the bank never hears a lead's wet"


def test_close_competitors_take_a_lane_each_and_levels_follow_weight():
    srv, vs, rave, lead = rig(lanes=2, mix=0.8)
    vs.add(0, 1, 1000); vs.add(1, 2, 1002); vs.add(2, 3, 1004)
    prom = {1: 0.9, 2: 0.82, 3: 0.3}
    step(lead, ss_from(prom))
    assert srv.between(0) == [1000] and srv.between(1) == [1002]
    w2 = math.exp(-0.08 / 0.15)
    d2, a2 = lane_levels(w2, 0.8)
    assert abs(srv.ctl[tap_out_node(1)]["dry"] - d2) < 1e-3
    assert abs(srv.ctl[lead.lanes[1].model_node]["amp"] - a2) < 1e-3
    bus0, buses = srv.run({1000: 0.2, 1002: 0.3, 1004: 0.1})
    assert abs(buses[lead_bus(0)] - 0.2) < 1e-12 and abs(buses[lead_bus(1)] - 0.3) < 1e-12


def test_hysteresis_then_a_settled_eviction():
    srv, vs, rave, lead = rig(lanes=1, mix=0.7)
    vs.add(0, 1, 1000); vs.add(1, 2, 1002)
    step(lead, ss_from({1: 0.9, 2: 0.3}))
    assert srv.between(0) == [1000]
    # blob 2 rises: blob 1 now sits between LEAVE and ENTER -> it keeps the lane
    step(lead, ss_from({1: 0.68, 2: 0.9}))
    w1 = math.exp(-0.22 / 0.15)
    assert rl.LEAVE < w1 < rl.ENTER and srv.between(0) == [1000] and lead.lanes[0].blob_id == 1
    # blob 1 falls below LEAVE: the lane goes transparent first, nodes stay put
    srv.clear()
    step(lead, ss_from({1: 0.5, 2: 0.9}))
    assert lead.lanes[0].evict_at is not None and srv.between(0) == [1000]
    tap = srv.ctl[tap_out_node(0)]
    assert tap["dry"] == 1.0 and tap["send"] == 0.0
    assert srv.ctl[lead.lanes[0].model_node]["amp"] == 0.0
    assert not srv.of("/g_head")
    # ... and the node moves back to the head only after settle_s
    step(lead, ss_from({1: 0.5, 2: 0.9}), n=3)                       # 0.2 s
    assert srv.between(0) == [1000]
    log = step(lead, ss_from({1: 0.5, 2: 0.9}), n=4)                 # past 0.4 s
    assert srv.of("/g_head") == [[0, 1000]] and srv.order[0] == 1000
    assert any(l.startswith("L0 -> S00 #1 left (receded") for l in log)
    # blob 2 takes the freed lane in the same frame, crossfading in on its weight
    assert lead.lanes[0].blob_id == 2 and srv.between(0) == [1002]
    bus0, buses = srv.run({1000: 0.2, 1002: 0.3})
    assert abs(buses[lead_bus(0)] - 0.3) < 1e-12


def test_more_leads_than_lanes_wait_their_turn():
    srv, vs, rave, lead = rig(lanes=1)
    vs.add(0, 1, 1000); vs.add(1, 2, 1002)
    step(lead, ss_from({1: 0.9, 2: 0.88}))
    assert lead.lanes[0].blob_id == 1 and srv.between(0) == [1000]
    assert srv.order.index(1002) < srv.order.index(tap_in_node(0)), "the runner-up stays dry"
    lead.set_lanes(2)
    step(lead, ss_from({1: 0.9, 2: 0.88}))
    assert lead.lanes[1].blob_id == 2 and srv.between(1) == [1002]


def test_lanes_and_enable_change_live():
    srv, vs, rave, lead = rig(lanes=2)
    vs.add(0, 1, 1000); vs.add(1, 2, 1002)
    prom = {1: 0.9, 2: 0.85}
    step(lead, ss_from(prom))
    m1 = lead.lanes[1].model_node
    srv.clear()
    assert lead.set_lanes(1) == 1
    assert [m1, "gate", 0] in srv.of("/n_set"), "the dropped lane's model fades and frees itself"
    assert srv.ctl[tap_out_node(1)]["dry"] == 1.0, "transparent at once"
    step(lead, ss_from(prom), n=8)
    assert not lead.lanes[1].occupied and srv.order.index(1002) < srv.order.index(tap_in_node(0))
    assert lead.lanes[0].blob_id == 1
    assert lead.set_lanes(9) == MAX_LANES and lead.set_lanes(0) == 1
    # off: models gated, lanes transparent now, voices back at the head after settle
    lead.set_lanes(2); step(lead, ss_from(prom))
    srv.clear()
    lead.set_enabled(False)
    gated = {a[0] for a in srv.of("/n_set") if a[1:] == ["gate", 0]}
    assert gated == {l.model_node for l in lead.lanes} - {None} or len(gated) == 2
    assert all(l.model_node is None for l in lead.lanes)
    assert all(srv.ctl[tap_out_node(k)]["dry"] == 1.0 for k in range(MAX_LANES))
    step(lead, ss_from(prom), n=8)
    assert not any(l.occupied for l in lead.lanes)
    assert all(srv.between(k) == [] for k in range(MAX_LANES))
    assert lead.hud_line() == "LEAD off"
    # nothing is admitted while off
    step(lead, ss_from(prom), n=3)
    assert not any(l.occupied for l in lead.lanes)


def test_a_respawned_node_follows_its_voice_into_the_lane():
    srv, vs, rave, lead = rig(lanes=1)
    v = vs.add(0, 1, 1000, angle=1001)
    step(lead, ss_from({1: 0.9}))
    assert srv.between(0) == [1000, 1001]
    # palette switch / bass swap: old nodes gated (still releasing), new ones at the head
    v.sc_node, v.angle_node = 1010, 1011
    srv.spawn_voice(1010); srv.spawn_voice(1011)
    step(lead, ss_from({1: 0.9}))
    assert srv.between(0) == [1000, 1001, 1010, 1011], "old tails finish in the lane, new nodes join"
    assert lead.lanes[0].nodes == [1010, 1011]
    srv("/n_free", [1000, 1001])                                       # the old nodes free themselves
    step(lead, ss_from({1: 0.1, 2: 0.9}), n=8)                        # recedes: evicted
    assert sorted(a[1] for a in srv.of("/g_head")) == [1010, 1011]
    assert not srv.failures, "only nodes that still exist are moved"


def test_a_vanished_voice_drains_then_frees_its_lane():
    srv, vs, rave, lead = rig(lanes=1)
    v = vs.add(0, 1, 1000)
    step(lead, ss_from({1: 0.9, 2: 0.5}))
    assert lead.lanes[0].blob_id == 1
    # the blob dies: the voice is zombified but its time-span weight is still high
    v.state = ZOMBIE
    step(lead, ss_from({1: 0.9, 2: 0.5}), n=3)
    assert lead.lanes[0].blob_id == 1 and lead.lanes[0].drain_since is not None
    assert lead.lanes[0].evict_at is None, "drains on the decaying weight, no step"
    # ... until DRAIN_MAX_S at the latest; the zombie node (still current) goes back to the head
    step(lead, ss_from({1: 0.9, 2: 0.5}), dt=1.0, n=5)
    assert not lead.lanes[0].occupied and srv.of("/g_head") == [[0, 1000]]
    # a released slot's node is no longer anyone's current node: it is left to finish
    srv2, vs2, rave2, lead2 = rig(lanes=1)
    v2 = vs2.add(0, 1, 1000)
    step(lead2, ss_from({1: 0.9}))
    v2.state, v2.blob_id, v2.sc_node = IDLE, None, None               # _release reset the slot
    step(lead2, ss_from({2: 0.9, 1: 0.1}), n=8)
    assert not lead2.lanes[0].occupied and srv2.of("/g_head") == []


def test_only_live_bound_voices_qualify():
    srv, vs, rave, lead = rig(lanes=4)
    vs.add(0, 1, 1000)                                    # fading after a merge
    vs._pending_merge_release[0] = 99.0
    vs.add(1, 2, 1002, state=KEYBOARD_ONLY)
    vs.add(2, 3, 1004, state=ZOMBIE)
    vs.add(3, 4, 1006, state=HYBRID)
    step(lead, ss_from({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9}))
    assert [l.blob_id for l in lead.lanes if l.occupied] == [4]


def test_model_switch_respawns_lanes_with_fresh_node_ids():
    srv, vs, rave, lead = rig(lanes=2)
    old = [l.model_node for l in lead.lanes[:2]]
    srv.clear()
    assert lead.set_model([m.key for m in MODELS].index("organ"))
    gates = [a[0] for a in srv.of("/n_set") if a[1:] == ["gate", 0]]
    assert sorted(gates) == sorted(old)
    new = [a for a in srv.of("/s_new") if a[0] == "raveXfer_organ"]
    assert len(new) == 2 and not {a[1] for a in new} & set(old)
    # switching straight back does not reuse an id that is still fading out
    assert lead.set_model(0)
    ids = [l.model_node for l in lead.lanes[:2]]
    assert not set(ids) & set(old) and all(MODEL_NODE_LO <= i <= MODEL_NODE_HI for i in ids)
    assert not lead.set_model(99) and not lead.set_model(-1)


def test_pan_and_input_gain_follow():
    srv, vs, rave, lead = rig(lanes=1)
    v = vs.add(0, 1, 1000, pan=0.1)
    step(lead, ss_from({1: 0.9}))
    m = lead.lanes[0].model_node
    v.synth.c_pan = 0.6
    step(lead, ss_from({1: 0.9}))
    assert abs(srv.ctl[m]["pan"] - 0.6) < 1e-9
    rave.set_in_gain(2.0)
    step(lead, ss_from({1: 0.9}))
    assert srv.ctl[m]["inGain"] == 2.0, "the bank's input gain drives the lead models too"


def test_controller_events():
    srv, vs, rave, lead = rig(lanes=2, enabled=False)
    assert lead.handle_controller_event(ControllerEvent(RAVE_LEAD_TOGGLE)) and lead.enabled
    assert lead.handle_controller_event(ControllerEvent(RAVE_LEAD_MODEL, extras={"index": 4}))
    assert lead.model_key == MODELS[4].key
    assert lead.handle_controller_event(ControllerEvent(RAVE_LEAD_SET, param="mix", value=-0.05,
                                                        extras={"relative": True}))
    assert abs(lead.mix - 0.65) < 1e-9
    assert lead.handle_controller_event(ControllerEvent(RAVE_LEAD_SET, param="lanes", value=1.0,
                                                        extras={"relative": True}))
    assert lead.n_lanes == 3
    assert not lead.handle_controller_event(ControllerEvent(RAVE_TOGGLE_MODEL, extras={"index": 0}))
    assert not lead.handle_controller_event(ControllerEvent(RAVE_TOGGLE))
    assert not lead.handle_controller_event(ControllerEvent(RAVE_LEAD_SET, param="nope", value=1))


# ── tests: keys and panel ────────────────────────────────────────────────────

def test_lead_key_mapping():
    e = rave_lead_event_for("a", True)
    assert e.type == RAVE_LEAD_MODEL and e.extras["index"] == 0
    assert rave_lead_event_for("\\", True).extras["index"] == RAVE_MODEL_KEYS.index("\\")
    assert rave_lead_event_for("i", True).extras["index"] == len(RAVE_MODEL_KEYS) - 1
    assert rave_lead_event_for("a", False) is None, "plain model keys stay the bank's"
    assert rave_lead_event_for("v", False).type == RAVE_LEAD_TOGGLE
    assert rave_lead_event_for("v", True).type == RAVE_LEAD_TOGGLE
    assert [(rave_lead_event_for(c, False).param, rave_lead_event_for(c, False).value)
            for c in "[],."] == [("mix", -0.05), ("mix", 0.05), ("lanes", -1.0), ("lanes", 1.0)]
    for c in ("", "z", "r", "x", " "):
        assert rave_lead_event_for(c, False) is None
    assert not set("v[],.") & set(RAVE_MODEL_KEYS), "lead keys never shadow a model key"


class _Ev:
    def __init__(self, type, key, mod=0):
        self.type = type; self.key = key; self.mod = mod


def _fake_pygame():
    pg = types.ModuleType("pygame")
    pg.QUIT, pg.KEYDOWN, pg.KEYUP = 256, 768, 769
    pg.K_TAB, pg.K_SPACE, pg.K_EQUALS, pg.K_MINUS = 9, 32, 61, 45
    pg.K_LEFTBRACKET, pg.K_RIGHTBRACKET = 91, 93
    pg.K_UP, pg.K_DOWN, pg.K_LEFT, pg.K_RIGHT = 1073741906, 1073741905, 1073741904, 1073741903
    pg.KMOD_SHIFT = 0x0003
    pg.RESIZABLE = 16
    pg.error = type("error", (Exception,), {})
    pg.init = lambda: None
    pg.quit = lambda: None
    pg.event = types.SimpleNamespace(queue=[])
    pg.event.get = lambda: [pg.event.queue.pop(0) for _ in range(len(pg.event.queue))]
    pg.display = types.SimpleNamespace(set_mode=lambda *a, **k: (_ for _ in ()).throw(pg.error()),
                                       set_caption=lambda *a: None, flip=lambda: None)
    pg.font = types.SimpleNamespace(SysFont=lambda *a, **k: None)
    return pg


def test_keyboard_rave_tab_emits_lead_events():
    pg = _fake_pygame()
    sys.modules["pygame"] = pg
    from controller import KeyboardController
    kb = KeyboardController(init_display=False)
    kb.enable_rave_tab(lambda: [])
    kb.mode = RAVE_MODE
    q = pg.event.queue
    q += [_Ev(pg.KEYDOWN, ord("s"), mod=0x0001),       # left shift + s -> lead model 1
          _Ev(pg.KEYDOWN, ord("s")),                    # plain s -> bank model 1
          _Ev(pg.KEYDOWN, ord("v")), _Ev(pg.KEYDOWN, ord("]")), _Ev(pg.KEYDOWN, ord(",")),
          _Ev(pg.KEYUP, ord("v"))]
    evs = kb.poll()
    assert [e.type for e in evs] == [RAVE_LEAD_MODEL, RAVE_TOGGLE_MODEL, RAVE_LEAD_TOGGLE,
                                     RAVE_LEAD_SET, RAVE_LEAD_SET]
    assert evs[0].extras["index"] == 1 and evs[1].extras["index"] == 1
    assert kb.last_event_msg == "RAVE lead lanes -1"
    # outside the RAVE tab nothing changes: [ ] are octave keys, v a note
    kb.mode = "PERFORMANCE"
    q += [_Ev(pg.KEYDOWN, ord("v"), mod=0x0001)]
    assert [e.type for e in kb.poll()] == ["NOTE_ON"]


def test_panel_marks_the_lead_and_still_fits_the_default_window():
    for with_status in (False, True):
        srv, vs, rave, lead = rig(lanes=2)
        if with_status:
            path = rave.status_path
            import json
            with open(path, "w") as f:
                json.dump({"nn_available": True, "sampleRate": 48000, "models":
                           {m.key: {"status": "loaded"} for m in MODELS}}, f)
            rave.reload_status()
        vs.add(0, 1, 1000)
        step(lead, ss_from({1: 0.9}))
        rows = lead.panel(rave.panel_lines)() + [("TAB  return to PERFORMANCE", "tab")]
        lead_rows = [t for t, k in rows if k in RAVE_MODEL_KINDS and t.endswith("< lead")]
        assert len(lead_rows) == 1 and "SOL ordinario" in lead_rows[0]
        assert any(t.startswith("LEAD voices ON") and "S00#1 1.00" in t for t, k in rows if k == "title")
        placed = rave_panel_layout(rows, 880, 440)
        assert len([e for e in placed if e[1] in RAVE_MODEL_KINDS]) == len(MODELS)
        assert len({e[2] for e in placed if e[1] in RAVE_MODEL_KINDS}) == 2
        assert placed[-1][0].startswith("TAB"), "the TAB line still fits"
        assert any(e[0].startswith("LEAD voices") for e in placed)
        assert any(e[0].startswith("SHIFT+model key") for e in placed)


def test_hud_and_status_lines():
    srv, vs, rave, lead = rig(lanes=2)
    vs.add(3, 7, 1000)
    step(lead, ss_from({7: 0.9}))
    assert lead.hud_line() == "LEAD on solord [S03#7 1.00  -] via time-span roles"
    assert "lanes 2/4" in lead.status_line() and "SOL ordinario" in lead.status_line()


# ── tests: shutdown and the SC contract ──────────────────────────────────────

def test_close_then_free_taps():
    srv, vs, rave, lead = rig(lanes=2)
    vs.add(0, 1, 1000); vs.add(1, 2, 1002)
    step(lead, ss_from({1: 0.9, 2: 0.3}))
    models = {l.model_node for l in lead.lanes if l.model_node is not None}
    srv.clear()
    lead.close()
    assert {a[0] for a in srv.of("/n_set") if a[1:] == ["gate", 0]} == models
    assert all(srv.ctl[tap_out_node(k)]["dry"] == 1.0 and srv.ctl[tap_out_node(k)]["send"] == 0.0
               for k in range(MAX_LANES))
    bus0, _ = srv.run({1000: 0.2, 1002: 0.3})
    assert abs(bus0 - 0.5) < 1e-12, "transparent with the voice still between the taps"
    assert srv.of("/n_free") == []
    lead.free_taps()
    frees = srv.of("/n_free")
    assert len(frees) == 1, "one message: no block ever runs a tap-out without its tap-in"
    ids = frees[0]
    outs = [tap_out_node(k) for k in range(MAX_LANES)]
    assert ids[:MAX_LANES] == outs and sorted(ids[MAX_LANES:]) == [tap_in_node(k) for k in range(MAX_LANES)]
    assert 1000 in srv.order and abs(srv.run({1000: 0.2, 1002: 0.3})[0] - 0.5) < 1e-12
    lead.free_taps()
    assert len(srv.of("/n_free")) == 1, "idempotent"


def test_scd_matches_the_python_contract():
    path = os.path.join(HERE, "blob_synth_rave_lead.scd")
    src = open(path).read()
    body = re.sub(r"/\*.*?\*/", "", src, flags=re.S)                 # drop the manual-test block
    m_in = re.search(r"SynthDef\(\\" + TAP_IN_SYNTHDEF + r",\s*\{\s*\|([^|]*)\|", body)
    m_out = re.search(r"SynthDef\(\\" + TAP_OUT_SYNTHDEF + r",\s*\{\s*\|([^|]*)\|", body)
    assert m_in and m_out
    args_in = dict(re.findall(r"(\w+)\s*=\s*([\d.]+)", m_in.group(1)))
    args_out = dict(re.findall(r"(\w+)\s*=\s*([\d.]+)", m_out.group(1)))
    assert set(args_in) == {"stash"}
    assert set(args_out) == {"stash", "leadBus", "send", "dry", "hold"}
    assert float(args_out["send"]) == 0.0 and float(args_out["dry"]) == 1.0, "defaults are transparent"
    assert float(args_out["hold"]) == rl.DRY_HOLD_S
    assert "ReplaceOut.ar(0" in body and "CheckBadValues" in body and "mix - before" in body
    assert "max(dryNow, DelayN.kr(" in body, "dry decreases wait for the model, increases do not"
    srv0, _vs, _rv, _ld = rig(lanes=1)
    spawned = [a for a in srv0.of("/s_new") if a[0] == TAP_OUT_SYNTHDEF]
    assert spawned and all(set(kv(a, 4)) == set(args_out) for a in spawned), "Python sends every control"
    assert all(kv(a, 4)["hold"] == rl.DRY_HOLD_S for a in spawned)
    assert "NN" not in body, "no nn.ar dependency in the tap file"
    # the lead models reuse the bank's \raveXfer_<key> SynthDefs: same controls
    contract = {"inBus", "out", "amp", "inGain", "pan", "gate", "fadeIn", "fadeOut"}
    rave_scd = os.path.join(HERE, "blob_synth_rave.scd")
    if os.path.isfile(rave_scd):                          # checked where the bank's .scd is alongside
        m = re.search(r"SynthDef\(name,\s*\{\s*\|([^|]*)\|", open(rave_scd).read())
        assert m and set(re.findall(r"(\w+)\s*=", m.group(1))) == contract
    srv, vs, rave, lead = rig(lanes=1)
    m = [a for a in srv.of("/s_new") if a[0].startswith("raveXfer_")][0]
    assert set(kv(m, 4)) == contract


# ── tests: main-loop wiring (audible_lava.py read as text: no cv2 / camera) ──

def test_main_loop_wiring():
    path = os.path.join(HERE, "audible_lava.py")
    if not os.path.isfile(path):
        return                                            # skipped where it is not alongside
    src = open(path).read()
    # dispatch: lead events reach the lanes, bank events still reach the bank
    start = src.index("def dispatch_controller_event(")
    end = src.index("# ── Main", start)
    import controller as C
    ns = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    exec(src[start:end], ns)
    dispatch = ns["dispatch_controller_event"]

    class Sink:
        def __init__(self, accept): self.got, self.accept, self.last_msg = [], accept, "ok"
        def handle_controller_event(self, ev): self.got.append(ev.type); return ev.type in self.accept

    class VM:
        def __init__(self): self.got = []
        def dispatch(self, ev): self.got.append(ev.type)

    vm, rave, lead = VM(), Sink({RAVE_TOGGLE_MODEL, RAVE_TOGGLE}), Sink({RAVE_LEAD_TOGGLE, RAVE_LEAD_MODEL})
    for t in (RAVE_LEAD_TOGGLE, RAVE_LEAD_MODEL, RAVE_TOGGLE_MODEL, RAVE_TOGGLE):
        dispatch(ControllerEvent(t, extras={"index": 0}), vm, None, [], rave=rave, lead=lead)
    assert lead.got == [RAVE_LEAD_TOGGLE, RAVE_LEAD_MODEL] and rave.got == [RAVE_TOGGLE_MODEL, RAVE_TOGGLE]
    assert vm.got == [], "RAVE events never reach the voice pool"
    dispatch(ControllerEvent(RAVE_LEAD_TOGGLE), vm, None, [], rave=rave, lead=None)
    assert rave.got == [RAVE_TOGGLE_MODEL, RAVE_TOGGLE] and vm.got == [], "no lead: not misrouted"
    # per frame: after process_frame and after the bank's update
    loop = src[src.index("voices.process_frame(tracked)"):]
    assert loop.index("rave.update()") < loop.index("lead.update(")
    # install after the bank, panel decorated; shutdown: close with the bank, taps freed before the split
    assert src.index("rave = rave_layer.install(") < src.index("lead = rave_lead.install(")
    assert "keyboard.enable_rave_tab(lead.panel(rave.panel_lines)" in src
    tail = src[src.index("Releasing voices..."):]
    assert tail.index("lead.close()") < tail.index("time.sleep(3.5)") < tail.index("lead.free_taps()") \
        < tail.index("rave.free_split()")
    assert "rave=rave, lead=lead)" in src and 'key == ord("l")' in src


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    passed = failed = 0
    for t in TESTS:
        try:
            t(); passed += 1; print(f"  ok   {t.__name__}")
        except Exception as exc:
            import traceback
            failed += 1; print(f"  FAIL {t.__name__}: {exc!r}")
            traceback.print_exc()
    print(f"Results: {passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
