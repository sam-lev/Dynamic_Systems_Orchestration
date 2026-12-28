#!/usr/bin/env python3
# test_palette_switch.py -- Audible Lava / DSO v4.14.1
# 'p' toggles rich <-> classic and crossfades the live sustained voices.
# No SuperCollider, camera or pygame: VoiceManager's OSC client is replaced
# by a recorder BEFORE construction, so nothing is sent to a running server
# (a real VoiceManager sends /g_freeAll 0 on construction).
#   python test_palette_switch.py   |   pytest test_palette_switch.py -v

from __future__ import annotations

import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Helpers these tests never call; stubbed only where the real module is absent.
def _stub(name, **attrs):
    try:
        __import__(name)
    except Exception:
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

class _Sched:
    def __init__(self, osc_client=None, lookahead_s=0.25, synthdef="mpeHit"):
        self.osc, self.lookahead, self.synthdef, self._sent_until = osc_client, lookahead_s, synthdef, {}
    def render(self, *a, **k):
        return []

class _Mel:
    def __init__(self, voices, profile, synthdef="melodyHit", **kw):
        self.voices, self.profile, self.synthdef = voices, profile, synthdef
        self._send = lambda addr, args: None
    def _fire(self, *a, **k):
        return None

_stub("h0_persistence", h0_peaks=lambda *a, **k: [])
_stub("background_reference", BackgroundReference=type("BR", (), {"__init__": lambda s, *a, **k: None}))
_stub("pattern_language", PatternScheduler=_Sched)
_stub("melody_rhythm", MelodyEngine=_Mel)


class Recorder:
    def __init__(self, *a, **k):
        self.msgs = []
    def send_message(self, addr, args):
        self.msgs.append((addr, list(args) if isinstance(args, (list, tuple)) else [args]))
    def __call__(self, addr, args):
        self.send_message(addr, args)
    def of(self, addr):
        return [a for ad, a in self.msgs if ad == addr]
    def clear(self):
        self.msgs = []


import voice_manager as VM                                   # noqa: E402
_REC = {}
VM.udp_client.SimpleUDPClient = lambda *a, **k: _REC.setdefault("osc", Recorder())

from voice_manager   import VoiceManager, VoiceState    # noqa: E402
from lamp_profile    import LampProfile                 # noqa: E402
import synth_palette as SP                              # noqa: E402
import palette_switch as PS                             # noqa: E402

TESTS = []
def case(fn):
    TESTS.append(fn); return fn


def blob(bid, x=200.0, y=300.0, pers=40.0):
    return types.SimpleNamespace(
        id=bid, centroid=(x, y), persistence=pers, area=3000.0, birth=180.0, death=20.0,
        direction="turning", orientation=0.1, elongation=0.2, vx=0.0, vy=0.0, speed=0.0,
        ay=0.0, d_area=0.0, d_persistence=0.0, age=40, mean_hue=160.0)


def rig_with(manager=VoiceManager, palette=SP.RICH, **kw):
    _REC.pop("osc", None)
    voices = manager(profile=LampProfile.default(), **kw)
    rec = voices.osc
    rig = SP.SynthPaletteRig(voices, voices.profile, palette=palette,
                             master=False, presound=False, send=rec)
    return voices, rig, rec


def snew_names(rec):
    return [a[0] for a in rec.of("/s_new")]


def kv(args, start):
    return {args[i]: args[i + 1] for i in range(start, len(args) - 1, 2)}


@case
def ps_01_rich_to_classic_moves_every_live_blob_voice_now():
    voices, rig, rec = rig_with()
    blobs = [blob(1, 100, 200), blob(2, 300, 500)]
    slots = [voices.spawn_for_blob(b) for b in blobs]
    voices.process_frame(blobs)
    old = {s: (voices.voice(s).sc_node, voices.voice(s).angle_node) for s in slots}
    rec.clear()
    pal, c = PS.switch_palette(rig, voices, blobs)
    assert pal.name == "classic" and rig.palette.name == "classic"
    assert c == {"moved": 2, "bass": 0, "skipped": 0}, c
    gated = {a[0] for a in rec.of("/n_set") if a[1:] == ["gate", 0]}
    for s in slots:
        v = voices.voice(s)
        assert set(old[s]) <= gated, "old main node and pad fade out"
        assert v.sc_node not in old[s] and v.state == VoiceState.BLOB_ONLY and v.blob_id in (1, 2)
    names = snew_names(rec)
    assert names.count("mpeVoice") == 2 and names.count("blobAngle") == 2
    assert not any("Strike" in n for n in names), "no birth strike on a palette switch"
    assert not any(n.endswith("Rich") for n in names)


@case
def ps_02_new_node_starts_from_the_voice_state_and_fades_in():
    voices, rig, rec = rig_with()
    b = blob(1)
    s = voices.spawn_for_blob(b)
    for _ in range(30):
        voices.process_frame([b])
    v = voices.voice(s)
    rec.clear()
    PS.switch_palette(rig, voices, [b])
    a = [x for x in rec.of("/s_new") if x[0] == "mpeVoice"][0]
    d = kv(a, 4)
    assert a[1] == v.sc_node and d["gate"] == 1
    assert abs(d["freq"] - v.synth.c_freq) < 1e-6 and abs(d["amp"] - v.synth.c_amp) < 1e-6
    assert abs(d["attack"] - v.synth.c_attack) < 1e-6 and d["attack"] >= 1.0, "crossfades on its attack"


@case
def ps_03_back_to_rich_and_node_ids_never_repeat():
    voices, rig, rec = rig_with()
    bl = [blob(1), blob(2, 50, 600)]
    for b in bl:
        voices.spawn_for_blob(b)
    for _ in range(3):
        PS.switch_palette(rig, voices, bl)
    assert rig.palette.name == "classic"
    PS.switch_palette(rig, voices, bl)
    assert rig.palette.name == "rich"
    ids = [a[1] for a in rec.of("/s_new")]
    assert len(ids) == len(set(ids)), "a node id was reused"
    rec.clear()
    PS.switch_palette(rig, voices, bl)
    assert snew_names(rec).count("mpeVoice") == 2
    PS.switch_palette(rig, voices, bl)
    assert [n for n in snew_names(rec) if n.startswith("mpeVoice")][-2:] == ["mpeVoiceRich"] * 2


@case
def ps_04_bass_stutter_voices_move_to_the_other_bass():
    voices, rig, rec = rig_with()
    b = blob(1, 200, 650)
    s = voices.spawn_for_blob(b)
    v = voices.voice(s)
    voices._switch_to_bass_stutter(v, b)
    assert v.synth_kind == "bass"
    old = v.sc_node
    rec.clear()
    _p, c = PS.switch_palette(rig, voices, [b])
    assert c["moved"] == 1 and c["bass"] == 1
    assert [old, "gate", 0] in rec.of("/n_set")
    assert snew_names(rec) == ["bassStutter"] and v.synth_kind == "bass"


@case
def ps_05_zombies_merges_orphans_and_idle_slots_are_left_alone():
    voices, rig, rec = rig_with()
    bl = [blob(i, 60 * i, 100 + 60 * i) for i in range(1, 5)]
    slots = [voices.spawn_for_blob(b) for b in bl]
    voices.zombify(slots[0])                                     # fading out
    voices._pending_merge_release[slots[1]] = time.time()        # merge fade-out
    tracked = [bl[2]]                                            # bl[3] not tracked this frame
    rec.clear()
    _p, c = PS.switch_palette(rig, voices, tracked)
    assert c == {"moved": 1, "bass": 0, "skipped": 2}, c         # zombie not counted
    assert snew_names(rec) == ["mpeVoice", "blobAngle"]
    touched = {a[0] for a in rec.of("/n_set")}
    for s in (slots[0], slots[1], slots[3]):
        assert voices.voice(s).sc_node not in touched


@case
def ps_06_keyboard_voices_keep_their_gate():
    voices, rig, rec = rig_with()
    s_quiet = voices.create_empty()                      # present, silent (gate 0)
    voices.note_on(5, 60, 100)                            # sounding keyboard voice in slot 5
    rec.clear()
    _p, c = PS.switch_palette(rig, voices, [])
    assert c["moved"] == 2
    news = {a[1]: kv(a, 4) for a in rec.of("/s_new")}
    assert news[voices.voice(s_quiet).sc_node]["gate"] == 0
    assert news[voices.voice(s_quiet).sc_node]["amp"] == 0.0
    assert news[voices.voice(5).sc_node]["gate"] == 1
    assert "blobAngle" not in snew_names(rec), "no blob pad for keyboard voices"
    # released after playing -> re-spawned silent too
    voices.note_off(5, 60)
    rec.clear()
    PS.switch_palette(rig, voices, [])
    news = {a[1]: kv(a, 4) for a in rec.of("/s_new")}
    assert news[voices.voice(5).sc_node]["gate"] == 0


@case
def ps_07_works_with_the_v412_continuity_voice_manager():
    import voice_continuity as VC
    voices, rig, rec = rig_with(VC.ContinuityVoiceManager, amp_floor_frac=0.4)
    b = blob(1)
    voices.spawn_continuing(b)
    rec.clear()
    _p, c = PS.switch_palette(rig, voices, [b])
    assert c["moved"] == 1 and snew_names(rec) == ["mpeVoice", "blobAngle"]


@case
def ps_08_hits_melody_and_extras_follow_the_palette_as_before():
    voices, rig, rec = rig_with()
    assert rig.extras is not None and voices.mpe_synthdef == "mpeVoiceRich"
    PS.switch_palette(rig, voices, [])
    assert rig.extras is None
    assert (voices.mpe_synthdef, voices.angle_synthdef, voices.strike_synthdef,
            voices.bass_synthdef) == ("mpeVoice", "blobAngle", "blobStrike", "bassStutter")
    PS.switch_palette(rig, voices, [])
    assert rig.extras is not None and voices.strike_synthdef == "blobStrikeRich"


@case
def ps_09_setting_the_current_palette_is_a_no_op():
    voices, rig, rec = rig_with()
    voices.spawn_for_blob(blob(1))
    rec.clear()
    pal, c = PS.switch_palette(rig, voices, [blob(1)], palette="rich")
    assert pal.name == "rich" and c["moved"] == 0 and rec.msgs == []


@case
def ps_10_main_loop_wires_p_and_k():
    path = os.path.join(HERE, "audible_lava.py")
    if not os.path.isfile(path):
        return
    src = open(path).read()
    assert 'key == ord("p")' in src and "palette_switch.switch_palette(rig, voices, tracked)" in src
    assert 'key == ord("k")' in src and "rig.master.respawn()" in src
    assert "k=space-respawn  p=palette" in src
    assert src.count('key == ord("p")') == 1 and src.count('key == ord("k")') == 1


@case
def ps_11_describe_line():
    line = PS.describe(SP.CLASSIC, {"moved": 3, "bass": 1, "skipped": 2})
    assert "classic" in line and "3 sustained" in line and "(1 bass)" in line and "2 fading" in line


try:
    import pytest

    @pytest.mark.parametrize("fn", TESTS, ids=lambda f: f.__name__)
    def test_case(fn):
        fn()
except ImportError:
    pass


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1; print(f"FAIL  {fn.__name__}\n      {e}")
        except Exception as e:
            import traceback; traceback.print_exc()
            failed += 1; print(f"ERR   {fn.__name__}\n      {type(e).__name__}: {e}")
    print(f"\n{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
