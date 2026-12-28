# palette_switch.py -- Audible Lava / DSO v4.14.1 "p switches the whole palette"
#
# Additive. Nothing in voice_manager.py or synth_palette.py changes; this file
# only calls methods they already have.
#
# 'p' on the video window has toggled rich <-> classic since v4.10.4
# (SynthPaletteRig.toggle_palette). That switch re-points every SynthDef name
# at once, so hits, paired head voices and melody notes change on their next
# onset. A SUSTAINED voice, though, only picked up the new name when its slot
# next spawned a node (a birth, a bass-stutter entry or exit, a resurrection).
# Since v4.12/v4.13 a still blob keeps one voice for its whole life, so its
# drone could stay on the old palette for minutes: after 'p' you heard new
# hits over old drones.
#
# switch_palette() does the v4.10.4 toggle and then moves every live voice
# across now, using the same two VoiceManager primitives the bass-stutter
# switch already uses for click-free node changes:
#
#   _gate_current_nodes(v)   gate 0 on the slot's main node and its \blobAngle
#                            pad: they fade out on their own release and free
#                            themselves; the slot keeps its identity, blob and
#                            synth state
#   _send_spawn(v, blob, fire_strike=False)
#                            a new main node (+ pad for a blob voice) on the
#                            new palette's SynthDef, from the voice's CURRENT
#                            smoothed state, fading in on its attack. No birth
#                            strike: the voice is not new.
#   _send_bass_spawn(v, blob) the same for a slot in bass-stutter mode
#
# So every drone crossfades into the other palette over its own attack and
# release (1.5-5 s), with no click and no strike.
#
# Left alone (each switches by itself shortly, or has nothing to switch):
#   zombies        fading out; freed within zombie_window (4 s)
#   merge fade-outs fading out; freed within merge_release_max_secs (3 s)
#   a bound voice whose blob is not in this frame's tracked list
#                  (orphan clock running): it is zombified or respawned soon
#   idle slots
# Unchanged by 'p', as in v4.10.4: the master space (\lavaMaster serves both
# palettes) and the pre-sound pads (their node ids are fixed, so respawning
# them while the old ones release would collide).
#
# Switching TO rich needs blob_synth_rich.scd evaluated in SuperCollider, as
# at startup; otherwise the new nodes fail with "SynthDef not found" in the
# post window and those voices are silent until you switch back.
#
# Tests: test_palette_switch.py (no SuperCollider, camera or pygame).

from __future__ import annotations

from typing import Dict, Tuple

from voice_manager import VoiceState


def migrate_live_voices(voices, tracked) -> Dict[str, int]:
    """Re-spawn every live sustained voice on the SynthDef names the
    VoiceManager currently holds (set them first, e.g. with
    SynthPaletteRig.set_palette). Returns counts:
    moved (all re-spawned), bass (of which bass-stutter), skipped."""
    by_id = {b.id: b for b in (tracked or [])}
    pending = getattr(voices, "_pending_merge_release", {}) or {}
    out = {"moved": 0, "bass": 0, "skipped": 0}
    for v in voices.voices_by_slot:
        if v.sc_node is None or v.state in (VoiceState.IDLE, VoiceState.ZOMBIE):
            continue
        if v.slot_id in pending:
            out["skipped"] += 1                     # merge fade-out: let it finish
            continue
        blob = None
        if v.state in (VoiceState.BLOB_ONLY, VoiceState.HYBRID):
            blob = by_id.get(v.blob_id) if v.blob_id is not None else None
            if blob is None:
                out["skipped"] += 1                 # orphan clock running
                continue
        if v.synth_kind == "bass":
            if blob is None:
                out["skipped"] += 1
                continue
            voices._gate_current_nodes(v)
            voices._send_bass_spawn(v, blob)
            out["bass"] += 1
        else:
            # A blob voice always sounds. A keyboard-only voice sounds only if
            # it has been played and not released: create_empty() sets
            # synth.gate = 1 but spawns its node silent (gate 0) until the
            # first NOTE_ON, and note_off() sets synth.gate = 0. A silent one
            # is re-spawned silent, present for editing / the next note.
            if blob is not None:
                gate = 1
            else:
                gate = 1 if (int(v.synth.gate) and float(v.last_played_at) > 0.0) else 0
            voices._gate_current_nodes(v)
            voices._send_spawn(v, blob=blob, fire_strike=False, gate=gate)
        out["moved"] += 1
    return out


def switch_palette(rig, voices, tracked, palette=None) -> Tuple[object, Dict[str, int]]:
    """'p': toggle (or set) the palette, then move the live voices across.
    Returns (new Palette, migrate counts)."""
    before = rig.palette.name
    pal = rig.toggle_palette() if palette is None else rig.set_palette(palette)
    if pal.name == before:
        return pal, {"moved": 0, "bass": 0, "skipped": 0}
    return pal, migrate_live_voices(voices, tracked)


def describe(pal, counts: Dict[str, int]) -> str:
    """One console line for the main loop."""
    n, b, s = counts.get("moved", 0), counts.get("bass", 0), counts.get("skipped", 0)
    parts = [f"[Synth] palette -> {pal.name}: {n} sustained voice(s) crossfading now"
             + (f" ({b} bass)" if b else "")]
    if s:
        parts.append(f"{s} fading/orphaned left as they are")
    parts.append("hits / melody switch on their next note")
    return ";  ".join(parts)
