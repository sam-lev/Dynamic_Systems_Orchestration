// blob_synth_rave_lead.scd -- Audible Lava / DSO v4.15 "RAVE lead voices"
//
// ADDITIVE. Evaluate AFTER blob_synth_rave.scd. Nothing in the other .scd
// files changes; with this file never evaluated the system runs exactly as
// v4.14 (Python's rave_lead sends /s_new for SynthDefs that then do not
// exist, and its node moves fail with a post-window line; every voice keeps
// sounding on bus 0).
//
// Load order:  blob_synth.scd -> blob_synth_hits.scd -> melody_hit.scd
//              -> blob_synth_rich.scd -> bloAb_synth_rave.scd
//              -> blob_synth_rave_lead.scd
//
// WHAT THIS FILE DOES
//
//   Builds the two nodes that bracket one LEAD LANE (rave_lead.py):
//
//     \raveLeadTapIn    copies bus 0 as it stands BEFORE the lane's voices
//                       to a private "stash" bus.
//     \raveLeadTapOut   runs AFTER the lane's voices. Bus 0 minus the stash
//                       is exactly what those voices wrote this block (Out.ar
//                       accumulates on a bus within a block). That lead
//                       signal goes, sanitised, to the lane's lead bus, where
//                       a \raveXfer_<key> node from blob_synth_rave.scd (one
//                       model instance per lane) reads it; bus 0 is rebuilt
//                       as stash + lead * dry, so the voices' own level can
//                       crossfade into their model's.
//
//   Python spawns the taps once at startup (nodes 940.., added BEFORE the
//   bank's \raveSplit 910), moves the predominant voices' nodes between a
//   lane's two taps with /n_before, and back to the head with /g_head when
//   they recede. Node argument contract:
//
//     \raveLeadTapIn    stash
//     \raveLeadTapOut   stash leadBus send dry hold
//
//   Defaults (send 0, dry 1) are transparent: a tap pair with no voice
//   between it, or with dry = 1, leaves bus 0 bit-for-bit as it was (up to
//   float rounding of the subtraction, below -140 dB).
//
// NOTES
//   * Stock UGens only (no nn.ar, no sc3-plugins).
//   * The lead copy is sanitised exactly as \raveSplit's: non-finite
//     samples -> silence, hard clip at +/-1, Limiter at 0.7. A RAVE instance
//     fed NaN / inf corrupts its cached convolution state until freed.
//   * dry and send are lagged 0.3 s (as \raveXfer_<key> lags amp), so the
//     dry/wet crossfade Python drives from the lead weight never steps.
//   * hold (s, default 0.8) is the model latency the dry side waits for
//     before it goes DOWN: buffering (~raveBufferSize / 48 k, 0.17 s at
//     8192) plus RAVE's cached-convolution delay (~0.65 s, non-causal v2).
//     Going up it does not wait. Python sends it at spawn (rave_lead.DRY_HOLD_S).
//   * Free a lane's tap-out BEFORE or WITH its tap-in, never after: a
//     tap-out without its tap-in reads an empty stash and treats the whole
//     mix as lead. Python frees all of them in one /n_free, tap-outs first.

s.waitForBoot({
    Routine({
        SynthDef(\raveLeadTapIn, { |stash = 80|
            Out.ar(stash, In.ar(0, 2));
        }).add;

        SynthDef(\raveLeadTapOut, { |stash = 80, leadBus = 82, send = 0.0, dry = 1.0, hold = 0.8|
            var mix    = In.ar(0, 2);
            var before = In.ar(stash, 2);
            var lead   = mix - before;            // the lane's voices, alone
            var safe   = lead.collect { |ch|
                Select.ar(CheckBadValues.ar(ch, 0, 0) > 0, [ch, DC.ar(0)]).clip2(1.0)
            };
            // The model's output trails its input by its latency (~0.7-0.9 s),
            // so a dry DECREASE waits that long (the wet it hands over to is
            // arriving) while an increase passes at once (the wet it replaces
            // is being cut now): max(now, delayed). No dip on entry or exit.
            var dryNow = dry.lag(0.3).clip(0, 1);
            var dryL   = max(dryNow, DelayN.kr(dryNow, 2.0, hold.clip(0, 2.0)));
            Out.ar(leadBus, Limiter.ar(safe * send.lag(0.3).clip(0, 1), 0.7, 0.01));
            ReplaceOut.ar(0, before + (lead * dryL));
        }).add;

        s.sync;
        "Audible Lava v4.15: RAVE lead taps ready (\\raveLeadTapIn, \\raveLeadTapOut)".postln;
    }).play(AppClock);
});


// ── Manual test (evaluate one block at a time; needs blob_synth_rich.scd and
//    blob_synth_rave.scd). In a live run Python owns these nodes. ──────────
/*

// one lane: taps, a voice moved between them, the organ model on its lead bus
~tIn  = Synth.tail(s, \raveLeadTapIn,  [\stash, 80]);
~tOut = Synth.after(~tIn, \raveLeadTapOut, [\stash, 80, \leadBus, 82, \send, 1, \dry, 1]);
~bg   = Synth.head(s, \mpeVoiceRich, [\freq, 110, \amp, 0.2, \cutoff, 1500]);   // stays outside
~lead = Synth.before(~tOut, \mpeVoiceRich, [\freq, 220, \amp, 0.25, \cutoff, 2400, \wave, 1.5]);
~m    = Synth.after(~tOut, \raveXfer_organ, [\inBus, 82, \amp, 0.0, \inGain, 1.0]);

// crossfade only the 220 Hz voice into the organ; the 110 Hz drone stays dry
~tOut.set(\dry, 0.3); ~m.set(\amp, 0.7);
~tOut.set(\dry, 1.0); ~m.set(\amp, 0.0);

// move the voice out again (no level step: dry is 1 by now)
~lead.moveToHead(s);

~m.set(\gate, 0); ~lead.set(\gate, 0); ~bg.set(\gate, 0);
~tOut.free; ~tIn.free;

*/
