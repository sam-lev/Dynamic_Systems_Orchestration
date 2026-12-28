# test_v416_fixes.py -- Audible Lava / DSO v4.16
#
# The three groups of fixes in v4.16, plus the role wiring:
#   1. grouping   the beam could freeze for good (age-banded pruning), the
#                 hazard is vectorised, and a boundary the decoder MOVES is a
#                 re-placement, not a new boundary
#   2. schema     bias inputs are this frame's tension and the 0-1 ambiguity,
#                 and the lexicon clamps them
#   3. settings   meter.temperature (via meter confidence -> elastic pull),
#                 content_fit (sounding pitch classes from the voices),
#                 density ceiling (caps expected ornamental hits per bar),
#                 roles.init (newcomer ramp), per-role temperature
#   4. roles      grouping role weights lifecycle cues; prolongation role
#                 adds a baseline-neutral erraticness term; roles.govern
#
# No SuperCollider, camera or pygame.
# Run: python test_v416_fixes.py  |  pytest test_v416_fixes.py -v

import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("/mnt/project", HERE):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import hazard_grouping as HG                                      # noqa: E402
import score_governor as SG                                       # noqa: E402
import schema_lexicon as SL                                       # noqa: E402
from pattern_language import Span                                 # noqa: E402

TESTS = []
def test(fn):
    TESTS.append(fn); return fn

DT = 1.0 / 15.0


# ── helpers ──────────────────────────────────────────────────────────────────

def ar1_run(seed, prior, age_bands=True, minutes=10.0, bursts=False):
    """The made-up activity of the freeze report: the grouping rule sum is an
    AR(1) process (rho 0.9, unit variance), optionally with a 1 s burst at
    exponential intervals (mean 40 s). Returns (fired times, module)."""
    rng = np.random.default_rng(seed)
    m = HG.HazardGroupingModule(weights=None, age_bands=age_bands)
    m.intervals.prior_mean = float(prior)
    x, t, seq = 0.0, 0.0, {"v": 0.0}
    m.raw_score = lambda ev: seq["v"]
    nxt, until, fired = rng.exponential(40.0), -1.0, []
    for _ in range(int(minutes * 60 * 15)):
        t += DT
        x = 0.9 * x + math.sqrt(0.19) * rng.normal()
        v = x
        if bursts:
            if t >= nxt:
                until, nxt = t + 1.0, t + rng.exponential(40.0)
            if t < until:
                v += 3.0
        seq["v"] = v
        if m.update({}, DT).fired:
            fired.append(t)
    return fired, m, t


def max_gap(fired, t_end):
    return float(np.diff([0.0] + list(fired) + [t_end]).max())


def ev(**kw):
    base = dict(t=0.0, dt=DT, since_boundary=10.0, since_event=1.0, phrase_mean_len=25.0,
                ke_z=0.0, occ_z=0.0, flux_z=0.0, coh_z=0.0, pairvar_z=0.0, collin_event=0.0,
                com_cross=0.0, bocpd_max=0.0, cond_entropy_z=0.0, wdiag_z=0.0,
                saddle_strength=0.0, n_cues=0.0, count_z=0.0)
    base.update(kw)
    return base


QUIET = ev()
LOUD = ev(ke_z=3.5, occ_z=3.0, flux_z=2.5, bocpd_max=0.8, saddle_strength=0.7, n_cues=4.0)


def governor(tag, **weights):
    path = f"/tmp/_v416_{tag}.json"
    if os.path.exists(path):
        os.remove(path)
    g = SG.ScoreGovernor(320, 240, weights_path=path, runtime_path=f"/tmp/_v416_{tag}r.json",
                         log_path=f"/tmp/_v416_{tag}l.txt", fps=15)
    for k, v in weights.items():
        g.weights.set(k, v)
        if k == "meter.temperature":
            g.meter.temperature = float(v)
    return g


class B:
    def __init__(self, i, centroid, area, persistence=40.0, vy=0.0, birth=150.0):
        self.id = i; self.centroid = centroid; self.area = area
        self.birth = birth; self.death = 20.0; self.persistence = persistence
        self.vx = 0.0; self.vy = vy; self.speed = abs(vy); self.ay = 0.0
        self.direction = "rising" if vy < 0 else "falling"; self.age = 0
        self.d_area = 0.0; self.d_persistence = 0.0; self.elongation = 2.0
        self.score_freq_hz = 0.0


def blobs_at(f, n, fps=15.0, ids=None):
    t = f / fps
    out = []
    for j, i in enumerate(ids if ids is not None else range(n)):
        per = 9.0 + 2 * j
        y = 120 + 80 * math.sin(2 * math.pi * t / per + j)
        vy = 80 * 2 * math.pi / per * math.cos(2 * math.pi * t / per + j) / fps
        out.append(B(i, (40 + 45 * j, y), 2000 + 700 * j, persistence=40 + 8 * j, vy=vy,
                     birth=160 + 8 * j))
    return out


# ── 1. grouping ──────────────────────────────────────────────────────────────

@test
def g16_01_vectorised_hazard_matches_scipy_stats():
    from scipy.stats import gamma
    for prior, n_obs, iv in ((25.0, 0, 0.0), (25.0, 60, 9.0), (9.0, 300, 0.4), (40.0, 30, 55.0)):
        m = HG.GammaIntervalModel(prior_mean=prior)
        for _ in range(n_obs):
            m.observe(iv)
        k, th, cap = m.shape, m.scale, m.hazard_rate_cap
        taus = np.array([0.0, 0.05, 0.3, 1.0, 4.0, 8.0, 20.0, 45.0, 120.0, 1e4, 1e7])
        got = m.hazard_rates(taus)
        for tau, h in zip(taus, got):
            sf, pdf = gamma.sf(tau, a=k, scale=th), gamma.pdf(tau, a=k, scale=th)
            ref = cap if sf <= 1e-9 else min(pdf / sf, cap)
            assert abs(h - ref) <= 1e-9 * max(ref, 1e-12) + 1e-15, (prior, n_obs, tau, h, ref)
            assert abs(m.hazard_rate(tau) - ref) <= 1e-9 * max(ref, 1e-12) + 1e-15
        assert np.allclose(m.hazards(taus, DT), [m.hazard(t, DT) for t in taus], rtol=1e-12, atol=0)


@test
def g16_02_beam_keeps_the_best_hypothesis_in_every_age_band():
    m = HG.HazardGroupingModule(weights=None)
    n_bands = len(m.AGE_BAND_EDGES_S) + 1
    churn = lambda f: LOUD if (f // 60) % 5 == 0 else QUIET
    for f in range(15 * 240):
        d = m.update(churn(f), DT)
        ages = [m.t - h.t0 for h in m.beam]
        assert len(m.beam) <= m.beam_size + n_bands, len(m.beam)
        assert min(ages) < m.AGE_BAND_EDGES_S[0], "the youngest band is always represented"
        lp = [h.logp for h in m.beam]
        assert lp == sorted(lp, reverse=True) and abs(lp[0]) < 1e-9
        assert len({round(h.t0 / m.DEDUPE_S) for h in m.beam}) == len(m.beam), "one hypothesis per 250 ms"
    assert d.n_hyp == len(m.beam) and m.state()["age_bands"] is True


@test
def g16_03_freeze_reproduced_without_age_bands_and_gone_with_them():
    """The reported failure. Seeds that froze the v4.15 beam: with age bands
    switched off at least one run has no boundary for 150 s or more; with
    them on no run has a gap anywhere near that."""
    off_gaps, on_gaps = [], []
    for seed in (1009, 1053, 1083):
        f_off, _, t = ar1_run(seed, 9.0, age_bands=False)
        f_on, m, t = ar1_run(seed, 9.0, age_bands=True)
        off_gaps.append(max_gap(f_off, t)); on_gaps.append(max_gap(f_on, t))
        assert m.age_bands and len(f_on) >= 20, f"seed {seed}: only {len(f_on)} boundaries"
    assert max(off_gaps) >= 150.0, f"freeze not reproduced with age bands off: gaps {off_gaps}"
    assert max(on_gaps) < 60.0, f"age-banded beam still left a {max(on_gaps):.0f} s gap"


@test
def g16_04_prior_25_runs_with_bursts_never_stall():
    for seed in (1032, 1069):
        fired, m, t = ar1_run(seed, 25.0, bursts=True, minutes=15.0)
        assert max_gap(fired, t) < 90.0, f"seed {seed}: {max_gap(fired, t):.0f} s without a boundary"
        assert 1.0 <= len(fired) / 15.0 <= 6.0, f"{len(fired) / 15.0:.2f} boundaries/min"


@test
def g16_05_a_moved_boundary_is_a_replacement_not_a_new_boundary():
    """Steady churn (1 s of strong evidence every 3 s): an unfrozen decoder
    keeps sliding the latest boundary onto the newest burst. Those slides
    are re-placements; a new boundary fires only once the boundary has moved
    a phrase floor away from where it fired."""
    m = HG.HazardGroupingModule(weights=None, seed=4)
    placed = []
    for f in range(15 * 600):
        if m.update(LOUD if (f // 15) % 3 == 0 else QUIET, DT).fired:
            placed.append(m.last_boundary_t)
    iv = np.diff([0.0] + placed)
    assert m.n_replacements > 20, f"only {m.n_replacements} re-placements under churn"
    assert len(placed) / 10.0 <= 60.0 / m.intervals.mean_floor + 0.5, f"{len(placed) / 10.0:.1f}/min"
    assert iv.min() >= 0.5 * m.intervals.mean_floor, f"a {iv.min():.1f} s phrase fired"
    assert m.state()["n_replacements"] == m.n_replacements


@test
def g16_06_age_bands_switch_reads_the_weights_file():
    from preference_rules import WeightStore
    path = "/tmp/_v416_ab.json"
    with open(path, "w") as f:
        f.write('{"grouping": {"age_bands": 0}}')
    m = HG.HazardGroupingModule(weights=WeightStore(path, "/tmp/_v416_abr.json", "/tmp/_v416_abl.txt"))
    assert m.age_bands is False
    m.set_weight("age_bands", 1.0)
    assert m.age_bands is True
    assert "age_bands" not in SG.DEFAULT_WEIGHTS["grouping"], "must not become a default key (hg_11)"


# ── 2. schema ────────────────────────────────────────────────────────────────

@test
def s16_01_bias_never_goes_negative_whatever_it_is_given():
    for amb in (0.0, 0.5, 1.4, 3.0, 7.0, -2.0):
        for ten in (-1.0, 0.0, 0.7, 2.0):
            m = SL.SchemaMarkov()
            m.bias_from_state(ten, amb, ["merge", "boundary"])
            for row in m.table.values():
                assert min(row.values()) >= 0.0 and abs(sum(row.values()) - 1.0) < 1e-9
    m = SL.SchemaMarkov()
    m.bias_from_state(0.3, 3.0)                    # bits, the old governor's input
    assert m.table["prinner"]["plateau"] > 0.0, "plateau must stay reachable"
    m.bias("sparse", -5.0)                         # a negative factor is treated as 0
    assert all(v >= 0.0 for row in m.table.values() for v in row.values())


@test
def s16_02_governor_passes_this_frames_tension_and_normalised_ambiguity():
    g = governor("schema")
    seen = []
    orig = g.schema.bias_from_state
    g.schema.bias_from_state = lambda t, a, e=(): (seen.append((t, a)), orig(t, a, e))[1]
    real_update = g.grouping.update
    def forced(evd, dt, _f=[0]):
        d = real_update(evd, dt)
        _f[0] += 1
        if _f[0] in (200, 400, 600):
            d.fired, d.strength = True, 0.8
        return d
    g.grouping.update = forced
    states = []
    for f in range(620):
        s = g.update(blobs_at(f, 4), DT)
        if s.boundary:
            states.append(s)
    assert len(seen) == len(states) >= 3
    for (t, a), s in zip(seen, states):
        assert 0.0 <= a <= 1.0 and abs(a - s.ambiguity) < 1e-12, (a, s.ambiguity)
        assert abs(t - s.tension) < 1e-12, "schema must see THIS frame's tension"
    assert any(s.summary.cond_entropy > 1.4 for s in states), \
        "fixture should exercise the old failure (raw entropy above 1.4 bits)"


# ── 3. settings that did nothing ─────────────────────────────────────────────

def _elastic_run(tag, n_frames=600, **w):
    g = governor(tag, **w)
    out = []
    for f in range(n_frames):
        s = g.update(blobs_at(f, 4), DT)
        out.append((s.elastic, s.meter_confidence))
    return np.array(out)


@test
def m16_01_meter_temperature_now_changes_the_elastic_pull():
    sharp = _elastic_run("mT02", **{"meter.temperature": 0.2})
    flat = _elastic_run("mT5", **{"meter.temperature": 5.0})
    assert sharp[:, 1].mean() > flat[:, 1].mean() + 0.3, (sharp[:, 1].mean(), flat[:, 1].mean())
    assert sharp[:, 0].mean() > flat[:, 0].mean() + 0.05, "an unsure meter must pull to the grid less"
    assert np.all((sharp[:, 1] >= 0) & (sharp[:, 1] <= 1))
    a = _elastic_run("mT02p0", **{"meter.temperature": 0.2, "meter.confidence_pull": 0.0})
    b = _elastic_run("mT5p0", **{"meter.temperature": 5.0, "meter.confidence_pull": 0.0})
    assert np.allclose(a[:, 0], b[:, 0]), "confidence_pull 0 restores the v4.15 pull"


@test
def h16_01_content_fit_weighted_form():
    fit = next(r for r in SG.RuleRegistry.rules("harmony") if r.name == "content_fit")
    c_maj = {"pcs": (0, 4, 7)}
    assert fit({"sounding_pcs": []}, c_maj) == 0.6, "no information -> neutral"
    assert abs(fit({"sounding_pc_weights": {0: 1.0, 4: 1.0}}, c_maj) - 1.0) < 1e-12
    assert abs(fit({"sounding_pc_weights": {1: 3.0, 0: 1.0}}, c_maj) - (0.3 + 0.7 * 0.25)) < 1e-12
    assert abs(fit({"sounding_pcs": [0, 1]}, c_maj) - 0.65) < 1e-12, "list fallback unchanged"


@test
def h16_02_governor_feeds_what_the_voices_sounded():
    g = governor("pcs")
    caught = []
    real = g.harmony.update
    g.harmony.update = lambda e: (caught.append(e), real(e))[1]
    freqs = [261.63, 329.63, 392.0, 466.16]          # C E G Bb
    for f in range(240):
        bl = blobs_at(f, 4)
        for b, fr in zip(bl, freqs):
            b.score_freq_hz = fr
        hw = {k: v for k, v in g.roles.get("harmony", {}).items()}   # last frame's roles
        g.update(bl, DT)
    w = caught[-1]["sounding_pc_weights"]
    assert set(w) == {0, 4, 7, 10}, w
    share = {pc: len(hw) * hw[str(i)] for i, pc in enumerate((0, 4, 7, 10))}
    for pc in w:
        assert abs(w[pc] - share[pc]) < 1e-9, "weight = blob's harmony role share"
    g.weights.set("roles.govern", 0.0)
    bl = blobs_at(240, 4)
    for b, fr in zip(bl, freqs):
        b.score_freq_hz = fr
    g.update(bl, DT)
    assert set(caught[-1]["sounding_pc_weights"].values()) == {1.0}


@test
def d16_01_expected_hits_per_bar_matches_the_pattern():
    from pattern_language import euclid, apply_spec
    for k, n, bpb, spec in ((3, 8, 4, []), (5, 12, 3, [("slow", 12 / 3)]),
                            (4, 8, 4, [("degrade", 0.3, 7), ("slow", 2.0)]),
                            (3, 6, 2, [("slow", 3.0), ("ply", 2), ("fast", 2)])):
        pat = apply_spec(euclid(k, n), spec)
        bars = 64
        stretch = next((t[1] for t in spec if t[0] == "slow"), 1.0)
        measured = len(pat.query(Span(0, bars))) / bars
        expected = SG.ScoreGovernor.expected_hits_per_bar(k, n, spec, bpb)
        if not any(t[0] == "slow" for t in spec):
            expected *= n / bpb                        # no stretch: one cycle is one bar
        assert abs(measured - expected) <= 0.15 * expected + 0.05, (k, n, spec, measured, expected)


@test
def d16_02_density_ceiling_caps_expected_ornamental_hits():
    def hits(cap_on):
        g = governor(f"dens{int(cap_on)}", **{"patterns.density_cap": 1.0 if cap_on else 0.0})
        for f in range(90):
            g.update(blobs_at(f, 12), DT)
        g.state.density_ceiling = 3
        bl = blobs_at(90, 12)
        for b in bl:                                   # non-12-TET, so paired hits are identifiable
            b.score_freq_hz = 197.3 * (1.0731 ** b.id)
        paired_f = [b.score_freq_hz / 2.0 for b in bl]
        orn, now = 0, g.t
        for _ in range(int(15 * 40)):
            now += DT
            orn += len([1 for _, a in g.tick_patterns(bl, voice_of=lambda b: b, now_s=now)
                        if not any(abs(a[a.index("freq") + 1] - pf) < 1e-6 for pf in paired_f)])
        bars = 40.0 / (g.state.period_s * g.state.beats_per_bar)
        return orn / bars, g.last_density
    on, dens = hits(True)
    off, _ = hits(False)
    assert dens["extra_degrade"] > 0.3 and dens["ceiling"] == 3.0
    assert off > on * 1.5, f"cap barely changed the hit count: off {off:.1f}, on {on:.1f}"
    assert on <= 3.0 * 1.3, f"{on:.1f} ornamental hits per bar with a ceiling of 3"


@test
def r16_01_per_role_temperature_overrides_the_global_one():
    a = governor("rtA")
    b = governor("rtB", **{"roles.temperatures.meter": 0.05})
    for f in range(240):
        a.update(blobs_at(f, 5), DT); b.update(blobs_at(f, 5), DT)
    assert b.role_temperature("meter") == 0.05 and b.role_temperature("timespan") == 0.6
    assert max(b.roles["meter"].values()) > max(a.roles["meter"].values()) + 0.2
    for k in a.roles["timespan"]:
        assert abs(a.roles["timespan"][k] - b.roles["timespan"].get(k, -1)) < 1e-9
    assert b.runtime_state()["role_temperatures"]["meter"] == 0.05
    from rave_lead import RaveLeadLanes
    stub = types.SimpleNamespace(voices=types.SimpleNamespace(score_governor=b))
    b.weights.set("roles.temperatures.timespan", 0.33)
    assert RaveLeadLanes._gov_temperature(stub) == 0.33, "the lead lanes invert with the time-span temperature"


@test
def r16_02_roles_init_ramps_a_newcomer_in():
    def newcomer_weight(init, at_s):
        g = governor(f"init{init}", **{"roles.init.timespan": init, "roles.init_secs": 3.0})
        for f in range(150):
            g.update(blobs_at(f, 3), DT)
        w = []
        for f in range(150, 150 + int(15 * 6)):
            g.update(blobs_at(f, 4, ids=[0, 1, 2, 7]), DT)
            w.append(g.roles["timespan"].get("7", 0.0))
        return w[int(at_s * 15) - 1]
    early_full, early_ramp = newcomer_weight(1.0, 0.5), newcomer_weight(0.1, 0.5)
    late_full, late_ramp = newcomer_weight(1.0, 5.5), newcomer_weight(0.1, 5.5)
    assert early_ramp < 0.8 * early_full, (early_ramp, early_full)
    assert abs(late_ramp - late_full) < 0.15 * late_full, (late_ramp, late_full)


# ── 4. roles that now govern ─────────────────────────────────────────────────

@test
def r16_03_lifecycle_cue_is_weighted_by_the_grouping_role():
    g = governor("cue")
    g.roles = {"grouping": {"1": 0.7, "2": 0.1, "3": 0.1, "sys:tree": 0.1}}
    assert g.lifecycle_cue([]) == 0.0
    assert abs(g.lifecycle_cue([("death", 2)]) - 0.4) < 1e-12, "leaf-level blob counts partly"
    assert g.lifecycle_cue([("death", 1)]) == 1.0, "root-level blob counts fully"
    assert g.lifecycle_cue([("death", 99)]) == 1.0, "unknown blob counts fully"
    assert g.lifecycle_cue([("death", 2), ("merge", 1, 3)]) == 1.0, "strongest event wins"
    g.weights.set("roles.govern", 0.0)
    assert g.lifecycle_cue([("death", 2)]) == 1.0, "govern 0 restores the all-or-nothing cue"
    g.weights.set("roles.govern", 0.5)
    assert abs(g.lifecycle_cue([("death", 2)]) - 0.7) < 1e-12


@test
def r16_04_erratic_term_is_baseline_neutral():
    def tension(govern):
        g = governor(f"err{govern}", **{"roles.govern": govern})
        out, dev = [], []
        for f in range(15 * 120):
            bl = blobs_at(f, 5)
            if (f // 300) % 2:                          # alternate regular / jittery motion
                for b in bl:
                    b.centroid = (b.centroid[0], b.centroid[1] + 25 * math.sin(f * 1.7 + b.id * 3.1))
            s = g.update(bl, DT)
            out.append(s.tension); dev.append(s.erratic_dev)
        return np.array(out[300:]), np.array(dev[300:])
    on, dev = tension(1.0)
    off, _ = tension(0.0)
    assert abs(on.mean() - off.mean()) < 0.03, f"mean tension moved {on.mean() - off.mean():+.3f}"
    assert np.abs(on - off).max() > 0.005, "prolongation role had no effect on tension"
    assert np.abs(dev).max() > 0.1 and abs(dev.mean()) < 0.25


@test
def e16_01_edit_surface_reaches_the_new_settings():
    from controller import ControllerEvent, SET_PARAM, EDIT_FAMILIES, EDIT_STEP_FINE, PARAM_DOCS
    new = ("gov.roles.govern", "gov.roles.init_secs", "gov.meter.temperature",
           "gov.meter.confidence_pull", "gov.prolongation.rules.erratic", "gov.patterns.density_cap")
    for p in new:
        assert p in EDIT_FAMILIES["gov"] and p in EDIT_STEP_FINE and p in PARAM_DOCS, p
    g = governor("edit")
    g.update(blobs_at(0, 3), DT)
    e = lambda p, v, **x: g.handle_controller_event(ControllerEvent(SET_PARAM, param=p, value=v, extras=x))
    assert e("gov.roles.govern", 3.0) and g.roles_govern() == 1.0, "govern clamps to [0, 1]"
    assert e("gov.roles.govern", -0.4, relative=True) and abs(g.roles_govern() - 0.6) < 1e-9
    assert e("gov.meter.temperature", 2.5) and g.meter.temperature == 2.5
    assert e("gov.meter.confidence_pull", 7.0) and g.weights.get("meter.confidence_pull", -1) == 1.0
    assert e("gov.patterns.density_cap", None, reset=True) and g.weights.get("patterns.density_cap", -1) == 1.0
    assert e("gov.roles.temperatures.meter", 0.0) and g.role_temperature("meter") == 0.05, \
        "per-role temperature uses the temperature bounds"
    assert e("gov.roles.temperatures.meter", None, reset=True) and g.role_temperature("meter") == 0.6
    assert SG.DEFAULT_WEIGHTS["_version"] == 3


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn(); print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1; print(f"FAIL  {fn.__name__}\n      {e}")
        except Exception as e:
            failed += 1; print(f"ERR   {fn.__name__}\n      {type(e).__name__}: {e}")
    print(f"\n{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
