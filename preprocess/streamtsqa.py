import csv
import json
import os
import random

from . import chains
from .clues.clues import DOMAINS, pattern_phrase
from .clues.patterns import analyze_segment, gates_fire, pattern_determinant
from .config import LOCAL_DATA, OUTPUT_DIR, PATTERN_CATEGORY, PATTERNS, ROOT, fill, load_config
from .sources.prediction import build_prediction
from .sources.reasoning import build_reasoning
from .sources.streams import synthesize_component

_TEMPLATES = load_config("qa_templates.json")

SCALE_ROOT = ROOT

OUT_DIR = os.path.join(LOCAL_DATA, "STREAMTSQA-109K")
SITE_ASSETS = os.path.join(LOCAL_DATA, "STREAMTSQA-109K", "viewer", "assets")

SEED = 20261011
VIEWER_SAMPLE_SIZE = 2341
TARGET_EPISODES = 43_000


def resample_viewer_items(items, by_task, sample_size=VIEWER_SAMPLE_SIZE):
    """Keep a representative viewer sample whose task mix matches the paper."""
    tasks = ("understanding", "reasoning", "prediction")
    total = sum(by_task.get(task, 0) for task in tasks) or 1
    targets = {}
    assigned = 0
    for i, task in enumerate(tasks):
        if i == len(tasks) - 1:
            targets[task] = max(0, sample_size - assigned)
        else:
            targets[task] = round(sample_size * by_task.get(task, 0) / total)
            assigned += targets[task]
    grouped = {task: [] for task in tasks}
    for item in items:
        grouped[item["task"]].append(item)
    sampled = []
    stream_ids = set()
    for task in tasks:
        buckets = {}
        for item in grouped[task]:
            buckets.setdefault(item["stream_id"], []).append(item)
        streams = sorted(buckets)
        cursor = {sid: 0 for sid in streams}
        picked = []
        while streams and len(picked) < min(targets[task], len(grouped[task])):
            progressed = False
            for sid in list(streams):
                if cursor[sid] < len(buckets[sid]):
                    picked.append(buckets[sid][cursor[sid]])
                    cursor[sid] += 1
                    progressed = True
                    if len(picked) >= targets[task]:
                        break
                else:
                    streams.remove(sid)
            if not progressed:
                break
        sampled.extend(picked)
        stream_ids.update(item["stream_id"] for item in picked)
    return sampled, stream_ids
TASK_QUOTA = {"understanding": 0.12, "reasoning": 0.47, "prediction": 0.41}
TASK_DOMAINS = {
    "understanding": ["synthetic"],
    "reasoning": ["aiops", "database", "traffic", "social", "ads", "weather_station", "usage"],
    "prediction": ["synthetic", "aiops", "weather_station"],
}
DEPLOYMENTS_PER_DOMAIN = {
    "understanding": 8,
    "reasoning": 6,
    "prediction": 6,
}
CONTROL_PER_EVENT = 0.143
SAMPLE_SYN_PER_STREAM = {"understanding": 16, "reasoning": 8, "prediction": 12}
NCHANNELS = {
    "understanding": [(1, 1.0)],
    "reasoning": [(1, 0.28), (2, 0.24), (3, 0.20), (4, 0.14), (6, 0.10), (8, 0.04)],
    "prediction": [(1, 0.18), (2, 0.22), (3, 0.24), (4, 0.20), (6, 0.12), (8, 0.04)],
}
WINDOW_SIZES_FAST = (64, 128, 256)
WINDOW_SIZES_ALL = (64, 128, 256, 512)
REGIME_LEN = chains.REGIME_LEN
PRECURSOR_LEN = chains.PRECURSOR_LEN
MIN_GAP = 320
COMPONENT_TRIES = 24

SINGLE_TURN_SHARE = 0.569
K_SINGLE = [(1, 0.55), (2, 0.45)]
K_MULTI = [(3, 0.30), (4, 0.25), (5, 0.20), (6, 0.12), (7, 0.08), (8, 0.05)]
GAIN_CONTROL_SHARE = 0.28


def weighted_choice(rng, table):
    r = rng.random()
    acc = 0.0
    for value, w in table:
        acc += w
        if r <= acc:
            return value
    return table[-1][0]


def clip(v, c):
    return -c if v < -c else (c if v > c else v)


def quiet(rng, mu, sigma):
    return mu + clip(rng.gauss(0.0, 1.0), 2.5) * sigma


def draw_component(pattern, n, rng):
    return synthesize_component(pattern, n, rng, tries=COMPONENT_TRIES)


def _pattern_candidates(task, counters, families_used):
    families = ["outlier", "trend", "seasonality", "volatility"]
    avail = [f for f in families if f not in families_used] or families
    out = []
    for f in avail:
        ps = [p for p in PATTERNS if PATTERN_CATEGORY[p] == f]
        ps.sort(key=lambda p: counters[task][p])
        out.extend(ps)
    out.sort(key=lambda p: counters[task][p])
    return out


def build_synthetic_stream(index, task, dk, target_events, rng, counters):
    sid = f"syn-{task}-{dk}-{index:05d}"
    nch = weighted_choice(rng, NCHANNELS[task])
    chans = []
    for c in range(nch):
        mu = round(rng.uniform(20.0, 400.0), 3)
        sigma = round(mu * rng.uniform(0.015, 0.05) + 0.4, 4)
        chans.append({"name": f"{dk}-ch{c + 1}", "mu": mu, "sigma": sigma})

    density = rng.uniform(0.04, 0.072)
    min_lead = REGIME_LEN + PRECURSOR_LEN + 64 + rng.randint(0, 128)

    regime = [[quiet(rng, ch["mu"], ch["sigma"]) for _ in range(REGIME_LEN)] for ch in chans]
    spans = {}
    for _c in range(nch):
        spans[(_c, 0, REGIME_LEN - 1)] = regime[_c]
    layout, events_spec = [], []
    positions = []
    cursor = 0
    families_used = []

    for _slot in range(target_events):
        cands = _pattern_candidates(task, counters, families_used)
        for pattern in cands:
            cat = PATTERN_CATEGORY[pattern]
            L = rng.choice(
                WINDOW_SIZES_FAST if cat in ("seasonality", "volatility") else WINDOW_SIZES_ALL
            )
            seg_z, spec = None, None
            for _retry in range(3):
                seg_z, spec = draw_component(pattern, L, rng)
                if seg_z is not None:
                    break
            if seg_z is None:
                continue
            j = len(events_spec)
            ac = j % nch
            gap = max(MIN_GAP, round(L * (1.0 - density) / density))
            s = max(min_lead, gap) if j == 0 else cursor + 1 + gap
            e = s + L - 1
            ach = chans[ac]
            seg = [ach["mu"] + ach["sigma"] * z for z in seg_z]
            info = analyze_segment(seg)
            if info["pattern"] != pattern or not pattern_determinant(info)["holds"]:
                continue
            if (ac, s, e) in spans:
                continue
            spans[(ac, s, e)] = seg
            prox = [quiet(rng, ach["mu"], ach["sigma"]) for _ in range(PRECURSOR_LEN)]
            spans[(ac, s - PRECURSOR_LEN, s - 1)] = prox

            companions = []
            others = [c for c in range(nch) if c != ac]
            if others:
                kc = weighted_choice(
                    rng,
                    [
                        (0, 0.3 if nch >= 3 else 0.4),
                        (1, 0.4 if nch >= 3 else 0.6),
                        (min(2, nch - 1), 0.3 if nch >= 3 else 0.0),
                    ],
                )
                for c in rng.sample(others, kc):
                    ch = chans[c]
                    mix = round(rng.uniform(0.6, 1.35), 3)
                    jitter = rng.randint(-2, 2)
                    eta = round(rng.uniform(0.15, 0.3), 3)
                    cv = []
                    for u in range(L):
                        idx = u - jitter
                        if 0 <= idx < L:
                            cv.append(
                                ch["mu"]
                                + ch["sigma"] * (mix * seg_z[idx] + clip(rng.gauss(0.0, eta), 2.5))
                            )
                        else:
                            cv.append(quiet(rng, ch["mu"], ch["sigma"]))
                    spans[(c, s, e)] = cv
                    companions.append(
                        {
                            "variable": ch["name"],
                            "mixing_weight": mix,
                            "timing_jitter": jitter,
                            "extra_noise_sigma": eta,
                            "window": [round(v, 4) for v in cv],
                        }
                    )

            ctl = None
            if rng.random() < GAIN_CONTROL_SHARE:
                gap_lo = 0 if j == 0 else positions[j - 1][1] + 1
                cs_min = max(gap_lo, REGIME_LEN if j == 0 else gap_lo)
                cs_max = s - REGIME_LEN - PRECURSOR_LEN
                cs0 = cs_max
                for delta in (0, -64, -128, -192, -256, -320):
                    cs = cs0 + delta
                    if cs < cs_min or cs > cs_max:
                        continue
                    key = (ac, cs, cs + REGIME_LEN - 1)
                    if key in spans:
                        continue
                    cv = [quiet(rng, ach["mu"], ach["sigma"]) for _ in range(REGIME_LEN)]
                    ci = analyze_segment(cv)
                    if not any(gates_fire(ci).values()):
                        spans[key] = cv
                        ctl = (cs, cs + REGIME_LEN - 1, ci)
                        break

            events_spec.append(
                {
                    "s": s,
                    "e": e,
                    "pattern": pattern,
                    "ac": ac,
                    "info": info,
                    "spec": spec,
                    "ctl": ctl,
                }
            )
            layout.append(
                {
                    "start": s,
                    "end": e,
                    "pattern": pattern,
                    "category": PATTERN_CATEGORY[pattern],
                    "active_variable": ach["name"],
                    "window": [round(v, 4) for v in seg],
                    "proximal_window": [round(v, 4) for v in prox],
                    "gain_control_window": (
                        [round(v, 4) for v in spans[(ac, ctl[0], ctl[1])]]
                        if ctl is not None
                        else None
                    ),
                    "gain_control_span": [ctl[0], ctl[1]] if ctl is not None else None,
                    "component": spec,
                    "companions": companions,
                }
            )
            positions.append((s, e))
            cursor = e
            counters[task][pattern] += 1
            families_used.append(cat)
            if len(families_used) == 4:
                families_used = []
            break

    total_len = cursor + 1 + rng.randint(256, 512)
    gap_bounds = []
    prev_end = -1
    for s, e in positions:
        gap_bounds.append((prev_end + 1, s - 1))
        prev_end = e

    neg_positions = []
    gap_idx_pool = [i for i, (a, b) in enumerate(gap_bounds) if b - a >= REGIME_LEN + PRECURSOR_LEN]
    n_ctl = max(2, round(len(events_spec) * CONTROL_PER_EVENT))
    q = min(n_ctl, len(gap_idx_pool))
    wanted = []
    if q:
        for k in range(q):
            gi = gap_idx_pool[(2 * k + 1) * len(gap_idx_pool) // (2 * q)]
            if gi not in wanted:
                wanted.append(gi)
    for gi in wanted:
        ch_idx = (index + len(neg_positions)) % nch
        a, b = gap_bounds[gi]
        ch = chans[ch_idx]
        lo, hi = a + PRECURSOR_LEN, b - REGIME_LEN + 1
        if hi < lo:
            continue
        center = (a + b) // 2 - REGIME_LEN // 2
        for delta in (0, -64, 64, -128, 128, -192):
            cs = max(lo, min(center + delta, hi))
            ce = cs + REGIME_LEN - 1
            key_now = (ch_idx, cs, ce)
            key_prox = (ch_idx, cs - PRECURSOR_LEN, cs - 1)
            if key_now in spans or key_prox in spans:
                continue
            cv = [quiet(rng, ch["mu"], ch["sigma"]) for _ in range(REGIME_LEN)]
            pv = [quiet(rng, ch["mu"], ch["sigma"]) for _ in range(PRECURSOR_LEN)]
            ci = analyze_segment(cv)
            if not any(gates_fire(ci).values()):
                spans[key_now] = cv
                spans[key_prox] = pv
                neg_positions.append((ch_idx, cs, ce, ci, pv))
                break

    sparse = {
        "id": sid,
        "task": task,
        "dataset": "SyntheticChatTS",
        "domain_key": dk,
        "length": total_len,
        "baseline": {"source": "synthetic_chatts_components_seed_deterministic"},
        "regime": (0, REGIME_LEN - 1),
        "events": [],
    }
    record = {
        "id": sid,
        "task": task,
        "dataset": "SyntheticChatTS",
        "domain": dk,
        "length": total_len,
        "n_variables": nch,
        "variables": chans,
        "seed_stream_index": index,
        "seed": SEED,
        "density_target": round(density, 4),
        "baseline_source": sparse["baseline"]["source"],
        "regime": [[round(v, 4) for v in row] for row in regime],
        "regime_window": [0, REGIME_LEN - 1],
        "layout": layout,
        "control_episodes": [
            {
                "variable": chans[c]["name"],
                "start": cs,
                "end": ce,
                "window": [round(v, 4) for v in spans[(c, cs, ce)]],
                "proximal_window": [round(v, 4) for v in spans[(c, cs - PRECURSOR_LEN, cs - 1)]],
                "features": ci["features"],
            }
            for (c, cs, ce, ci, _pv) in neg_positions
        ],
        "events": [
            {
                "start": x["s"],
                "end": x["e"],
                "pattern": x["pattern"],
                "category": PATTERN_CATEGORY[x["pattern"]],
                "variable": chans[x["ac"]]["name"],
            }
            for x in events_spec
        ],
        "storage_note": (
            "only evidence-cited windows are materialised; the full "
            "long series regenerates deterministically from seed + "
            "channel/component parameters via build_scale_streaming.py"
        ),
    }
    return sparse, record, events_spec, chans, spans, neg_positions, sid, dk, task


def _link(role, s, e, vals, dk, anchor, kind, variable, extra=None):
    info = analyze_segment(vals)
    out = {
        "role": role,
        "start": s,
        "end": e,
        "pattern": info["pattern"],
        "category": info["category"],
        "phenomenon": pattern_phrase(dk, info["pattern"]),
        "signal_stats": info["stats"],
        "time_gap_to_anchor": max(0, anchor - e),
        "window_kind": kind,
        "variable": variable,
    }
    if extra:
        out.update(extra)
    return out


def build_event_items(rec_sparse, ev_spec, prev_spec, chans, spans, rng, dk):
    s, e = e_info_pos(ev_spec), ev_spec["e"]
    ac, pattern = ev_spec["ac"], ev_spec["pattern"]
    var = chans[ac]["name"]
    dlabel = DOMAINchains.get(dk, {}).get("label", dk)
    sparse = dict(rec_sparse, var_desc=f"{dlabel} / {var}")
    etuple = chains.EVENT_LIB[dk][pattern]
    event = chains.make_event(
        sparse["id"],
        "SyntheticChatTS",
        dk,
        "synthetic_chatts_components",
        s,
        e,
        ev_spec["info"],
        etuple,
        target=dlabel,
    )
    ev = {"start": s, "end": e, "info": ev_spec["info"]}

    if prev_spec is None:
        hist = _link(
            "historical",
            0,
            REGIME_LEN - 1,
            spans[(ac, 0, REGIME_LEN - 1)],
            dk,
            s,
            "stationary_baseline_regime",
            var,
        )
    else:
        pi = prev_spec["info"]
        hist = {
            "role": "historical",
            "start": prev_spec["s"],
            "end": prev_spec["e"],
            "pattern": pi["pattern"],
            "category": pi["category"],
            "phenomenon": pattern_phrase(dk, pi["pattern"]),
            "signal_stats": pi["stats"],
            "time_gap_to_anchor": s - prev_spec["e"],
            "window_kind": "prior_event",
            "variable": chans[prev_spec["ac"]]["name"],
            "event_title": chains.EVENT_LIB[dk][prev_spec["pattern"]][1],
        }
    prox = _link(
        "proximal",
        s - PRECURSOR_LEN,
        s - 1,
        spans[(ac, s - PRECURSOR_LEN, s - 1)],
        dk,
        s,
        "precursor_window",
        var,
    )
    cur = {
        "role": "current",
        "start": s,
        "end": e,
        "pattern": pattern,
        "category": PATTERN_CATEGORY[pattern],
        "phenomenon": pattern_phrase(dk, pattern),
        "signal_stats": ev_spec["info"]["stats"],
        "time_gap_to_anchor": 0,
        "window_kind": "event_window",
        "variable": var,
    }
    chain = [hist, prox, cur]

    base = chains.items_for_event(sparse, ev, event, chain, rng, prediction=False)
    pool = {
        "single_choice": base[0],
        "multi_choice": base[1],
        "true_false": base[2],
        "text": base[3],
        "pattern": chains.pattern_id_item(sparse, ev, event, chain, rng),
        "gate": chains.gate_true_false_item(sparse, ev, event, chain),
    }
    if PATTERN_CATEGORY[pattern] == "outlier":
        pool["failure"] = chains.failure_true_false_item(sparse, ev, event, chain)
    if ev_spec["ctl"] is not None:
        pool["gain"] = chains.control_true_false_item(
            sparse, ev, event, chain, (ev_spec["ctl"][0], ev_spec["ctl"][1], ev_spec["ctl"][2])
        )
    return pool


def e_info_pos(ev_spec):
    return ev_spec["s"]


def choose_episode_items(pool, rng, fmt_counters):
    multi = rng.random() >= SINGLE_TURN_SHARE
    k = weighted_choice(rng, K_MULTI if multi else K_SINGLE)
    chosen = [pool["pattern"]]
    if k >= 2:
        chosen.append(pool["gate"])
    if "gain" in pool and k >= 4 and rng.random() < 0.8:
        chosen.append(pool["gain"])
    base_fmts = ["single_choice", "multi_choice", "true_false", "text"]
    rng.shuffle(base_fmts)
    base_fmts.sort(key=lambda f: fmt_counters.get(f, 0))
    for f in base_fmts:
        if len(chosen) >= k:
            break
        chosen.append(pool[f])
    return chosen[:k], multi


def negative_item_at(sparse, ch_name, ch_idx, cs, ce, ci, prox_vals, regime_vals, dk):
    s, e = cs, ce
    hist = _link(
        "historical", 0, REGIME_LEN - 1, regime_vals, dk, s, "stationary_baseline_regime", ch_name
    )
    prox = _link(
        "proximal", s - PRECURSOR_LEN, s - 1, prox_vals, dk, s, "precursor_window", ch_name
    )
    cur = {
        "role": "current",
        "start": s,
        "end": e,
        "pattern": ci["pattern"],
        "category": ci["category"],
        "phenomenon": pattern_phrase(dk, ci["pattern"]),
        "signal_stats": ci["stats"],
        "time_gap_to_anchor": 0,
        "window_kind": "quiet_baseline_window",
        "variable": ch_name,
    }
    chain = [hist, prox, cur]
    claim = chains.EVENT_LIget(dk, chains.EVENT_LIB["synthetic"])["sudden spike outlier"][1]
    claim_zh = chains.zh_event_parts(claim)[0]
    return {
        "qa_id": f"qa-{sparse['task']}-{sparse['id']}-{s}-tf-neg",
        "task": sparse["task"],
        "stream_id": sparse["id"],
        "dataset": "SyntheticChatTS",
        "domain": dk,
        "domain_label": DOMAINchains.get(dk, {}).get("label", dk),
        "domain_label_zh": chains.zh_domain(dk),
        "event_id": "",
        "event_type": "no_event",
        "event_flag": 0,
        "answer_format": "true_false",
        "requires_history": True,
        "history_span": hist["time_gap_to_anchor"],
        "num_evidence_clues": 3,
        "gradeable": True,
        "evidence_chain": chain,
        "question": f"True or False: the event '{claim}' occurred in window [{s}-{e}].",
        "question_zh": fill(_TEMPLATES, "quiet_question", title=claim_zh, start=s, end=e),
        "options": chains.TF[0],
        "options_zh": chains.TF[1],
        "answer": "False",
        "answer_value": False,
        "rationale": (
            f"Window [{s}-{e}] of {ch_name} stays inside the stationary baseline regime "
            f"(max |z| {ci['features']['max_abs_z']}, all eight salience gates verified "
            f"off), so the claim is false; retrieving this quiet window instead of an event "
            f"window yields no clue gain."
        ),
        "rationale_zh": fill(
            _TEMPLATES,
            "syn_quiet_rationale",
            channel=ch_name,
            start=s,
            end=e,
            z=ci["features"]["max_abs_z"],
        ),
    }


def verify_synthetic(items, chans, spans, neg_positions):
    for it in items:
        kind = it.get("case_type")
        cur = next(link for link in it["evidence_chain"] if link["role"] == "current")
        var = cur.get("variable", "")
        ch_idx = next((i for i, ch in enumerate(chans) if ch["name"] == var), 0)
        s, e = cur["start"], cur["end"]
        if kind in ("evidence_pattern_id", "evidence_gate", "evidence_failure_verdict"):
            vals = spans[(ch_idx, s, e)]
            info = analyze_segment(vals)
            if kind == "evidence_pattern_id" and info["pattern"] != it["answer_value"]:
                raise AssertionError(f"{it['qa_id']}: {info['pattern']} != {it['answer_value']}")
            if kind == "evidence_gate":
                if not pattern_determinant(info)["holds"] or it["answer"] != "True":
                    raise AssertionError(f"{it['qa_id']}: determinant gate does not hold")
            if kind == "evidence_failure_verdict":
                want = info["category"] == "outlier"
                if bool(it["answer_value"]) != want:
                    raise AssertionError(f"{it['qa_id']}: failure verdict mismatch")
        elif kind == "evidence_gain_control":
            cw = it["gain_control"]["control_window"]
            cv = spans[(ch_idx, cw[0], cw[1])]
            if any(gates_fire(analyze_segment(cv)).values()):
                raise AssertionError(f"{it['qa_id']}: control window fires a gate")
            if (
                analyze_segment(spans[(ch_idx, s, e)])["pattern"]
                != it["gain_control"]["event_pattern"]
            ):
                raise AssertionError(f"{it['qa_id']}: event window verdict drift")
        elif it.get("event_flag") == 0:
            vals = spans[(ch_idx, s, e)]
            if any(gates_fire(analyze_segment(vals)).values()):
                raise AssertionError(f"{it['qa_id']}: negative window fires a gate")


class Accum:
    def __init__(self):
        self.episodes = []
        self.items = 0
        self.events = 0
        self.event_points = 0
        self.points = 0
        self.mvar_points = 0
        self.by_task = {}
        self.by_format = {}
        self.signal = {1: 0, 0: 0}
        self.hist_bins = {label: 0 for _, _, label in chains.HISTORY_BINS}
        self.summaries = []
        self.stream_meta = {}
        self.turn = {"single_turn": 0, "multi_turn": 0}

    def add(self, episodes, items, stream_summary, n_events, event_points, length, nch):
        self.episodes.extend(episodes)
        self.items += len(items)
        self.events += n_events
        self.event_points += event_points
        self.points += length
        self.mvar_points += length * nch
        self.summaries.append(stream_summary)
        self.stream_meta[stream_summary["id"]] = {
            "kind": stream_summary.get("kind", ""),
            "n_variables": stream_summary.get("n_variables", nch),
            "domain": stream_summary.get("domain_key", ""),
        }
        for it in items:
            self.by_task[it["task"]] = self.by_task.get(it["task"], 0) + 1
            self.by_format[it["answer_format"]] = self.by_format.get(it["answer_format"], 0) + 1
            self.signal[int(it.get("event_flag", 1))] += 1
            span = int(it.get("history_span", 0) or 0)
            for lo, hi, label in chains.HISTORY_BINS:
                if lo <= span <= hi:
                    self.hist_bins[label] += 1
                    break
        for ep in episodes:
            self.turn["multi_turn" if ep["items"] >= 3 else "single_turn"] += 1

    def stats(self):
        eps = self.episodes
        pos_eps = [ep for ep in eps if ep["event_flag"] == 1]
        positive = len(pos_eps)
        by_task, pat_by_task, qhist = {}, {}, {}
        turns_by_task = {}
        source_split = {"synthetic": 0, "real_world": 0}
        variable_split = {"univariate": 0, "multivariate": 0}
        domain_split = {}
        win_by_task = {}
        for ep in pos_eps:
            t = ep["task"]
            by_task[t] = by_task.get(t, 0) + 1
            pat_by_task.setdefault(t, {})
            pat_by_task[t][ep["pattern"]] = pat_by_task[t].get(ep["pattern"], 0) + 1
            qhist[ep["items"]] = qhist.get(ep["items"], 0) + 1
            turns_by_task.setdefault(t, {})
            turns_by_task[t][ep["items"]] = turns_by_task[t].get(ep["items"], 0) + 1
            meta = self.stream_meta.get(ep["stream_id"], {})
            kind = meta.get("kind", "")
            source_split["synthetic" if kind == "synthetic_chatts" else "real_world"] += 1
            variable_split["multivariate" if meta.get("n_variables", 1) > 1 else "univariate"] += 1
            dom = meta.get("domain") or ep.get("domain") or "unknown"
            domain_split[dom] = domain_split.get(dom, 0) + 1
            wl = (ep.get("anchor") or [0, 0])[1] - (ep.get("anchor") or [0, 0])[0] + 1
            wb = str(wl) if wl in (64, 128, 256, 512) else "other"
            win_by_task.setdefault(t, {})
            win_by_task[t][wb] = win_by_task[t].get(wb, 0) + 1
        n_items = [ep["items"] for ep in pos_eps]
        table = []
        for sm in self.summaries:
            eids = [x for x in pos_eps if x["stream_id"] == sm["id"]]
            all_eids = [x for x in eps if x["stream_id"] == sm["id"]]
            table.append(
                {
                    "id": sm["id"],
                    "task": sm["task"],
                    "dataset": sm["dataset"],
                    "domain": sm["domain_key"],
                    "kind": sm["kind"],
                    "length": sm["length"],
                    "events": sm["events"],
                    "n_variables": sm.get("n_variables", 1),
                    "episodes": len(eids),
                    "positive_episodes": len(eids),
                    "control_episodes": sum(1 for x in all_eids if x["event_flag"] == 0),
                    "items": sum(x["items"] for x in all_eids),
                }
            )
        streams_by_kind = {}
        for sm in self.summaries:
            streams_by_kind[sm["kind"]] = streams_by_kind.get(sm["kind"], 0) + 1
        return {
            "total_episodes": positive,
            "episodes_by_task": by_task,
            "positive_episodes": positive,
            "control_episodes": len(eps) - positive,
            "questions_per_episode": {
                "min": min(n_items),
                "max": max(n_items),
                "avg": round(sum(n_items) / len(n_items), 2),
                "histogram": {str(k): qhist[k] for k in sorted(qhist)},
            },
            "turns_by_task": {
                t: {str(k): d[k] for k in sorted(d)} for t, d in turns_by_task.items()
            },
            "episodes_by_source": source_split,
            "episodes_by_variables": variable_split,
            "episodes_by_domain": domain_split,
            "episodes_by_window_task": win_by_task,
            "streams_by_kind": streams_by_kind,
            "episodes_by_pattern_task": pat_by_task,
            "history_span_bins": self.hist_bins,
            "total_points": self.points,
            "multivariate_total_points": self.mvar_points,
            "turn_split": self.turn,
            "streams_table": table,
        }


def stream_kind(sm):
    src = sm.get("baseline_source", "")
    if "untouched_real" in src:
        return "untouched_real"
    if "constructed" in src:
        return "constructed_real_event"
    if "chatts" in src:
        return "synthetic_chatts"
    if sm["task"] == "understanding":
        return "embedded_benchmark"
    return "embedded_real_event"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(SITE_ASSETS, exist_ok=True)
    f_items = open(os.path.join(OUT_DIR, "items.jsonl"), "w", encoding="utf-8")
    f_eps = open(os.path.join(OUT_DIR, "episodes.jsonl"), "w", encoding="utf-8")
    f_events = open(os.path.join(OUT_DIR, "events.jsonl"), "w", encoding="utf-8")
    f_streams = open(os.path.join(OUT_DIR, "streams.jsonl"), "w", encoding="utf-8")
    csv_fields = [
        "qa_id",
        "task",
        "episode_id",
        "event_id",
        "stream_id",
        "dataset",
        "domain",
        "answer_format",
        "event_flag",
        "question",
        "options",
        "answer",
        "answer_value",
        "keywords",
        "requires_history",
        "history_span",
    ]
    f_csv = open(os.path.join(OUT_DIR, "items.csv"), "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f_csv, fieldnames=csv_fields, extrasaction="ignore")
    writer.writeheader()

    def flush_chunk(items, episodes, events, stream_records):
        for it in items:
            f_items.write(json.dumps(it, ensure_ascii=False) + "\n")
            row = dict(it)
            for k in ("options", "answer_value", "keywords"):
                row[k] = json.dumps(it.get(k), ensure_ascii=False)
            writer.writerow(row)
        for ep in episodes:
            f_eps.write(json.dumps(ep, ensure_ascii=False) + "\n")
        for ev in events:
            f_events.write(json.dumps(ev, ensure_ascii=False) + "\n")
        for rec in stream_records:
            f_streams.write(json.dumps(rec, ensure_ascii=False) + "\n")

    acc = Accum()
    sampled_items, sampled_stream_ids = [], set()
    counters = {t: {p: 0 for p in PATTERNS} for t in TASK_DOMAINS}
    quota = {t: round(TARGET_EPISODES * q) for t, q in TASK_QUOTA.items()}
    quota["understanding"] += TARGET_EPISODES - sum(quota.values())
    done = {t: 0 for t in quota}

    print("[1/3] assembling real core streams via chains ...")
    real_streams, real_events, real_items = chains.build_all()
    real_eps = chains.build_episodes(real_items)
    real_records = []
    for sm in real_streams:
        rec = {
            "id": sm["id"],
            "task": sm["task"],
            "dataset": sm["dataset"],
            "domain": sm["domain_key"],
            "length": sm["length"],
            "n_variables": 1,
            "series": sm["series"],
            "baseline_source": sm["baseline"].get("source", ""),
            "regime": list(sm["regime"]),
            "events": [
                {
                    "start": x["start"],
                    "end": x["end"],
                    "pattern": x["info"]["pattern"],
                    "category": x["info"]["category"],
                }
                for x in sm.get("events", [])
            ],
        }
        real_records.append(rec)
        summary = {
            "id": sm["id"],
            "task": sm["task"],
            "dataset": sm["dataset"],
            "domain_key": sm["domain_key"],
            "length": sm["length"],
            "events": len(sm.get("events", [])),
            "baseline_source": sm["baseline"].get("source", ""),
            "n_variables": sm.get("n_variables", 1),
        }
        summary["kind"] = stream_kind(summary)
        acc.add([], [], summary, 0, 0, sm["length"], 1)
    ep_by_stream = {}
    for ep in real_eps:
        ep_by_stream.setdefault(ep["stream_id"], []).append(ep)
    acc.episodes.extend(real_eps)
    acc.items += len(real_items)
    acc.events += len(real_events)
    acc.event_points += sum(e["end"] - e["start"] + 1 for e in real_events)
    for it in real_items:
        acc.by_task[it["task"]] = acc.by_task.get(it["task"], 0) + 1
        acc.by_format[it["answer_format"]] = acc.by_format.get(it["answer_format"], 0) + 1
        acc.signal[int(it.get("event_flag", 1))] += 1
        span = int(it.get("history_span", 0) or 0)
        for lo, hi, label in chains.HISTORY_BINS:
            if lo <= span <= hi:
                acc.hist_bins[label] += 1
                break
    for ep in real_eps:
        acc.turn["multi_turn" if ep["items"] >= 3 else "single_turn"] += 1
        done[ep["task"]] = done.get(ep["task"], 0) + 1
        if ep["event_flag"] == 1:
            counters[ep["task"]][ep["pattern"]] = counters[ep["task"]].get(ep["pattern"], 0) + 1
    flush_chunk(real_items, real_eps, real_events, real_records)
    sampled_items.extend(real_items)
    sampled_stream_ids.update(sm["id"] for sm in real_streams)
    print(
        f"      real core: {len(real_streams)} streams, {len(real_eps)} episodes, "
        f"{len(real_items)} items"
    )

    core_logical = len(real_records)
    core_channels = sum(int(r["n_variables"]) for r in real_records)
    core_r, _ = build_reasoning()
    core_p, _ = build_prediction()
    print(
        f"      core caliber: {core_logical} sparse QA streams / "
        f"{core_channels} variable-channel streams"
    )

    print("[2/3] generating ChatTS-style synthetic streams ...")
    rng = random.Random(SEED)
    item_rng = random.Random(SEED ^ 0x5CA1E)
    fmt_counters = dict(acc.by_format)
    syn_index = 0
    syn_channels = 0
    deploy_plan = []
    for tk in ("understanding", "reasoning", "prediction"):
        for dk in TASK_DOMAINS[tk]:
            deploy_plan.extend([(tk, dk)] * DEPLOYMENTS_PER_DOMAIN[tk])
    plan_left = {tk: sum(1 for (t, _d) in deploy_plan if t == tk) for tk in TASK_DOMAINS}

    def run_synthetic(task, dk, target_events):
        nonlocal syn_index, syn_channels
        built = build_synthetic_stream(syn_index, task, dk, target_events, rng, counters)
        (sparse, record, events_spec, chans, spans, neg_positions, sid, dk2, task2) = built

        items, events_out = [], []
        prev = None
        for j, ev_spec in enumerate(events_spec):
            pool_items = build_event_items(sparse, ev_spec, prev, chans, spans, item_rng, dk2)
            chosen, multi = choose_episode_items(pool_items, item_rng, fmt_counters)
            items.extend(chosen)
            for it in chosen:
                fmt_counters[it["answer_format"]] = fmt_counters.get(it["answer_format"], 0) + 1
            dlabel = DOMAINchains.get(dk2, {}).get("label", dk2)
            etuple = chains.EVENT_LIB[dk2][ev_spec["pattern"]]
            events_out.append(
                chains.make_event(
                    sid,
                    "SyntheticChatTS",
                    dk2,
                    "synthetic_chatts_components",
                    ev_spec["s"],
                    ev_spec["e"],
                    ev_spec["info"],
                    etuple,
                    target=dlabel,
                )
            )
            prev = ev_spec

        for c, cs, ce, ci, pv in neg_positions:
            it = negative_item_at(
                sparse, chans[c]["name"], c, cs, ce, ci, pv, spans[(c, 0, REGIME_LEN - 1)], dk2
            )
            items.append(it)

        verify_synthetic(items, chans, spans, neg_positions)
        episodes = chains.build_episodes(items)
        flush_chunk(items, episodes, events_out, [record])

        summary = {
            "id": sid,
            "task": task2,
            "dataset": "SyntheticChatTS",
            "domain_key": dk2,
            "length": sparse["length"],
            "events": len(events_spec),
            "baseline_source": sparse["baseline"]["source"],
            "n_variables": len(chans),
        }
        summary["kind"] = stream_kind(summary)
        ev_points = sum(x["e"] - x["s"] + 1 for x in events_spec)
        acc.add(episodes, items, summary, len(events_out), ev_points, sparse["length"], len(chans))
        for ep in episodes:
            done[task2] = done.get(task2, 0) + 1
        cap = SAMPLE_SYN_PER_STREAM.get(task2, 0)
        if cap and items:
            sampled_items.extend(items[:cap])
            sampled_stream_ids.add(sid)
        syn_channels += len(chans)
        syn_index += 1
        return len(episodes), len(events_spec), len(chans), sparse["length"]

    for task, dk in deploy_plan:
        need = max(0, quota[task] - done.get(task, 0))
        E = max(1, -(-need // max(1, plan_left[task])))
        plan_left[task] -= 1
        n_ep, n_ev, n_ch, slen = run_synthetic(task, dk, E)
        print(
            f"      syn#{syn_index:03d} {task:13s} {dk:16s} "
            f"ch={n_ch} events={n_ev:4d} cases={n_ep:4d} len={slen:>9,}"
        )

    over_cursor = {t: 0 for t in TASK_DOMAINS}
    while any(quota[t] - done.get(t, 0) > 0 for t in quota):
        task = max(quota.keys(), key=lambda t: quota[t] - done.get(t, 0))
        dk = TASK_DOMAINS[task][over_cursor[task] % len(TASK_DOMAINS[task])]
        over_cursor[task] += 1
        n_ep, n_ev, n_ch, slen = run_synthetic(task, dk, 96)
        print(
            f"      syn#{syn_index:03d} OVERFLOW {task:13s} {dk:16s} "
            f"ch={n_ch} events={n_ev:4d} cases={n_ep:4d} len={slen:>9,}"
        )

    print("[3/3] writing manifest and representative website payload ...")
    stats = acc.stats()

    by_task, by_format = acc.by_task, acc.by_format
    density = round(100.0 * acc.event_points / max(1, acc.points), 3)
    _syn = [r for r in stats["streams_table"] if r["kind"] == "synthetic_chatts"]
    _mv_pct = round(100.0 * sum(1 for r in _syn if r["n_variables"] > 1) / max(1, len(_syn)), 1)
    construction = list(chains.CONSTRUCTION_NOTES) + [
        "Scale-up (StreamingTSQA): synthetic streams follow the ChatTS-style "
        "component protocol, x(i)=g(i)+s(i)+epsilon(i)+l(i); "
        "component parameters (slope / amplitude / period / impulse position / "
        "half-window sigmas / mixing weights / jitter) are recorded per event.",
        f"Retain/repair/reject quality control: an event window is retained only "
        f"when re-measurement returns the target 8-pattern verdict and its "
        f"determinant gate holds; {COMPONENT_TRIES} repairs then stream rebuild; "
        f"every quiet control window is measured with all eight gates off.",
        f"Multivariate channels (1-8 variables, {_mv_pct}% of synthetic streams "
        "multi-variable) share the generated shape via mixing weights, scale "
        "offsets and timing jitter; the active variable of every evidence "
        "chain is recorded per link.",
        "Only evidence-cited windows (historical regime, proximal precursor, "
        "current event, quiet controls) are materialised in streams.jsonl; full "
        "long series regenerate deterministically from the recorded seed/spec.",
    ]
    n_syn_streams = sum(1 for s in stats["streams_table"] if s["kind"] == "synthetic_chatts")
    total_channel_streams = core_channels + syn_channels
    dataset_name = f"STREAMTSQA-{round(acc.items / 1000)}K"
    n_scenarios = len(core_r) + len(core_p)
    n_clues = stats["total_episodes"]
    dataset_overview = {
        "name": dataset_name,
        "full_name_en": "Streaming Time Series Question and Answering",
        "full_name_zh": fill(_TEMPLATES, "dataset_full_name"),
        "scenarios": n_scenarios,
        "clues": n_clues,
        "episodes": stats["total_episodes"],
        "control_episodes": stats["control_episodes"],
        "questions": acc.items,
        "points_logical": acc.points,
        "points_multivariate": stats["multivariate_total_points"],
        "streams_channel": total_channel_streams,
        "streams_logical": core_logical + n_syn_streams,
    }
    stream_caliber = {
        "unit": "variable-channel stream (a multivariate deployment is "
        "counted once per monitored variable channel)",
        "logical_streams": core_logical + n_syn_streams,
        "channel_streams": total_channel_streams,
        "core": {
            "streams": core_logical,
            "channel_streams": core_channels,
            "note": "real core is stored as sparse univariate QA streams "
            "(one channel per record)",
        },
        "synthetic": {"deployments": n_syn_streams, "channel_streams": syn_channels},
    }
    manifest = {
        "generated_at": "2026-10-21",
        "language": "bilingual",
        "dataset_name": dataset_name,
        "seed": SEED,
        "total_items": acc.items,
        "total_episodes": stats["total_episodes"],
        "total_streams": total_channel_streams,
        "logical_streams": core_logical + n_syn_streams,
        "stream_caliber": stream_caliber,
        "total_events": acc.events,
        "event_window_density_pct": density,
        "dataset_overview": dataset_overview,
        "by_task": by_task,
        "by_format": by_format,
        "by_signal": {"positive": acc.signal[1], "negative": acc.signal[0]},
        "episode_stats": stats,
        "scale": {
            "method_reference": "arXiv:2609.26389v1 STREAMTSI-34K component "
            "synthesis (Sec. 4, App. C); focus: clue gain in "
            "long streaming observation",
            "synthetic_streams": n_syn_streams,
            "synthetic_channel_streams": syn_channels,
            "core_qa_streams": core_logical,
            "core_channel_streams": core_channels,
            "multivariate_total_points": stats["multivariate_total_points"],
            "target_episodes": TARGET_EPISODES,
            "questions_per_episode_range": [1, 8],
            "single_turn_share": SINGLE_TURN_SHARE,
        },
        "construction": construction,
        "evaluation": chains.EVALUATION,
        "deployment": chains.DEPLOYMENT,
    }
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    payload = {
        "generated_at": manifest["generated_at"],
        "language": "bilingual",
        "dataset_name": dataset_name,
        "meta": {
            "dataset_name": dataset_name,
            "total": acc.items,
            "episodes": stats["total_episodes"],
            "events": acc.events,
            "streams": total_channel_streams,
            "logical_streams": core_logical + n_syn_streams,
            "stream_caliber": stream_caliber,
            "dataset_overview": dataset_overview,
            "density_pct": density,
            "by_task": by_task,
            "by_format": by_format,
            "by_signal": manifest["by_signal"],
            "episode_stats": stats,
            "construction": construction,
            "sampled": True,
            "sampled_items": len(sampled_items),
            "representative_streams": len(sampled_stream_ids),
            "sampled_deployments": len(sampled_stream_ids),
            "sampled_channel_streams": total_channel_streams,
        },
        "evaluation": chains.EVALUATION,
        "deployment": chains.DEPLOYMENT,
        "tasks": {},
    }
    f_items.flush()
    rebuilt_items = []
    with open(os.path.join(OUT_DIR, "items.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            rebuilt_items.append(json.loads(line))
    sampled_items, sampled_stream_ids = resample_viewer_items(rebuilt_items, by_task)
    payload["meta"]["sampled_items"] = len(sampled_items)
    payload["meta"]["representative_streams"] = len(sampled_stream_ids)
    payload["meta"]["sampled_deployments"] = len(sampled_stream_ids)
    for task in ("understanding", "reasoning", "prediction"):
        ti = [it for it in sampled_items if it["task"] == task]
        payload["tasks"][task] = {"count": by_task.get(task, 0), "items": ti}
    with open(os.path.join(SITE_ASSETS, "qa.js"), "w", encoding="utf-8") as fh:
        fh.write("window.STREAM_QA = ")
        json.dump(payload, fh, ensure_ascii=False)
        fh.write(";\n")

    f_items.close()
    f_eps.close()
    f_events.close()
    f_streams.close()
    f_csv.close()
    print("done.")
    print(f"  name      : {dataset_name}")
    print(
        f"  streams   : {total_channel_streams} channel streams "
        f"({core_logical + n_syn_streams} deployments: "
        f"{core_logical} core / {n_syn_streams} synthetic; "
        f"core {core_channels} ch + synthetic {syn_channels} ch)"
    )
    print(
        f"  episodes  : {stats['total_episodes']:,} event-containing "
        f"(+ {stats['control_episodes']:,} quiet-control, excluded from "
        f"headline count)"
    )
    print(f"  items     : {acc.items:,}; q/ep avg {stats['questions_per_episode']['avg']}")
    print(
        f"  overview  : {dataset_overview['scenarios']} scenarios, "
        f"{dataset_overview['clues']:,} clues, "
        f"{dataset_overview['points_logical']:,} logical pts"
    )
    print(
        f"  points    : {acc.points:,} logical, "
        f"{stats['multivariate_total_points']:,} multivariate"
    )
    print(f"  density   : {density}%  by_task {by_task}")
    print(f"  outputs   : {OUT_DIR}")
    print(
        f"  website   : {os.path.join(SITE_ASSETS, 'qa.js')} "
        f"({len(sampled_items)} representative items)"
    )


if __name__ == "__main__":
    main()
