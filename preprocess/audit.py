import argparse
import json
import os
import random
import sys

from .clues.patterns import analyze_segment, gates_fire, pattern_determinant
from .config import LOCAL_DATA

DATA = os.path.join(LOCAL_DATA, "STREAMTSQA-109K")
SITE_QA = os.path.join(DATA, "viewer", "assets", "qa.js")


def load_jsonl(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sample",
        type=int,
        default=0,
        help="audit only N deterministic items per case type (0=all)",
    )
    args = ap.parse_args()

    streams = {}
    for r in load_jsonl("streams.jsonl"):
        windows = {}
        if r.get("dataset") == "SyntheticChatTS":
            name_to_idx = {v["name"]: i for i, v in enumerate(r["variables"])}
            for ent in r.get("layout", []):
                windows[(ent["active_variable"], ent["start"], ent["end"])] = ("event", ent)
            for ce in r.get("control_episodes", []):
                windows[(ce["variable"], ce["start"], ce["end"])] = ("control", ce)
            windows["_regime"] = r.get("regime", [])
            windows["_vars"] = name_to_idx
        else:
            windows["_series"] = r.get("series", [])
            windows["baseline_source"] = r.get("baseline_source", "")
        streams[r["id"]] = windows

    analyzed = {}

    def analyze(sid, var, s, e):
        key = (sid, var, s, e)
        if key in analyzed:
            return analyzed[key]
        w = streams[sid]
        if "_series" in w:
            vals = w["_series"][s : e + 1]
        else:
            hit = w.get((var, s, e))
            if hit is None and s == 0 and e == 127:
                vals = w["_regime"][w["_vars"][var]]
            elif hit is None:
                return None
            else:
                vals = hit[1]["window"]
        info = analyze_segment(vals)
        analyzed[key] = info
        return info

    counts = {
        "evidence_pattern_id": 0,
        "evidence_gate": 0,
        "evidence_gain_control": 0,
        "negative": 0,
        "positive_anchor": 0,
    }
    failures = []
    rng = random.Random(20261011)

    def take(kind):
        if not args.sample:
            return True
        return rng.random() < args.sample / 40_000

    n_items = 0
    for it in load_jsonl("items.jsonl"):
        n_items += 1
        cur = next(
            (link for link in it.get("evidence_chain", []) if link.get("role") == "current"), None
        )
        if cur is None:
            failures.append(f"{it['qa_id']}: no current link")
            continue
        sid, var = it["stream_id"], cur.get("variable")
        kind = it.get("case_type")
        if kind in ("evidence_pattern_id", "evidence_gate"):
            counts[kind] += 1
            if not take(kind):
                continue
            info = analyze(sid, var, cur["start"], cur["end"])
            if info is None:
                failures.append(f"{it['qa_id']}: window missing in artifact")
                continue
            if kind == "evidence_pattern_id" and info["pattern"] != it["answer_value"]:
                failures.append(f"{it['qa_id']}: {info['pattern']} != {it['answer_value']}")
            if kind == "evidence_gate" and not pattern_determinant(info)["holds"]:
                failures.append(f"{it['qa_id']}: determinant gate does not hold")
        elif kind == "evidence_gain_control":
            counts[kind] += 1
            if not take(kind):
                continue
            w = streams[sid]
            cs, ce = it["gain_control"]["control_window"]
            if "_series" in w:
                series = w["_series"]
                ci = analyze_segment(series[cs : ce + 1])
                ev = analyze_segment(series[cur["start"] : cur["end"] + 1])
            else:
                hit = w.get((var, cur["start"], cur["end"]))
                if hit is None or hit[0] != "event":
                    failures.append(f"{it['qa_id']}: event entry missing")
                    continue
                ent = hit[1]
                if [cs, ce] != ent.get("gain_control_span"):
                    failures.append(f"{it['qa_id']}: control span mismatch")
                    continue
                ci = analyze_segment(ent["gain_control_window"])
                ev = analyze_segment(ent["window"])
            if any(gates_fire(ci).values()):
                failures.append(f"{it['qa_id']}: control window fires a gate")
            if ev["pattern"] != it["gain_control"]["event_pattern"]:
                failures.append(f"{it['qa_id']}: event verdict mismatch")
        elif it.get("event_flag") == 0:
            counts["negative"] += 1
            src = streams[sid].get("baseline_source", "")
            if src == "untouched_real_timeseries":
                counts.setdefault("negative_real_label", 0)
                counts["negative_real_label"] += 1
                continue
            if not take("negative"):
                continue
            info = analyze(sid, var, cur["start"], cur["end"])
            if info is None:
                failures.append(f"{it['qa_id']}: negative window missing")
            elif any(gates_fire(info).values()):
                failures.append(f"{it['qa_id']}: negative window fires a gate")
        else:
            counts["positive_anchor"] += 1

    n_eps = sum(1 for _ in load_jsonl("episodes.jsonl"))
    n_events = sum(1 for _ in load_jsonl("events.jsonl"))
    stream_recs = list(load_jsonl("streams.jsonl"))
    syn_recs = [r for r in stream_recs if r.get("dataset") == "SyntheticChatTS"]
    n_logical = len(stream_recs)
    n_channels = sum(int(r.get("n_variables", 1)) for r in stream_recs)
    n_syn_logical = len(syn_recs)
    n_syn_channels = sum(int(r.get("n_variables", 1)) for r in syn_recs)
    n_core_logical = n_logical - n_syn_logical
    n_core_channels = n_channels - n_syn_channels
    manifest = json.load(open(os.path.join(DATA, "manifest.json"), encoding="utf-8"))
    n_pos_eps = sum(1 for ep in load_jsonl("episodes.jsonl") if ep.get("event_flag") == 1)
    expect = {
        "total_items": n_items,
        "total_episodes": n_pos_eps,
        "total_events": n_events,
        "logical_streams": n_logical,
        "total_streams": n_channels,
    }
    for k, v in expect.items():
        if manifest[k] != v:
            failures.append(f"manifest[{k}]={manifest[k]} != {v}")
    sc = manifest.get("stream_caliber", {})
    syn_cal = sc.get("synthetic", {})
    if syn_cal.get("deployments") != n_syn_logical:
        failures.append(
            f"synthetic deployments: manifest={syn_cal.get('deployments')} "
            f"!= {n_syn_logical} file records"
        )
    if syn_cal.get("channel_streams") != n_syn_channels:
        failures.append(
            f"synthetic channels: manifest={syn_cal.get('channel_streams')} "
            f"!= {n_syn_channels} from file"
        )
    core_cal = sc.get("core", {})
    if core_cal.get("streams") != n_core_logical:
        failures.append(
            f"core streams: manifest={core_cal.get('streams')} " f"!= {n_core_logical} file records"
        )
    if core_cal.get("channel_streams") != n_core_channels:
        failures.append(
            f"core channels: manifest={core_cal.get('channel_streams')} "
            f"!= {n_core_channels} from file"
        )

    raw = open(SITE_QA, encoding="utf-8").read()
    payload = json.loads(raw[len("window.STREAM_QA = ") : -2])
    m = payload["meta"]
    for k in ("total", "events", "streams"):
        pass
    if m["total"] != n_items:
        failures.append(f"qa.js meta.total {m['total']} != {n_items}")
    if m["episode_stats"]["total_episodes"] != n_pos_eps:
        failures.append("qa.js episode count != positive episodes in episodes.jsonl")
    if not m.get("sampled"):
        failures.append("qa.js missing sampled flag")

    print("artifact audit")
    print(
        f"  items {n_items:,} | episodes {n_pos_eps:,} (+{n_eps - n_pos_eps:,} "
        f"control) | events {n_events:,} "
        f"| streams {n_logical:,} logical / {n_channels:,} channels"
    )
    print("  checked:", {k: f"{v:,}" for k, v in counts.items()})
    qpe = manifest["episode_stats"]["questions_per_episode"]
    print(f"  q/ep min/avg/max = {qpe['min']}/{qpe['avg']}/{qpe['max']}")
    if failures:
        print(f"FAILURES: {len(failures)}")
        for f in failures[:20]:
            print("  -", f)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
