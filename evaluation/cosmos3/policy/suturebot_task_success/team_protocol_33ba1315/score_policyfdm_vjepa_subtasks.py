# SPDX-License-Identifier: Apache-2.0
"""Subtask-level V-JEPA scoring of policy->FDM episodes from confidence.csv(s).

Each recorded video actually spans TWO sub-events for the manipulation tasks:
  needle_pickup video : pickup   -> handover   (later half)
  needle_throw  video : insertion(throw) -> extraction (later half)
  knot_tying    video : knot_tie (single event)

This scorer breaks them into SEPARATE subtasks and, per subtask, applies BOTH
criteria:
  - terminal event : the subtask's event wins argmax in >=1 chunk (it happened)
  - anomaly        : the parent-action anomaly (pickup_anomaly / throw_anomaly /
                     tying_anomaly — there is no handover/extraction anomaly class)
                     does NOT win argmax BEFORE that event.
  success = terminal reached AND anomaly-clean.

Reads one or more confidence.csv (the 3 seed runs) and reports each subtask as
X/30 (10 frames x 3 seeds) plus a per-frame /10 (seed-majority) view.

Usage:
  PYTHONPATH=. python policy_eval/score_policyfdm_vjepa_subtasks.py \
    --confidence-csv s0/confidence.csv s1/... s2/... \
    --out-json ...subtask_verdicts.json --out-html ...subtask_verdicts.html
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# parent task -> ordered [(subtask_label, event_class, anomaly_class)]
SUBTASKS = {
    "knot_tying":    [("knot_tie",   "knot_tie",   "tying_anomaly")],
    "needle_pickup": [("pickup",     "pickup",     "pickup_anomaly"),
                      ("handover",   "handover",   "pickup_anomaly")],
    "needle_throw":  [("throw",      "insertion",  "throw_anomaly"),
                      ("extraction", "extraction", "throw_anomaly")],
}
# render order
SUBTASK_ORDER = ["knot_tie", "pickup", "handover", "throw", "extraction"]


def _prompt_to_task(prompt: str) -> str:
    p = (prompt or "").lower()
    if "knot" in p or "tying" in p or "tie" in p:
        return "knot_tying"
    if "throw" in p or "insert" in p:
        return "needle_throw"
    return "needle_pickup"


def _seed_of(path: str) -> str:
    for part in Path(path).parts:
        if part.startswith("policyfdm_") and "_s" in part:
            return part.rsplit("_s", 1)[-1]
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confidence-csv", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-html", required=True)
    args = ap.parse_args()

    rows = []
    for c in args.confidence_csv:
        rows.extend(csv.DictReader(open(c)))
    if not rows:
        print("empty confidence.csv"); return
    classes = [c[:-len("_confidence")] for c in rows[0] if c.endswith("_confidence")]

    by_vid: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_vid[r["video_path"]].append(r)

    episodes = []
    for vid, chunks in by_vid.items():
        chunks = sorted(chunks, key=lambda r: int(r["chunk_index"]))
        first_argmax: dict[str, int] = {}
        for r in chunks:
            conf = {c: float(r[c + "_confidence"]) for c in classes}
            top = max(conf, key=conf.get)
            first_argmax.setdefault(top, int(r["chunk_index"]))

        rj = Path(vid).parent / "result.json"
        prompt = json.loads(rj.read_text()).get("prompt", "") if rj.exists() else ""
        parent = _prompt_to_task(prompt)

        subs = {}
        for label, event, anom in SUBTASKS[parent]:
            t_ev = first_argmax.get(event)
            t_an = first_argmax.get(anom)
            reached = t_ev is not None
            anomaly_before = t_an is not None and (t_ev is None or t_an < t_ev)
            subs[label] = {
                "event": event, "anomaly": anom,
                "t_event": t_ev, "t_anomaly": t_an,
                "terminal_reached": bool(reached),
                "anomaly_before": bool(anomaly_before),
                "success": bool(reached and not anomaly_before),
            }
        ep = {
            "video_path": vid, "episode": Path(vid).parent.name,
            "seed": _seed_of(vid), "parent_task": parent,
            "num_chunks": len(chunks), "subtasks": subs,
            "argmax_first_chunk": first_argmax,
        }
        episodes.append(ep)
        (Path(vid).parent / f"{Path(vid).stem}_vjepa_subtask.json").write_text(json.dumps(ep, indent=2))

    # aggregate per subtask (across the 30 episodes of its parent task)
    agg: dict[str, dict] = {}
    for parent, subs in SUBTASKS.items():
        eps = [e for e in episodes if e["parent_task"] == parent]
        for label, event, anom in subs:
            recs = [e["subtasks"][label] for e in eps]
            n = len(recs)
            by_frame: dict[str, list[bool]] = defaultdict(list)
            for e in eps:
                by_frame[e["episode"]].append(bool(e["subtasks"][label]["success"]))
            frame_succ = sum(1 for v in by_frame.values() if sum(v) * 2 >= len(v))
            agg[label] = {
                "parent": parent, "event": event, "anomaly": anom, "n": n,
                "n_frames": len(by_frame),
                "terminal_reached": sum(r["terminal_reached"] for r in recs),
                "anomaly_before": sum(r["anomaly_before"] for r in recs),
                "success": sum(r["success"] for r in recs),
                "frame_success": frame_succ,
            }

    out = {"subtasks": agg, "episodes": episodes, "confidence_csv": args.confidence_csv}
    Path(args.out_json).write_text(json.dumps(out, indent=2))

    def pct(a, b):
        return f"{a}/{b} ({100*a/b:.0f}%)" if b else "0/0"

    ordered = [l for l in SUBTASK_ORDER if l in agg]
    print("\n=== cosmos3-policy->FDM (iter_19600) SUBTASK V-JEPA scoring (10 frames x 3 seeds) ===")
    print(f"{'subtask':12s} {'event':11s} {'terminal /30':>15s} {'success(+anom) /30':>19s} {'per-frame /10':>14s}")
    for l in ordered:
        a = agg[l]
        print(f"{l:12s} {a['event']:11s} {pct(a['terminal_reached'],a['n']):>15s} "
              f"{pct(a['success'],a['n']):>19s} {pct(a['frame_success'],a['n_frames']):>14s}")

    rowsh = "".join(
        f"<tr><td>{l}</td><td class=meta>{agg[l]['event']}</td>"
        f"<td>{pct(agg[l]['terminal_reached'],agg[l]['n'])}</td>"
        f"<td>{agg[l]['anomaly_before']}/{agg[l]['n']}</td>"
        f"<td class={'ok' if agg[l]['success'] else 'bad'}>{pct(agg[l]['success'],agg[l]['n'])}</td>"
        f"<td>{pct(agg[l]['frame_success'],agg[l]['n_frames'])}</td></tr>"
        for l in ordered)
    html = f"""<!doctype html><html><head><meta charset=utf-8>
<title>policy&rarr;FDM subtask V-JEPA verdicts (iter_19600)</title><style>
body{{background:#0d1117;color:#c9d1d9;font-family:ui-monospace,Menlo,monospace;margin:24px}}
h1{{color:#e6edf3;font-weight:600}} table{{border-collapse:collapse;margin:14px 0}}
td,th{{border:1px solid #30363d;padding:6px 11px;font-size:13px}} th{{background:#161b22;color:#8b949e}}
.ok{{color:#3fb950}} .bad{{color:#f85149}} .meta{{color:#8b949e}}
</style></head><body>
<h1>cosmos3-policy &rarr; cosmos3-FDM &mdash; SUBTASK V-JEPA verdicts (iter_19600, 10 frames &times; 3 seeds)</h1>
<table><tr><th>subtask</th><th>V-JEPA event</th><th>terminal reached /30</th>
<th>anomaly-before /30</th><th>success (terminal &amp; anomaly-clean) /30</th><th>per-frame /10</th></tr>
{rowsh}</table>
<p class=meta>needle_pickup video &rarr; pickup then handover; needle_throw video &rarr; throw(insertion) then extraction;
knot_tying &rarr; knot_tie. success = event wins argmax in &ge;1 chunk AND the parent anomaly
(pickup/throw/tying_anomaly) does not win argmax before it. handover/extraction have no dedicated
anomaly class, so they inherit their parent action's anomaly.</p>
</body></html>"""
    Path(args.out_html).write_text(html)
    print(f"json -> {args.out_json}\nhtml -> {args.out_html}")


if __name__ == "__main__":
    main()
