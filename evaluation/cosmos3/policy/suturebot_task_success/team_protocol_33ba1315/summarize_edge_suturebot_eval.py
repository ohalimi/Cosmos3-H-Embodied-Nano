"""Summarize complete VJEPA results using the cosmos-surg-dvrk event rules.

Rules match cosmos_auto_eval/result_calculation/analyze_eval_results.py:
events must precede anomalies; handover requires pickup; extraction must follow
insertion. Report all five events and complete tasks, with every rollout counted.
"""

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path


def write_gallery(root, summary):
    """Write a local video review page with task, seed, and outcome filters."""
    cards = []
    for episode in summary["episodes"]:
        path = Path(episode["video_path"]).resolve().relative_to(root).as_posix()
        label = "Complete" if episode["success"] else "Incomplete"
        events = ", ".join(f"{name}: {'yes' if ok else 'no'}" for name, ok in episode["subtasks"].items())
        cards.append(
            f'<article data-task="{episode["task"]}" data-seed="{episode["seed"]}" data-outcome="{label}">'
            f'<video controls preload="none" src="{html.escape(path)}"></video>'
            f"<h2>{html.escape(episode['task'].replace('_', ' '))} · seed {episode['seed']}</h2>"
            f"<p>{html.escape(episode['episode'])} · {label}</p><p>{html.escape(events)}</p></article>"
        )
    rows = "".join(
        f"<tr><td>{name}</td><td>{score['successes']} / {score['rollouts']}</td><td>{score['rate']:.1%}</td></tr>"
        for name, score in summary["subtasks"].items()
    )
    task_options = "".join(f"<option>{task}</option>" for task in summary["complete_tasks"])
    seed_options = "".join(f"<option>{seed}</option>" for seed in summary["by_seed"])
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Edge 28,748 · SutureBot evaluation</title>
<style>body{font:16px system-ui;margin:32px;background:#111827;color:#e5e7eb}h1{font-size:28px}
p{color:#b8c4d4}table{border-collapse:collapse;margin:24px 0}td,th{padding:8px 24px 8px 0;text-align:left}
nav{display:flex;gap:20px;flex-wrap:wrap;margin:24px 0}select{padding:6px;margin-left:8px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}
article{padding:16px;background:#1f2937;border-radius:10px}video{width:100%;max-height:360px}
h2{font-size:17px}article p{font-size:14px}article[hidden]{display:none}a{color:#7dd3fc}</style>
<h1>Edge 28,748 · SutureBot monocular</h1>
<p>90 Cosmos2 rollouts · 10 starting frames per task · 3 seeds. VJEPA judges events before anomalies.</p>
<p>Complete means pickup and handover, extraction after insertion, or knot tying, according to the benchmark rules.
These are judgments of simulated videos.</p><p><a href="results.json">Detailed results (JSON)</a></p>
<table><thead><tr><th>Event</th><th>Successes / rollouts</th><th>Rate</th></tr></thead><tbody>ROWS</tbody></table>
<nav><label>Task<select id="task"><option value="">All</option>TASKS</select></label>
<label>Seed<select id="seed"><option value="">All</option>SEEDS</select></label>
<label>Outcome<select id="outcome"><option value="">All</option><option>Complete</option><option>Incomplete</option></select></label>
<span id="count"></span></nav><main>CARDS</main>
<script>function filter(){let count=0;document.querySelectorAll('article').forEach(card=>{
card.hidden=['task','seed','outcome'].some(key=>document.getElementById(key).value&&
document.getElementById(key).value!==card.dataset[key]);if(!card.hidden)count++});
document.getElementById('count').textContent=count+' rollouts';}
document.querySelectorAll('select').forEach(select=>select.addEventListener('change',filter));filter();</script></html>"""
    page = page.replace("ROWS", rows).replace("TASKS", task_options).replace("SEEDS", seed_options)
    page = page.replace("CARDS", "\n".join(cards)).replace(
        "90 Cosmos2 rollouts", f"{summary['rollouts']} Cosmos2 rollouts"
    )
    page = page.replace("Edge 28,748", f"{summary.get('model_label', 'Edge')} {summary['checkpoint_step']:,}")
    frame_count = len({(e["task"], e["episode"]) for e in summary["episodes"]})
    page = page.replace(
        "10 starting frames per task · 3 seeds", f"{frame_count} starting frames · {len(summary['by_seed'])} seeds"
    )
    (root / "gallery.html").write_text(page)


def verdicts(task, row):
    def t(name):
        value = int(row[f"{name}_first_chunk"])
        return value if value > 0 else float("inf")

    if task == "needle_pickup":
        pickup = t("pickup") < t("pickup_anomaly")
        return {"pickup": pickup, "handover": pickup and t("handover") < t("pickup_anomaly")}
    if task == "needle_throw":
        insertion, extraction, anomaly = t("insertion"), t("extraction"), t("throw_anomaly")
        return {"insertion": insertion < anomaly, "extraction": insertion < extraction < anomaly}
    return {"knot_tie": t("knot_tie") < t("tying_anomaly")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--model-label", default="Edge")
    args = parser.parse_args()
    root = args.run_root.resolve()
    params = json.loads(Path((root / "eval_params.path").read_text().strip()).read_text())
    entries = params["evaluation_combinations"]
    assert entries and all(e["status"] == "completed" for e in entries), "Incomplete rollouts"
    rows = {}
    for filename in ("pickup_results.csv", "throw_results.csv", "knot_tying_results.csv"):
        with (root / "vjepa" / filename).open() as handle:
            for row in csv.DictReader(handle):
                video = str(Path(row["video_path"]).resolve())
                assert video not in rows, f"Duplicate score: {video}"
                rows[video] = row
    expected = {str(Path(e["output_path"]).resolve()) for e in entries}
    assert set(rows) == expected, f"Score coverage differs: {len(rows)} scores, {len(expected)} expected"
    totals, by_seed, episodes = defaultdict(list), defaultdict(lambda: defaultdict(list)), []
    terminal = {"needle_pickup": "handover", "needle_throw": "extraction", "knot_tying": "knot_tie"}
    for entry in entries:
        row = rows[str(Path(entry["output_path"]).resolve())]
        assert int(row["num_chunks"]) > 0, f"No scored chunks: {entry['output_path']}"
        subs = verdicts(entry["task"], row)
        for label, success in subs.items():
            totals[label].append(success)
            by_seed[str(entry["seed"])][label].append(success)
        result = {
            "task": entry["task"],
            "episode": entry["episode_name"],
            "seed": entry["seed"],
            "video_path": entry["output_path"],
            "subtasks": subs,
            "success": subs[terminal[entry["task"]]],
            "rule": "cosmos-surg-dvrk anomaly-aware event sequence",
        }
        Path(entry["output_path"].replace("_video.mp4", "_vjepa_result.json")).write_text(
            json.dumps(result, indent=2) + "\n"
        )
        episodes.append(result)

    def stats(values):
        return {"successes": sum(values), "rollouts": len(values), "rate": sum(values) / len(values)}

    summary = {
        "checkpoint_step": args.checkpoint_step
        if args.checkpoint_step is not None
        else int(root.name.removeprefix("iter_")),
        "model_label": args.model_label,
        "rollouts": len(entries),
        "subtasks": {k: stats(v) for k, v in totals.items()},
        "by_seed": {s: {k: stats(v) for k, v in group.items()} for s, group in by_seed.items()},
        "complete_tasks": {task: stats([e["success"] for e in episodes if e["task"] == task]) for task in terminal},
        "episodes": episodes,
    }
    (root / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        f"# {args.model_label} {summary['checkpoint_step']:,} SutureBot monocular evaluation",
        "",
        "Cosmos2 simulated rollouts, judged by VJEPA using the cosmos-surg-dvrk anomaly-aware event rules.",
        "",
        "| Event | Successes / rollouts | Rate |",
        "|---|---:|---:|",
    ]
    for event in ("pickup", "handover", "insertion", "extraction", "knot_tie"):
        s = summary["subtasks"][event]
        lines.append(f"| {event} | {s['successes']} / {s['rollouts']} | {s['rate']:.1%} |")
    (root / "results.md").write_text("\n".join(lines) + "\n")
    write_gallery(root, summary)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
