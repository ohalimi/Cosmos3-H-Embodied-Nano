"""Render the SutureBot task-success slide (Nigel Nelson's layout) from per-event counts.

The team's original plot script was not published; this redraws the same grouped bars
from counts: five events, then the unweighted mean of the five rates after a divider.

Reference bars are read from a private JSON file (see reference_bars.example.json for the
schema); no results are stored in this repository. Each --add appends one model, either from
a results.json written by summarize_edge_suturebot_eval.py, or from five literal counts:

  python render_slide.py --reference /private/path/reference_bars.json --out slide.png \
      --add "My checkpoint 50k=path/to/results.json"

Added models default to black. Measured bars (counts known) get bold one-decimal labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVENTS = ["pickup", "handover", "insertion", "extraction", "knot_tie"]
EVENT_LABELS = ["Pickup", "Handover", "Insertion", "Extraction", "Knot tie"]
TITLE_COLOR = "#1A3A56"
MEASURED_LABEL = "#1A3A56"
REPORTED_LABEL = "#555555"
N = 30  # 10 start images x 3 seeds per event


def load_added(spec: str) -> dict:
    """Parse 'Label=results.json[:#hex]' or 'Label=c1,c2,c3,c4,c5[:#hex]'."""
    label, _, rest = spec.partition("=")
    source, color = rest, "#000000"
    if ":#" in rest:
        source, color = rest.rsplit(":", 1)
    path = Path(source)
    if path.suffix == ".json" and path.exists():
        subs = json.loads(path.read_text())["subtasks"]
        counts = [subs[e]["successes"] for e in EVENTS]
        rollouts = {subs[e]["rollouts"] for e in EVENTS}
        assert rollouts == {N}, f"{path}: expected {N} rollouts per event, got {rollouts}"
    else:
        counts = [int(x) for x in source.split(",")]
    assert len(counts) == 5, f"{label}: need five counts"
    return {"label": label, "color": color, "counts": counts, "kind": "measured", "added": True}


def render(models: list[dict], out: Path, subtitle: str, footnote: list[str]) -> None:
    k = len(models)
    width = 0.84 / k
    scale = min(1.0, 7 / k)  # keep value labels from colliding as columns are added
    centers = list(range(5)) + [5.4]  # Average group sits after a gap
    fig, ax = plt.subplots(figsize=(20.8, 10.4), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.135)

    for i, m in enumerate(models):
        values = [100 * c / N for c in m["counts"]] + [100 * sum(m["counts"]) / (5 * N)]
        xs = [c - 0.42 + width * (i + 0.5) for c in centers]
        ax.bar(xs, values, width * 0.9, color=m["color"], label=m["label"], zorder=3)
        measured = m.get("kind") == "measured"
        for j, (x, v) in enumerate(zip(xs, values)):
            text = f"{v:.1f}%" if (measured or j == 5) else f"{v:.0f}%"
            color = "#000000" if m.get("added") else (MEASURED_LABEL if measured else REPORTED_LABEL)
            ax.text(x, v + 1.0, text, ha="center", va="bottom", fontsize=(9.5 if measured else 9) * scale,
                    color=color, fontweight="bold" if measured else "normal", zorder=4)

    ax.axvline(4.7, color="#D0D0D0", lw=2, zorder=1)
    ax.set_xticks(centers)
    ax.set_xticklabels(EVENT_LABELS + ["Average"], fontsize=17)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", labelsize=13, length=0)
    ax.set_ylabel("Success rate (%)", fontsize=13)
    ax.grid(axis="y", color="#E6E6E6", lw=1.2, zorder=0)
    ax.set_xlim(-0.55, 5.95)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.10), ncol=4, frameon=False, fontsize=13,
              handlelength=2.2, columnspacing=2.2)
    fig.text(0.06, 0.955, "SutureBot task success", fontsize=30, fontweight="bold", color=TITLE_COLOR)
    fig.text(0.06, 0.91, subtitle, fontsize=16, color="#555555")
    for row, line in enumerate(footnote):
        fig.text(0.06, 0.055 - row * 0.025, line, fontsize=11.5, color="#555555" if row == 0 else "#777777")
    fig.savefig(out, facecolor="white")
    print(f"slide -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True, help="private reference_bars.json")
    ap.add_argument("--add", action="append", default=[], help="'Label=results.json' or 'Label=c1,..,c5[:#hex]'")
    ap.add_argument("--subtitle", default="Model comparison with Cosmos3-H-Edge experiment 4 at checkpoints 26,000 and 30,000")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ref = json.loads(args.reference.read_text())
    added = [load_added(s) for s in args.add]
    models = list(ref["models"]) + added

    measured = [m for m in models if m.get("kind") == "measured"]
    counts = "; ".join(f"{m['label']}: " + ", ".join(f"{c}/{N}" for c in m["counts"]) for m in measured)
    footnote = [f"{counts}. {N} trials per task (10 start images x 3 seeds).",
                "Other values reproduced as displayed in the supplied chart. Measured percentages are calculated from counts."]
    render(models, args.out, args.subtitle, footnote)


if __name__ == "__main__":
    main()
