"""Draw the action graphs saved by train_complex.py (--model graph) as PNGs.

Each node is one window of the video, labelled with its predicted sub-action
and sized by its importance in the final decision. Arrows are graph edges,
coloured by edge type and drawn thicker where attention is higher.

    python plot_action_graph.py --report runs/complex_graph/test_report.json \
        --out runs/complex_graph/graphs
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

FAMILY = {"next": "adjacent", "prev": "adjacent", "skip_next": "skip",
          "skip_prev": "skip", "similar": "similar"}
STYLE = {"adjacent": ("#2a6fdb", -0.0), "skip": ("#1f9e6b", -0.5), "similar": ("#d1495b", 0.5)}


def draw(item, path):
    imp = item["node_importance"]
    n = len(imp)
    subs = item.get("window_subaction_pred", [""] * n)
    gap = 2.0
    xs = [i * gap for i in range(n)]
    # one curve per (window pair, edge family); width = mean attention both ways
    pairs = {}
    for e in item["edges"]:
        if e["type"] == "self":
            continue
        key = (min(e["from"], e["to"]), max(e["from"], e["to"]), FAMILY[e["type"]])
        pairs.setdefault(key, []).append(e["attention"])
    att = {k: sum(v) / len(v) for k, v in pairs.items()}
    amax = max(list(att.values()) + [1e-6])
    reach_up = max([0.5 * abs(STYLE[f][1]) * (b - a) * gap for (a, b, f) in att if f != "similar"] + [0.6])
    reach_dn = max([0.5 * STYLE["similar"][1] * (b - a) * gap for (a, b, f) in att if f == "similar"] + [0.6])
    W, H = xs[-1] + 2.6, reach_up + reach_dn + 2.2
    fig, ax = plt.subplots(figsize=(1.25 * W, 1.25 * H))
    for (a, b, fam), w in att.items():
        col, rad = STYLE[fam]
        light = fam == "similar"
        ax.add_patch(FancyArrowPatch((xs[a], 0), (xs[b], 0), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-", color=col, alpha=0.35 if light else 0.85,
                                     lw=(0.5 + 2.0 * w / amax) if light else (1.0 + 4.0 * w / amax),
                                     shrinkA=18, shrinkB=18, zorder=2))
    for i in range(n):
        r = 0.45 + 0.6 * imp[i]
        ax.add_patch(plt.Circle((xs[i], 0), r, color="#f4f1ea", ec="#333", lw=1.2, zorder=3))
        ax.text(xs[i], 0.08, subs[i], ha="center", va="center", fontsize=10, zorder=4,
                fontweight="bold")
        ax.text(xs[i], -0.22, f"w{i + 1} · {imp[i]:.2f}", ha="center", va="center",
                fontsize=7, zorder=4, color="#555")
        true = item.get("window_subaction_true")
        if true and true[i] != subs[i]:
            ax.text(xs[i], -0.45, f"(true {true[i]})", ha="center", va="center",
                    fontsize=6.5, zorder=4, color="#b03030")
    for name, (col, _) in STYLE.items():
        ax.plot([], [], color=col, lw=3, label=name)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=9,
              bbox_to_anchor=(0.5, -0.08))
    ok = "correct" if item["true"] == item["pred"] else "WRONG"
    ax.set_title(f"{item['clip']}\ntrue: {item['true']}   predicted: {item['pred']} ({ok})\n"
                 "node = window (predicted sub-action, importance) · line width = attention",
                 fontsize=9)
    ax.set_xlim(-1.3, xs[-1] + 1.3); ax.set_ylim(-reach_dn - 1.0, reach_up + 1.0)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiment", default=None,
                    help="for run_complex.py results.json, e.g. B_real_to_all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = json.load(open(a.report))
    if a.experiment:
        rep = rep[a.experiment]
    items = [x for x in rep.get("explanations", []) if "edges" in x]
    if not items:
        raise SystemExit("no graph explanations in report (was it trained with --model graph?)")
    for i, item in enumerate(items):
        name = os.path.splitext(os.path.basename(str(item["clip"])))[0] or f"clip{i}"
        p = os.path.join(a.out, f"{i:02d}_{name}.png")
        draw(item, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
