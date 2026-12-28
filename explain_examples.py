"""Graph decision + plain-language explanation for example test videos (one per class),
saved as a Markdown table you can paste into the report.

    python explain_examples.py                      # offline template explanations
    python explain_examples.py --explain gemini     # Gemini explanations (needs GEMINI_API_KEY)

The DECISION always comes from the action graph (runs/complex_med, experiment B);
the explanation only describes it. Input: test videos as diffusion-generated skeletons.
"""
import argparse
import json
import os

import numpy as np

from llm_recognize import DEFAULT_MODEL, LLM, class_definitions, explain_decision, readable
from predict_video import classify, load_recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combos_med")
    ap.add_argument("--source", default="gen", choices=["gen", "heur", "real"])
    ap.add_argument("--run", default="runs/complex_med")
    ap.add_argument("--explain", choices=["template", "gemini", "mock"], default="template")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--out", default="runs/explanations")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    enc, head, ck, st = load_recognizer(a.run, "B_real_to_all")
    defs = class_definitions(ck["classes"])
    llm = None if a.explain == "template" else LLM(a.explain, a.model, sleep=4 if a.explain == "gemini" else 0)
    d = np.load(os.path.join(a.data, f"test_{a.source}.npz"), allow_pickle=True)
    picked, count = [], {}
    for i, y in enumerate(d["y"].tolist()):
        if count.get(y, 0) < a.per_class:
            picked.append(i); count[y] = count.get(y, 0) + 1

    rows = []
    for n, i in enumerate(picked, 1):
        r = classify(d["X"][i], st["downsample"], 30.0, enc, head, ck, st)
        decision = {"category": r["category"]["label"], "category_confidence": r["category"]["probability"],
                    "complex_action": r["complex_action"][0]["class"],
                    "complex_confidence": r["complex_action"][0]["probability"]}
        e = explain_decision(decision, r["sub_actions"], defs, llm)
        true_cls = str(d["class_names"][int(d["y"][i])])
        rows.append({"video": str(d["names"][i]), "true": true_cls, **decision,
                     "correct": decision["complex_action"] == true_cls,
                     "detected": [s["name"] for s in r["sub_actions"]], **e})
        print(f"[{n}/{len(picked)}] {'ok' if rows[-1]['correct'] else 'XX'} {rows[-1]['video']}")
        print(f"     {e['explanation']}")

    tag = a.explain if a.explain != "gemini" else f"gemini_{a.model}"
    json.dump(rows, open(os.path.join(a.out, f"examples_{a.source}_{tag}.json"), "w"), indent=1)
    md = ["| Video (true sequence) | Decision | Explanation |", "|---|---|---|"]
    for r in rows:
        mark = "" if r["correct"] else " ✗"
        md.append(f"| {r['video']} | {r['category'].upper()}, {readable(r['complex_action'])} "
                  f"({r['complex_confidence']:.2f}){mark} | {r['explanation']} |")
    path = os.path.join(a.out, f"examples_{a.source}_{tag}.md")
    open(path, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
