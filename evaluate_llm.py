"""Evaluate the LLM stage on the same test videos as the action graph.

    $env:GEMINI_API_KEY="your-key"                        # PowerShell, once per terminal
    python evaluate_llm.py --sources gen heur             # Gemini, all 132 test videos x 2
    python evaluate_llm.py --sources gen --limit 20       # quick try on 20 videos
    python evaluate_llm.py --backend mock                 # code test, no API key needed

Setting = experiment B: the ST-GCN window encoder trained on REAL OpenPose (from
runs/complex_med) names each window; the LLM names the complex action. Inputs are the
test combos as diffusion-generated (gen) or heuristic (heur) skeletons.

Answers are cached (runs/llm_cache.json): if the free-tier daily limit stops the run,
just run the same command again tomorrow and it continues where it stopped.
Results: runs/llm_eval/results_<backend>.json (every video's answer + explanation).
"""
import argparse
import json
import os

import numpy as np
import torch

from llm_recognize import DEFAULT_MODEL, LLM, build_prompt, class_definitions, describe_windows, parse_answer
from skelmap.complex_graph import encode_windows, make_windows, normalize_windows, prepare_sequence
from skelmap.config import STGCNConfig
from skelmap.recognition import STGCN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combos_med")
    ap.add_argument("--run", default="runs/complex_med")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sources", nargs="+", default=["gen", "heur"])
    ap.add_argument("--backend", choices=["gemini", "mock"], default="gemini")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos per source")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between API calls")
    ap.add_argument("--out", default="runs/llm_eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    res_graph = json.load(open(os.path.join(a.run, "results.json")))
    st = res_graph["settings"]
    eck = torch.load(os.path.join(a.run, "encoders", "enc_real.pt"), map_location="cpu", weights_only=False)
    enc = STGCN(60, STGCNConfig(**eck["config"])); enc.load_state_dict(eck["model"]); enc.eval()
    llm = LLM(a.backend, a.model, sleep=a.sleep if a.backend == "gemini" else 0)
    step, fps = st["downsample"], 30.0

    out = {"backend": a.backend, "model": a.model if a.backend == "gemini" else "mock", "sources": {}}
    for src in a.sources:
        d = np.load(os.path.join(a.data, f"{a.split}_{src}.npz"), allow_pickle=True)
        classes = [str(c) for c in d["class_names"]]
        defs = class_definitions(classes)
        n = len(d["y"]) if a.limit is None else min(a.limit, len(d["y"]))
        rows = []
        print(f"\n== {src}: {n} videos ==")
        for i in range(n):
            seq = prepare_sequence(d["X"][i], d["conf"][i], step)
            w, starts = make_windows(seq, st["window"], st["stride"])
            if st.get("norm") == "window":
                w = normalize_windows(w)
            probs = encode_windows(enc, w, "cpu")[:, -60:]
            T = max(len(seq), st["window"])
            ends = list(starts[1:]) + [T]
            prompt = build_prompt(describe_windows(probs, starts, ends, step, fps), defs)
            ans = parse_answer(llm.ask(prompt, defs), classes)
            true_cls = classes[int(d["y"][i])]
            true_cat = "medical" if int(d["category"][i]) else "everyday"
            rows.append({"video": str(d["names"][i]), "true_class": true_cls, "pred_class": ans["complex_action"],
                         "true_category": true_cat, "pred_category": ans["category"],
                         "explanation": ans.get("explanation", ""), "parsed_ok": ans["parsed_ok"],
                         "detected_sequence": ans.get("detected_sequence", [])})
            ok = "ok " if rows[-1]["pred_class"] == true_cls else "XX "
            print(f"  [{i + 1}/{n}] {ok}{rows[-1]['video'][:55]:<55} -> {ans['complex_action']} / {ans['category']}")
        tc = np.array([r["true_category"] == "medical" for r in rows]); pc = np.array([r["pred_category"] == "medical" for r in rows])
        rec = (pc & tc).sum() / tc.sum() if tc.sum() else float("nan")       # nan = no medical videos
        spec = (~pc & ~tc).sum() / (~tc).sum() if (~tc).sum() else float("nan")
        m = {"videos": n,
             "complex_accuracy": float(np.mean([r["pred_class"] == r["true_class"] for r in rows])),
             "category_accuracy": float((pc == tc).mean()),
             "category_balanced_accuracy": float(np.nanmean([rec, spec])),
             "medical_recall": float(rec), "everyday_correct": float(spec),
             "unparseable_answers": int(sum(not r["parsed_ok"] for r in rows))}
        out["sources"][src] = {"metrics": m, "videos": rows}
        json.dump(out, open(os.path.join(a.out, f"results_{a.backend}.json"), "w"), indent=1)

    # comparison with the action graph (experiment B, same encoder, same test videos)
    gB = res_graph.get("B_real_to_all", {})
    print(f"\n============ LLM ({out['model']}) vs action graph — test %, trained on real OpenPose ============")
    print(f"{'input':<8}{'method':<14}{'complex action':>16}{'medical/everyday':>18}{'medical recall':>16}")
    for src in a.sources:
        m = out["sources"][src]["metrics"]
        if src in gB.get("test", {}):
            g = gB["test"][src]["mean"] * 100
            c = gB.get("category", {}).get(src, {})
            ca = c.get("accuracy", {}).get("mean", float("nan")) * 100 if c else float("nan")
            mr = c.get("medical_recall", {}).get("mean", float("nan")) * 100 if c else float("nan")
            print(f"{src:<8}{'graph':<14}{g:>16.1f}{ca:>18.1f}{mr:>16.1f}")
        mr = "—" if m["medical_recall"] != m["medical_recall"] else f"{100 * m['medical_recall']:.1f}"
        print(f"{src:<8}{'LLM':<14}{100 * m['complex_accuracy']:>16.1f}{100 * m['category_accuracy']:>18.1f}{mr:>16}")
    if a.limit:
        print(f"(LLM on the first {a.limit} videos only; graph on all test videos, mean of 3 seeds)")
    print(f"\nAPI calls made this run: {llm.calls}  (cached answers are reused on re-runs)")
    print(f"saved {os.path.join(a.out, f'results_{a.backend}.json')}")


if __name__ == "__main__":
    main()
