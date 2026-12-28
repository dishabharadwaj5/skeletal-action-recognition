"""Classify ONE video: medical or everyday, which complex action, and which
sub-actions happen when.

    python predict_video.py --video my_clip.mp4
    python predict_video.py --video my_clip.mp4 --compare      # also show the heuristic
    python predict_video.py --json my_clip_mediapipe.json      # already-extracted keypoints
    python predict_video.py --video my_clip.mp4 --explain gemini   # Gemini explains the decision

Pipeline (same as the experiments, experiment B by default):
    video -> MediaPipe Pose (33 joints per frame)
          -> diffusion model (DDIM) -> OpenPose-style skeleton (25 joints)
          -> 2-second windows -> ST-GCN (sub-action per window)
          -> action graph -> complex action + medical / everyday

Needs: pip install mediapipe opencv-python   (only for --video)
Models used (all in runs/):
    runs/final_mapping/ddim.pt                diffusion model trained on the NTU clips
    runs/complex_med/encoders/enc_real.pt     ST-GCN window encoder (trained on real OpenPose)
    runs/complex_med/B_real_to_all_head.pt    action-graph model with the medical/everyday output
Results are best on videos similar to NTU RGB+D (one person, full body visible,
front-facing camera). On other videos expect lower confidence.
"""
import argparse
import json
import os

import numpy as np
import torch

from prepare_ntu import NTU_ACTIONS
from run_pipeline import fill_missing, load_input
from skelmap.complex_graph import (HEADS, encode_windows, make_windows, normalize_windows,
                                   pad_batch, prepare_sequence)
from skelmap.config import STGCNConfig
from skelmap.diffusion import load_mapping_model
from skelmap.keypoints import (from_frame, mp_to_openpose_heuristic, mp_to_pixels,
                               normalize_mediapipe)
from skelmap.recognition import STGCN


def keypoints_from_video(path, complexity):
    from extract_mediapipe import PoseBackend, extract
    print(f"running MediaPipe on {path} ...")
    d = extract(path, PoseBackend(complexity, model_dir=os.getcwd()))
    T = len(d["frames"])
    mp = np.zeros((T, 33, 4), np.float32)
    det = np.zeros(T, bool)
    for f in d["frames"]:
        if f["detected"]:
            mp[f["frame"], :, :3] = np.asarray(f["keypoints"], np.float32)
            mp[f["frame"], :, 3] = 1.0
            det[f["frame"]] = True
    return torch.as_tensor(mp), torch.as_tensor(det), (d["width"], d["height"]), d["fps"] or 30.0, d


def generated_openpose(mp, det, wh, model_path):
    model, diff, _ = load_mapping_model(model_path)
    mp_n, centre, scale = normalize_mediapipe(mp_to_pixels(mp[det], wh))
    with torch.no_grad():
        pred = diff.ddim_sample(model, mp_n)
    full = torch.zeros(len(mp), 25, 2)
    full[det] = from_frame(pred, centre, scale)
    return fill_missing(full, det)


def heuristic_openpose(mp, det, wh):
    full = torch.zeros(len(mp), 25, 2)
    full[det] = mp_to_openpose_heuristic(mp_to_pixels(mp[det], wh)[..., :2])
    return fill_missing(full, det)


def load_recognizer(run, experiment):
    ck = torch.load(os.path.join(run, f"{experiment}_head.pt"), map_location="cpu", weights_only=False)
    st = ck["settings"]
    eck = torch.load(os.path.join(run, "encoders", f"enc_{ck.get('encoder', 'real')}.pt"),
                     map_location="cpu", weights_only=False)
    enc = STGCN(60, STGCNConfig(**eck["config"])); enc.load_state_dict(eck["model"]); enc.eval()
    head = HEADS[ck["kind"]](ck["d_in"], len(ck["classes"]), d=st["d_model"], layers=st["layers"],
                             skip_hops=st["skip_hops"], knn=st["knn"],
                             num_categories=ck.get("num_categories", 0))
    head.load_state_dict(ck["model"]); head.eval()
    return enc, head, ck, st


def classify(op_px, step, fps, enc, head, ck, st, llm=None):
    seq = prepare_sequence(op_px, None, step)
    w, starts = make_windows(seq, st["window"], st["stride"])
    if st.get("norm") == "window":
        w = normalize_windows(w)
    feats = encode_windows(enc, w, "cpu")
    X, v = pad_batch([feats])
    with torch.no_grad():
        out = head(X, v)
    logits, cat = out if isinstance(out, tuple) else (out, None)
    pc = logits.softmax(-1)[0]
    top = pc.topk(min(3, len(pc)))
    res = {"complex_action": [{"class": ck["classes"][i], "probability": round(float(p), 3)}
                              for p, i in zip(top.values, top.indices)]}
    if cat is not None:
        p = cat.softmax(-1)[0]
        k = int(p.argmax())
        res["category"] = {"label": ck["category_names"][k], "probability": round(float(p[k]), 3),
                           "medical_probability": round(float(p[1]), 3)}
    # sub-action timeline: windows overlap, so each window "owns" the time from its
    # start to the next window's start; consecutive windows with the same action merge
    sub = feats[:, -60:]
    timeline = []
    sec = lambda f: round(f * step / fps, 1)
    T = max(len(seq), st["window"])
    ends = list(starts[1:]) + [T]
    for s, e, probs in zip(starts, ends, sub):
        a = int(probs.argmax()) + 1
        entry = {"action": f"A{a:03d}", "name": NTU_ACTIONS.get(a, ""),
                 "medical": 41 <= a <= 49, "start_s": sec(s), "end_s": sec(e)}
        if timeline and timeline[-1]["action"] == entry["action"]:
            timeline[-1]["end_s"] = entry["end_s"]
        else:
            timeline.append(entry)
    res["sub_actions"] = timeline
    res["windows"] = len(starts)
    if llm is not None:      # LLM stage: name the sequence from the ST-GCN's guesses
        from llm_recognize import build_prompt, class_definitions, describe_windows, parse_answer
        defs = class_definitions(ck["classes"])
        prompt = build_prompt(describe_windows(sub, starts, ends, step, fps), defs)
        res["llm"] = parse_answer(llm.ask(prompt, defs), ck["classes"])
    return res


def show(title, r):
    print(f"\n--- {title} ---")
    if "category" in r:
        c = r["category"]
        print(f"Category:        {c['label'].upper()}  (confidence {c['probability']:.2f})")
    best = r["complex_action"][0]
    print(f"Complex action:  {best['class']}  ({best['probability']:.2f})")
    for alt in r["complex_action"][1:]:
        print(f"                 or {alt['class']}  ({alt['probability']:.2f})")
    print("Sub-actions:")
    for e in r["sub_actions"]:
        flag = "  [medical]" if e["medical"] else ""
        print(f"   {e['start_s']:>5.1f}–{e['end_s']:<5.1f}s  {e['action']} {e['name']}{flag}")
    if "explanation" in r:
        e = r["explanation"]
        print(f"Explanation ({e['source']}):")
        import textwrap
        for line in textwrap.wrap(e["explanation"], 90):
            print("   " + line)
    if "llm" in r:
        l = r["llm"]
        print("LLM (from the sub-action sequence):")
        print(f"   Category:       {l['category'].upper()}")
        print(f"   Complex action: {l['complex_action']}")
        if l.get("explanation"):
            print(f"   Why:            {l['explanation']}")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file (mp4, avi, mov, ...)")
    src.add_argument("--json", help="MediaPipe keypoints JSON (same format as rawdata/mediapipe_json)")
    ap.add_argument("--fps", type=float, default=None, help="override frames per second (JSON default 30)")
    ap.add_argument("--image-wh", type=float, nargs=2, default=None,
                    help="video width height in pixels (only needed for --json; default 1920 1080)")
    ap.add_argument("--mapping", default="runs/final_mapping/ddim.pt")
    ap.add_argument("--run", default="runs/complex_med")
    ap.add_argument("--experiment", default="B_real_to_all")
    ap.add_argument("--compare", action="store_true", help="also classify the heuristic conversion")
    ap.add_argument("--model-complexity", type=int, default=1)
    ap.add_argument("--out", default=None, help="save the result as JSON here")
    ap.add_argument("--explain", choices=["template", "gemini", "mock", "none"], default="template",
                    help="plain-language explanation of the graph's decision: template (offline, "
                         "default) or gemini (needs GEMINI_API_KEY); the decision itself is the graph's")
    ap.add_argument("--llm", choices=["gemini", "mock"], default=None,
                    help="(comparison only) let an LLM make the decision instead of the graph")
    ap.add_argument("--llm-model", default=None, help="Gemini model name (default in llm_recognize.py)")
    a = ap.parse_args()
    from llm_recognize import DEFAULT_MODEL, LLM
    llm = LLM(a.llm, a.llm_model or DEFAULT_MODEL) if a.llm else None
    explainer = None
    if a.explain in ("gemini", "mock"):
        explainer = llm if (llm is not None and llm.backend == a.explain) else \
            LLM(a.explain, a.llm_model or DEFAULT_MODEL)

    if a.video:
        mp, det, wh, fps, _ = keypoints_from_video(a.video, a.model_complexity)
        wh = torch.tensor(wh, dtype=torch.float32)
    else:
        mp, det, wh = load_input(a.json, a.image_wh)
        meta = json.load(open(a.json))
        fps = meta.get("fps") or 30.0
        if wh is None:
            wh = torch.tensor([meta.get("width") or 1920, meta.get("height") or 1080], dtype=torch.float32)
    fps = a.fps or fps
    if int(det.sum()) == 0:
        raise SystemExit("MediaPipe found no person in this video")
    step = max(1, round(fps / 15))                    # the models work at ~15 frames per second
    print(f"{len(mp)} frames at {fps:.0f} fps, person detected in {int(det.sum())} "
          f"({len(mp) / fps:.1f} s of video)")

    enc, head, ck, st = load_recognizer(a.run, a.experiment)
    result = {"input": a.video or a.json, "frames": len(mp), "fps": fps,
              "detected_frames": int(det.sum())}
    def explain(r):
        if a.explain == "none" or "category" not in r:
            return
        from llm_recognize import class_definitions, explain_decision
        decision = {"category": r["category"]["label"], "category_confidence": r["category"]["probability"],
                    "complex_action": r["complex_action"][0]["class"],
                    "complex_confidence": r["complex_action"][0]["probability"]}
        r["explanation"] = explain_decision(decision, r["sub_actions"], class_definitions(ck["classes"]),
                                            explainer)

    result["diffusion"] = classify(generated_openpose(mp, det, wh, a.mapping), step, fps, enc, head, ck, st, llm)
    explain(result["diffusion"])
    show("diffusion-generated OpenPose (our method)", result["diffusion"])
    if a.compare:
        result["heuristic"] = classify(heuristic_openpose(mp, det, wh), step, fps, enc, head, ck, st, llm)
        explain(result["heuristic"])
        show("heuristic conversion (baseline)", result["heuristic"])
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)
        print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
