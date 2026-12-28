"""Web UI for the whole pipeline. Opens in your browser.

    pip install gradio mediapipe opencv-python      # once
    python app.py                                   # then open http://127.0.0.1:7860

Two ways to give it input:
  * Your video   - upload any video (one person, full body visible works best)
  * Demo         - pick 2-4 NTU actions; their clips are stitched into one "combo video"
                   (these are training clips, so this shows the pipeline, it is not a fair test)

What it shows: medical / everyday, the complex action, the sub-action timeline,
the skeletons (MediaPipe input next to the diffusion-generated OpenPose),
and a plain-language explanation (offline template or Gemini).
The decision always comes from the action graph; the explanation only describes it.
"""
import glob
import html
import json
import os
import re
import tempfile
import traceback

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from llm_recognize import LLM, class_definitions, explain_decision, readable
from predict_video import (classify, generated_openpose, heuristic_openpose,
                           keypoints_from_video, load_recognizer)
from prepare_ntu import NTU_ACTIONS
from run_pipeline import load_input
from skelmap.keypoints import OP_BONES, mp_to_pixels

MAPPING = "runs/final_mapping/ddim.pt"
RUN = "runs/complex_med"
EXPERIMENT = "B_real_to_all"
MP_DIR = "rawdata/mediapipe_json"
GEMINI_DEFAULT = "gemini-3.5-flash-lite"

# MediaPipe skeleton lines (for drawing only)
MP_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
            (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30),
            (30, 32), (28, 32), (0, 11), (0, 12)]

_models = {}


def models():
    if not _models:
        enc, head, ck, st = load_recognizer(RUN, EXPERIMENT)
        _models.update(enc=enc, head=head, ck=ck, st=st, defs=class_definitions(ck["classes"]))
    return _models


def mp_clip_files():
    files = {}
    for f in glob.glob(os.path.join(MP_DIR, "*.json")):
        m = re.search(r"A(\d{3})", os.path.basename(f))
        if m:
            files[int(m.group(1))] = f
    return files


ACTION_CHOICES = [f"A{a:03d} {NTU_ACTIONS.get(a, '')}" + ("  [medical]" if 41 <= a <= 49 else "")
                  for a in sorted(mp_clip_files())]


def stitched_demo(choices):
    """Stitch the chosen NTU clips into one MediaPipe JSON (like a combo video)."""
    files = mp_clip_files()
    frames, t = [], 0
    for c in choices:
        n = int(c[1:4])
        for fr in json.load(open(files[n]))["frames"]:
            fr = dict(fr); fr["frame"] = t; t += 1
            frames.append(fr)
    doc = {"video": "demo", "num_frames": len(frames), "fps": 30.0, "width": 1920, "height": 1080,
           "frames": frames}
    path = os.path.join(tempfile.mkdtemp(), "demo.json")
    json.dump(doc, open(path, "w"))
    return path


# ---------------------------------------------------------------- drawing
def timeline_figure(sub, total_s, title):
    fig, ax = plt.subplots(figsize=(10, 1.5))
    for e in sub:
        med = e["medical"]
        ax.barh(0, e["end_s"] - e["start_s"], left=e["start_s"], height=0.6,
                color="#d9534f" if med else "#4a7fc1", edgecolor="white")
        w = e["end_s"] - e["start_s"]
        if w > 0.06 * total_s:
            ax.text(e["start_s"] + w / 2, 0, e["name"][:22], ha="center", va="center",
                    fontsize=8, color="white")
    ax.set_xlim(0, max(total_s, 1e-3)); ax.set_yticks([]); ax.set_xlabel("seconds")
    ax.set_title(title, fontsize=10, loc="left")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def skeleton_gif(mp_px, det, op_px, sub, fps, out_path, max_frames=150, panel=320):
    """Side-by-side animation: MediaPipe input (left) and generated OpenPose (right)."""
    T = len(op_px)
    step = max(1, int(np.ceil(T / max_frames)))
    idx = list(range(0, T, step))
    pts = np.concatenate([mp_px[det][:, :, :2].reshape(-1, 2), op_px.reshape(-1, 2)])
    lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
    span = max(hi - lo) * 1.15 + 1e-6
    mid = (lo + hi) / 2

    def to_xy(p):
        q = (p - mid) / span * (panel - 20) + panel / 2
        return [(float(x), float(y)) for x, y in q]

    try:
        font = ImageFont.load_default(size=14)
    except TypeError:                     # older Pillow
        font = ImageFont.load_default()
    frames = []
    for t in idx:
        im = Image.new("RGB", (panel * 2 + 10, panel + 40), "white")
        d = ImageDraw.Draw(im)
        d.text((8, 6), "MediaPipe input (33 joints)", fill=(90, 90, 90), font=font)
        d.text((panel + 18, 6), "Generated OpenPose (25 joints)", fill=(40, 80, 160), font=font)
        if det[t]:
            p = to_xy(mp_px[t, :, :2])
            p = [(x, y + 20) for x, y in p]
            for a, b in MP_EDGES:
                d.line([p[a], p[b]], fill=(120, 120, 120), width=3)
            for x, y in p[11:]:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(80, 80, 80))
        q = [(x + panel + 10, y + 20) for x, y in to_xy(op_px[t])]
        for a, b in OP_BONES:
            d.line([q[a], q[b]], fill=(60, 110, 200), width=3)
        for x, y in q:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(30, 60, 140))
        sec = t / fps
        cur = next((e for e in sub if e["start_s"] <= sec <= e["end_s"]), None)
        label = f"{sec:4.1f} s   " + (f"{cur['action']} {cur['name']}" if cur else "")
        color = (200, 40, 40) if cur and cur["medical"] else (30, 30, 30)
        d.text((8, panel + 22), label + ("   [medical]" if cur and cur["medical"] else ""),
               fill=color, font=font)
        frames.append(im)
    dur = int(1000 * step / fps)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=dur, loop=0)
    return out_path


def result_card(r, title):
    c, best = r["category"], r["complex_action"][0]
    med = c["label"] == "medical"
    bg, fg = ("#fbe9e9", "#a12622") if med else ("#e8f3ea", "#1e6b33")
    alts = "".join(f"<li>{html.escape(readable(a['class']))} &nbsp;<span style='opacity:.7'>"
                   f"{a['probability']:.2f}</span></li>" for a in r["complex_action"][1:])
    low = "" if best["probability"] >= 0.6 else \
        "<div style='margin-top:8px;color:#8a5a00'>Low confidence, please check this result.</div>"
    return f"""
<div style="border:1px solid #ddd;border-radius:10px;padding:16px;background:#fff;color:#222">
  <div style="font-size:13px;opacity:.7;margin-bottom:6px">{html.escape(title)}</div>
  <div style="display:inline-block;padding:6px 14px;border-radius:20px;background:{bg};color:{fg};
       font-weight:700;font-size:18px">{c['label'].upper()} &nbsp;{c['probability']:.2f}</div>
  <div style="margin-top:12px;font-size:20px;font-weight:600">{html.escape(readable(best['class']))}
       <span style="font-size:15px;opacity:.7"> confidence {best['probability']:.2f}</span></div>
  <div style="margin-top:6px;font-size:13px;opacity:.8">Other possibilities:<ul style="margin:4px 0">{alts}</ul></div>
  {low}
</div>"""


# ---------------------------------------------------------------- main action
def analyse(video, demo_choices, input_mode, explain_mode, gemini_model, api_key, compare,
            progress=gr.Progress()):
    empty = (None,) * 7
    try:
        if api_key and api_key.strip():
            os.environ["GEMINI_API_KEY"] = api_key.strip()
        progress(0.05, desc="reading keypoints")
        if input_mode == "Your video":
            if not video:
                raise gr.Error("Upload a video first.")
            progress(0.1, desc="running MediaPipe on the video (this takes a while)")
            mp, det, wh, fps, _ = keypoints_from_video(video, 1)
            wh = torch.tensor(wh, dtype=torch.float32)
        else:
            if not demo_choices or len(demo_choices) < 2:
                raise gr.Error("Pick at least 2 actions for the demo.")
            mp, det, wh = load_input(stitched_demo(demo_choices), None)
            wh = torch.tensor([1920.0, 1080.0])
            fps = 30.0
        if int(det.sum()) == 0:
            raise gr.Error("MediaPipe found no person in this video.")
        step = max(1, round(fps / 15))
        m = models()

        progress(0.4, desc="diffusion model: MediaPipe -> OpenPose")
        op = generated_openpose(mp, det, wh, MAPPING)
        progress(0.6, desc="action graph: recognising actions")
        r = classify(op, step, fps, m["enc"], m["head"], m["ck"], m["st"])

        progress(0.75, desc="writing the explanation")
        decision = {"category": r["category"]["label"], "category_confidence": r["category"]["probability"],
                    "complex_action": r["complex_action"][0]["class"],
                    "complex_confidence": r["complex_action"][0]["probability"]}
        note = ""
        if explain_mode == "Gemini":
            try:
                llm = LLM("gemini", gemini_model or GEMINI_DEFAULT, max_retries=3)
                e = explain_decision(decision, r["sub_actions"], m["defs"], llm)
            except BaseException as ex:          # no key / quota / network -> offline text
                e = explain_decision(decision, r["sub_actions"], m["defs"], None)
                note = f"\n\n*Gemini was not available ({str(ex)[:150]}), so the offline explanation is shown.*"
        else:
            e = explain_decision(decision, r["sub_actions"], m["defs"], None)
        r["explanation"] = e
        expl_md = f"**Why:** {e['explanation']}\n\n<sub>Explanation source: {e['source']}. " \
                  f"The decision itself comes from the action graph.</sub>{note}"

        total_s = len(op) / fps
        fig = timeline_figure(r["sub_actions"], total_s, "")

        progress(0.85, desc="drawing skeletons")
        mp_px = mp_to_pixels(mp, wh).numpy()
        gif = skeleton_gif(mp_px, det.numpy(), op.numpy(), r["sub_actions"], fps,
                           os.path.join(tempfile.mkdtemp(), "skeletons.gif"))

        cmp_html = ""
        if compare:
            progress(0.92, desc="heuristic baseline")
            rh = classify(heuristic_openpose(mp, det, wh), step, fps, m["enc"], m["head"], m["ck"], m["st"])
            r_h = {"category": rh["category"], "complex_action": rh["complex_action"]}
            cmp_html = result_card(r_h, "Baseline: rule-based (heuristic) conversion, for comparison")
            r["heuristic"] = rh

        info = (f"{len(op)} frames at {fps:.0f} fps ({total_s:.1f} s), person found in "
                f"{int(det.sum())} frames, {r['windows']} two-second windows.")
        result_json = os.path.join(tempfile.mkdtemp(), "result.json")
        json.dump(r, open(result_json, "w"), indent=1)
        return (result_card(r, "Our method: diffusion-generated OpenPose -> action graph"),
                expl_md, fig, gif, cmp_html, info, result_json)
    except gr.Error:
        raise
    except Exception as ex:
        traceback.print_exc()
        raise gr.Error(f"Something went wrong: {ex}")


# ---------------------------------------------------------------- layout
def build():
    with gr.Blocks(title="Medical & Everyday Action Recognition") as demo:
        gr.Markdown("# Medical & Everyday Action Recognition\n"
                    "MediaPipe skeleton → diffusion model (OpenPose skeleton) → ST-GCN + action graph → "
                    "decision + plain-language explanation")
        with gr.Row():
            with gr.Column(scale=1):
                input_mode = gr.Radio(["Your video", "Demo (stitched NTU clips)"], value="Your video",
                                      label="Input")
                video = gr.Video(label="Video (one person, full body visible)", sources=["upload"])
                demo_choices = gr.Dropdown(ACTION_CHOICES, multiselect=True, max_choices=4, visible=False,
                                           label="Pick 2–4 actions, in order",
                                           value=[c for c in ACTION_CHOICES if c[:4] in ("A043", "A045", "A048")])
                gr.Markdown("<sub>Demo clips were used in training, so the demo shows the pipeline "
                            "working, not a fair test.</sub>", visible=True)
                with gr.Accordion("Settings", open=False):
                    explain_mode = gr.Radio(["Offline", "Gemini"], value="Offline", label="Explanation")
                    gemini_model = gr.Textbox(GEMINI_DEFAULT, label="Gemini model")
                    api_key = gr.Textbox("", type="password", label="Gemini API key (only if not already set)")
                    compare = gr.Checkbox(False, label="Also show the rule-based (heuristic) baseline")
                run = gr.Button("Analyse", variant="primary")
                info = gr.Markdown()
            with gr.Column(scale=2):
                card = gr.HTML()
                expl = gr.Markdown()
                timeline = gr.Plot(label="Sub-actions over time (red = medical sign)")
                skel = gr.Image(label="Skeletons", type="filepath")
                cmp = gr.HTML()
                download = gr.File(label="Full result (JSON)")

        def switch(mode):
            demo_mode = mode != "Your video"
            return gr.update(visible=not demo_mode), gr.update(visible=demo_mode)
        input_mode.change(switch, input_mode, [video, demo_choices])
        run.click(analyse, [video, demo_choices, input_mode, explain_mode, gemini_model, api_key, compare],
                  [card, expl, timeline, skel, cmp, info, download])
    return demo


if __name__ == "__main__":
    models()             # load once at start-up so the first click is fast
    build().launch()
