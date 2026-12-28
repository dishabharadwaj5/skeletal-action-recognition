"""Stitch NTU clips (MediaPipe keypoints) into one demo JSON, like a combo video.

    python make_demo_json.py A043 A045 A048 --out demo_medical.json
    python make_demo_json.py A003 A018 A004 --out demo_grooming.json
    python predict_video.py --json demo_medical.json --compare

Uses rawdata/mediapipe_json. NOTE: these clips are the training clips, so this is a
demo of the pipeline, not a fair test. For a fair test, use a video of a new person.
"""
import argparse
import glob
import json
import os
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actions", nargs="+", help="NTU actions in order, e.g. A043 A045 A048")
    ap.add_argument("--mediapipe-dir", default="rawdata/mediapipe_json")
    ap.add_argument("--out", default="demo.json")
    a = ap.parse_args()
    files = {}
    for f in glob.glob(os.path.join(a.mediapipe_dir, "*.json")):
        m = re.search(r"A(\d{3})", os.path.basename(f))
        if m:
            files[int(m.group(1))] = f
    frames, t = [], 0
    for act in a.actions:
        n = int(act.upper().lstrip("A"))
        if n not in files:
            raise SystemExit(f"no MediaPipe file for A{n:03d}")
        for fr in json.load(open(files[n]))["frames"]:
            fr = dict(fr); fr["frame"] = t; t += 1
            frames.append(fr)
    doc = {"video": "demo: " + " -> ".join(f"A{int(x.upper().lstrip('A')):03d}" for x in a.actions),
           "num_frames": len(frames), "num_keypoints": 33, "coordinates": ["x", "y", "z"],
           "fps": 30.0, "width": 1920, "height": 1080, "frames": frames}
    json.dump(doc, open(a.out, "w"))
    print(f"wrote {a.out}: {len(frames)} frames ({len(frames) / 30:.1f} s)")


if __name__ == "__main__":
    main()
