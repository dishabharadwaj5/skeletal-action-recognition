"""Complex-action videos (as MediaPipe JSON) -> OpenPose-aligned training files.

Expected layout — one MediaPipe JSON per video (same format as the NTU exports),
one top-level folder per complex-action class; deeper nesting is fine:

    combo_json/
      medical/Medical_Sequence/medical_001_A043_A045_A048.json
      Seated_Desk_Sequence/Seated_Desk_Sequence_001.json
      Full_Undress_Sequence/...

For every video this script
  1. loads the MediaPipe keypoints (undetected frames are skipped and filled from
     the nearest detected frame afterwards)
  2. DROPS EXACT DUPLICATES — two videos with identical keypoints are the same
     video, and keeping both would leak test clips into training
  3. maps MediaPipe -> OpenPose with your trained diffusion layer
     (--ddpm-samples 0 = fast DDIM-only mode; 8 = full DDPM+DDIM+selection)
  4. stores the OpenPose-aligned clip, its class, and — if the file name lists
     NTU actions like _A043_A045_A048 — the ordered simple-action segments

and writes a split that is stratified by class and never puts duplicates in
different splits:

    complex_{train,val,test}.npz   X [T,25,2] px (object array), conf, y, class_names,
                                   names, segments, mp (raw MediaPipe, for reference)
    complex_report.json            clips per class/split, duplicates, skipped files

Mapping results are cached per video (--cache), so re-running is fast.

    python prepare_complex.py --root combo_json --run runs/ntu_mapping \
        --out data/complex --image-wh 1920 1080 --ddpm-samples 0
"""
import argparse
import glob
import hashlib
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch

from run_pipeline import fill_missing, load_input
from skelmap.mapping import DiffusionMapper
from skelmap.utils import get_device


def keypoint_hash(mp: torch.Tensor) -> str:
    return hashlib.md5(np.round(mp.numpy(), 4).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder of class folders with MediaPipe JSONs")
    ap.add_argument("--run", default="runs/ntu_mapping")
    ap.add_argument("--out", default="data/complex")
    ap.add_argument("--image-wh", type=float, nargs=2, default=[1920, 1080],
                    help="only the aspect ratio matters (skeletons are torso-normalised)")
    ap.add_argument("--ddpm-samples", type=int, default=0,
                    help="0 = DDIM only (fast); 8 = full DDPM + DDIM + selection")
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--cache", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    device = get_device(a.device)
    wh = torch.tensor(a.image_wh, dtype=torch.float32)

    files = sorted(glob.glob(os.path.join(a.root, "**", "*.json"), recursive=True))
    classes = sorted({os.path.relpath(f, a.root).split(os.sep)[0] for f in files
                      if os.sep in os.path.relpath(f, a.root)})
    if not classes:
        raise SystemExit(f"no class folders with .json files under {a.root}")
    print(f"{len(files)} JSON files, {len(classes)} classes")

    mapper = DiffusionMapper.load(a.run, device)
    seen, clips = {}, []
    report = {"duplicates": [], "skipped": [], "classes": classes}
    for i, f in enumerate(files):
        rel = os.path.relpath(f, a.root)
        if os.sep not in rel:
            report["skipped"].append({"file": rel, "reason": "not inside a class folder"}); continue
        cls = rel.split(os.sep)[0]
        try:
            mp, det, _ = load_input(f, None)
        except Exception as e:   # not a MediaPipe export
            report["skipped"].append({"file": rel, "reason": f"unreadable: {e}"}); continue
        if int(det.sum()) < a.min_frames:
            report["skipped"].append({"file": rel, "reason": f"only {int(det.sum())} detected frames"})
            continue
        h = keypoint_hash(mp)
        if h in seen:
            report["duplicates"].append({"file": rel, "same_as": seen[h]}); continue
        seen[h] = rel

        cpath = os.path.join(cache, h + f"_k{a.ddpm_samples}.npz")
        if os.path.exists(cpath):
            op_px = torch.as_tensor(np.load(cpath)["op"])
        else:
            res = mapper.map_sequence(mp[det], wh, temporal=True, ddpm_samples=a.ddpm_samples)
            full = torch.zeros(len(mp), 25, 2)
            full[det] = res["openpose_px"]
            op_px = fill_missing(full, det)
            np.savez_compressed(cpath, op=op_px.numpy())
        segs = [int(s) for s in re.findall(r"_A(\d{3})", os.path.basename(f))]
        clips.append(dict(name=rel, cls=cls, y=classes.index(cls), X=op_px.numpy(),
                          conf=det.float()[:, None].expand(-1, 25).numpy(),
                          mp=mp.numpy(), segments=segs))
        print(f"[{i + 1}/{len(files)}] {rel}  T={len(mp)}  detected={int(det.sum())}")

    # stratified split by class
    rng = np.random.default_rng(a.seed)
    by_cls = defaultdict(list)
    for c in clips:
        by_cls[c["y"]].append(c)
    parts = {"train": [], "val": [], "test": []}
    for y, cs in by_cls.items():
        idx = rng.permutation(len(cs))
        n = len(cs)
        n_te = max(1, round(a.split[2] * n)) if n >= 3 else 0
        n_va = max(1, round(a.split[1] * n)) if n >= 3 else 0
        parts["test"] += [cs[j] for j in idx[:n_te]]
        parts["val"] += [cs[j] for j in idx[n_te:n_te + n_va]]
        parts["train"] += [cs[j] for j in idx[n_te + n_va:]]

    obj = lambda xs: np.array(xs + [None], dtype=object)[:-1]   # keep ragged arrays ragged
    report["clips"] = {}
    for split, cs in parts.items():
        np.savez_compressed(
            os.path.join(a.out, f"complex_{split}.npz"),
            X=obj([c["X"] for c in cs]), conf=obj([c["conf"] for c in cs]),
            mp=obj([c["mp"] for c in cs]), segments=obj([c["segments"] for c in cs]),
            y=np.array([c["y"] for c in cs], dtype=np.int64),
            names=np.array([c["name"] for c in cs]), class_names=np.array(classes),
            image_wh=np.tile(a.image_wh, (len(cs), 1)).astype(np.float32))
        report["clips"][split] = {cl: sum(c["cls"] == cl for c in cs) for cl in classes}

    total = defaultdict(int)
    for d in report["duplicates"]:
        total[d["file"].split(os.sep)[0]] += 1
    report["duplicates_per_class"] = dict(total)
    json.dump(report, open(os.path.join(a.out, "complex_report.json"), "w"), indent=1)

    print(f"\nkept {len(clips)} unique clips, dropped {len(report['duplicates'])} duplicates, "
          f"skipped {len(report['skipped'])}")
    print(f"{'class':<36}{'train':>6}{'val':>5}{'test':>5}{'dupes':>6}")
    for cl in classes:
        print(f"{cl:<36}{report['clips']['train'][cl]:>6}{report['clips']['val'][cl]:>5}"
              f"{report['clips']['test'][cl]:>5}{total.get(cl, 0):>6}")
    few = [cl for cl in classes if sum(report["clips"][s][cl] for s in parts) < 5]
    if few:
        print(f"\nWARNING: fewer than 5 unique clips for: {', '.join(few)}")


if __name__ == "__main__":
    main()
