"""Build the complex-action dataset straight from the NTU keypoints.

The combo videos were made by concatenating the 60 NTU clips (S002C001P003R001)
in every 3- and 4-action permutation of each class in combo_taxonomy.json.
You already have MediaPipe AND real OpenPose keypoints for those 60 clips, so the
combos are rebuilt here by concatenating keypoint sequences in the same order.
No videos are needed, and every frame's sub-action is known exactly.

Three versions of every combo are written, with identical clip order:
    real  : real OpenPose (from the OpenPose JSON)
    gen   : generated OpenPose (MediaPipe -> your diffusion mapping)
    heur  : heuristic conversion of MediaPipe (copy/average joints, no learning)

Class problems in the taxonomy are handled explicitly (see --identical, --ambiguous):
  * Homecoming_Sequence and Full_Undress_Sequence use the SAME four actions, so all
    48 of their videos are identical -> merged into one class by default
  * a few 3-action videos appear in two classes (e.g. A14-A16-A20 is both
    Outdoor_Departure and Full_Dress_Up) -> dropped by default

With --medical-list medical_sequences.json: EVERYDAY combos come from the team's combo
script (combo_taxonomy.json) minus its classes that contain a medical action (A041-A049);
MEDICAL combos are the team's 100 medical videos (action order taken from each file
name), added as one class, Medical_Sequence. Every combo also gets a category: medical if it
contains any of A041-A049 (NTU's "medical conditions"), otherwise everyday.

Split modes (--split-mode):
  random : per class, 70/15/15 of the permutations                (default)
  k3to4  : train/val on 3-action videos, test on 4-action videos  (harder)
Note: every split reuses the same 60 source clips, so test videos contain clips
seen in training, in new orders/combinations. See the README for what this means.

    python make_combos.py                       # original 22 classes -> data/combos
    python make_combos.py --split-mode k3to4 --out data/combos_k3to4
    python make_combos.py --medical-list medical_sequences.json --out data/combos_med
                                                # medical videos + everyday classes
"""
import argparse
import glob
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch

from prepare_ntu import CLIP_RE, heuristic_np, load_mediapipe, load_openpose
from run_pipeline import fill_missing
from skelmap.keypoints import OP_MIDHIP, OP_NECK
from skelmap.mapping import DiffusionMapper
from skelmap.utils import get_device


MEDICAL = list(range(41, 50))          # NTU's "medical conditions": A041-A049
CATEGORY_NAMES = ["everyday", "medical"]


def fill_np(x, keep):
    if keep.all() or not keep.any():
        return x
    idx = np.nonzero(keep)[0]
    near = idx[np.abs(np.arange(len(keep))[:, None] - idx[None]).argmin(1)]
    return x[near]


def load_clips(mp_dir, op_dir, W, H, max_match):
    """-> {action_number: dict(mp, det, real, real_conf)} with aligned frame counts"""
    op_files = defaultdict(list)
    for f in glob.glob(os.path.join(op_dir, "**", "*_keypoints.json"), recursive=True):
        m = CLIP_RE.search(os.path.basename(f))
        if m:
            op_files[m.group(1)].append(f)
    clips = {}
    for path in sorted(glob.glob(os.path.join(mp_dir, "*.json"))):
        clip, action, mp, det = load_mediapipe(path, W, H)
        key = clip if clip in op_files else next(
            (k for k in op_files if k.endswith(f"A{action:03d}")), None)
        if key is None:
            print(f"  A{action:03d}: no OpenPose found, skipped"); continue
        opf = load_openpose(sorted(op_files[key]))
        T = min(len(mp), len(opf))
        heur = heuristic_np(mp[:T, :, :2] * [W, H])
        real = np.zeros((T, 25, 2), np.float32); conf = np.zeros((T, 25), np.float32)
        keep = np.zeros(T, bool)
        for t in range(T):
            P = opf[t]
            if len(P) == 0:
                continue
            if det[t]:   # pick the OpenPose person matching the MediaPipe skeleton
                torso = np.linalg.norm(heur[t, OP_NECK] - heur[t, OP_MIDHIP]) + 1e-6
                vis = P[..., 2] > 0
                d = np.where(vis, np.linalg.norm(P[..., :2] - heur[t], axis=-1), np.nan)
                err = np.where(vis.sum(1) >= 8, np.nanmean(d, axis=1) / torso, np.inf)
                b = int(np.nanargmin(err)) if np.isfinite(err).any() else -1
                if b < 0 or err[b] > max_match:
                    continue
            else:        # no MediaPipe person: take OpenPose's most complete person
                b = int((P[..., 2] > 0).sum(1).argmax())
            real[t], conf[t], keep[t] = P[b, :, :2], P[b, :, 2], True
        clips[action] = dict(mp=mp[:T], det=det[:T], real=fill_np(real, keep),
                             real_conf=conf * keep[:, None])
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mediapipe-dir", default="rawdata/mediapipe_json")
    ap.add_argument("--openpose-dir", default="rawdata/openpose_json")
    ap.add_argument("--run", default="runs/ntu_mapping", help="trained diffusion mapping")
    ap.add_argument("--gen-cache", default="runs/cv_mapping/gen_cv.npz",
                    help="per-clip generated OpenPose from cv_mapping.py (gen_cv.npz); "
                         "if given, --run is not used")
    ap.add_argument("--taxonomy", default="combo_taxonomy.json")
    ap.add_argument("--out", default="data/combos")
    ap.add_argument("--image-wh", type=float, nargs=2, default=[1920, 1080])
    ap.add_argument("--ddpm-samples", type=int, default=0,
                    help="0 = DDIM only (fast); 8 = full DDPM + DDIM + selection")
    ap.add_argument("--max-match", type=float, default=0.5)
    ap.add_argument("--identical", choices=["merge", "drop", "keep"], default="merge",
                    help="classes with exactly the same action set")
    ap.add_argument("--ambiguous", choices=["drop", "keep"], default="drop",
                    help="videos whose action sequence belongs to more than one class")
    ap.add_argument("--split-mode", choices=["random", "k3to4"], default="random")
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--medical-list", default="",
                    help="medical_sequences.json = use the medical videos for medical actions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W, H = a.image_wh
    tax = {k: [int(x[1:]) for x in v] for k, v in json.load(open(a.taxonomy)).items()}
    report = {"taxonomy_changes": []}
    # the combo script is used for EVERYDAY actions only: its classes that contain a
    # medical action are replaced by the team's medical videos (--medical-list)
    if a.medical_list:
        for name in [n for n, acts in tax.items() if any(x in MEDICAL for x in acts)]:
            tax.pop(name)
            report["taxonomy_changes"].append(f"removed {name} (medical; replaced by the medical videos)")

    # ---- taxonomy fixes -------------------------------------------------------
    groups = defaultdict(list)
    for name, acts in tax.items():
        groups[frozenset(acts)].append(name)
    for acts, names in groups.items():
        if len(names) > 1 and a.identical != "keep":
            for n in names:
                tax.pop(n)
            if a.identical == "merge":
                merged = "_or_".join(n.replace("_Sequence", "") for n in names) + "_Sequence"
                tax[merged] = sorted(acts)
                report["taxonomy_changes"].append(f"merged {names} -> {merged} (same actions)")
            else:
                report["taxonomy_changes"].append(f"dropped {names} (same actions)")
    classes = sorted(tax)

    # ---- every permutation, as in the video generator -------------------------------
    seqs = []
    for name in classes:
        acts = tax[name]
        for k in (3, 4):
            if len(acts) >= k:
                for p in itertools.permutations(acts, k):
                    seqs.append((name, p))
    owners = defaultdict(set)
    for name, p in seqs:
        owners[p].add(name)
    if a.ambiguous == "drop":
        amb = [s for s in seqs if len(owners[s[1]]) > 1]
        seqs = [s for s in seqs if len(owners[s[1]]) == 1]
        report["dropped_ambiguous_videos"] = len(amb)
        report["ambiguous_examples"] = sorted({"-".join(f"A{x}" for x in p) + " in " +
                                               "/".join(sorted(owners[p])) for _, p in amb})[:20]

    # ---- the medical videos: exact action orders from their file names ---------------
    if a.medical_list:
        med = json.load(open(a.medical_list))
        mname = med.get("class_name", "Medical_Sequence")
        classes = sorted(classes + [mname])
        taken = {p for _, p in seqs}
        for v in med["videos"]:
            p = tuple(int(x[1:]) for x in v["actions"])
            if p in taken:
                raise SystemExit(f"{v['video']} repeats a sequence already in the data")
            taken.add(p); seqs.append((mname, p))
        report["medical_videos"] = len(med["videos"])

    # ---- per-clip keypoints, mapped once ---------------------------------------------
    for d_ in (a.mediapipe_dir, a.openpose_dir):
        if not os.path.isdir(d_):
            raise SystemExit(f"folder not found: {d_}")
    print("loading the 60 NTU clips ...")
    clips = load_clips(a.mediapipe_dir, a.openpose_dir, W, H, a.max_match)
    need = sorted({x for _, p in seqs for x in p})
    missing = [x for x in need if x not in clips]
    if missing:
        raise SystemExit(f"missing clips for actions: {missing}")
    cache = np.load(a.gen_cache) if a.gen_cache and os.path.exists(a.gen_cache) else None
    if cache is None:
        print(f"no {a.gen_cache}; mapping with the model in {a.run}")
    if cache is None:
        mapper = DiffusionMapper.load(a.run, get_device(a.device))
        wh = torch.tensor([W, H], dtype=torch.float32)
    for i, act in enumerate(need, 1):
        c = clips[act]
        T = len(c["mp"])
        if cache is not None:
            c["gen"] = cache[f"A{act:03d}"][:T].astype(np.float32)
        else:
            det = torch.as_tensor(c["det"])
            mp = torch.as_tensor(c["mp"])
            res = mapper.map_sequence(mp[det], wh, temporal=True, ddpm_samples=a.ddpm_samples)
            full = torch.zeros(T, 25, 2)
            full[det] = res["openpose_px"]
            c["gen"] = fill_missing(full, det).numpy()
            print(f"  [{i}/{len(need)}] A{act:03d}: {T} frames mapped")
        c["heur"] = fill_np(heuristic_np(c["mp"][:, :, :2] * [W, H]), c["det"]).astype(np.float32)
        c["gen_conf"] = np.repeat(c["det"][:, None].astype(np.float32), 25, 1)

    # per-clip sequences too (used to train the simple-action window encoder)
    acts_sorted = sorted(clips)
    for src in ("real", "gen", "heur"):
        conf = "real_conf" if src == "real" else "gen_conf"
        np.savez_compressed(os.path.join(a.out, f"clips_{src}.npz"),
                            X=np.array([clips[x][src] for x in acts_sorted] + [None], dtype=object)[:-1],
                            conf=np.array([clips[x][conf] for x in acts_sorted] + [None], dtype=object)[:-1],
                            y=np.array([x - 1 for x in acts_sorted], dtype=np.int64),
                            actions=np.array(acts_sorted))

    # ---- build combos -------------------------------------------------------------
    def build(p):
        parts = [clips[x] for x in p]
        out = {s: np.concatenate([c[s] for c in parts]) for s in ("real", "gen", "heur")}
        out["real_conf"] = np.concatenate([c["real_conf"] for c in parts])
        out["gen_conf"] = np.concatenate([c["gen_conf"] for c in parts])
        out["frame_labels"] = np.concatenate([np.full(len(c["mp"]), x - 1) for c, x in zip(parts, p)])
        out["boundaries"] = np.cumsum([0] + [len(c["mp"]) for c in parts])
        return out

    rng = np.random.default_rng(a.seed)
    split_of = {}
    by_cls = defaultdict(list)
    for i, (name, p) in enumerate(seqs):
        by_cls[name].append(i)
    for name, idx in by_cls.items():
        idx = list(rng.permutation(idx))
        if a.split_mode == "k3to4" and any(len(seqs[i][1]) == 4 for i in idx):
            k3 = [i for i in idx if len(seqs[i][1]) == 3]
            for i in idx:
                if len(seqs[i][1]) == 4:
                    split_of[i] = "test"
            nv = max(1, round(0.15 * len(k3)))
            for j, i in enumerate(k3):
                split_of[i] = "val" if j < nv else "train"
        else:
            n = len(idx)
            nt = max(1, round(a.split[2] * n)); nv = max(1, round(a.split[1] * n))
            for j, i in enumerate(idx):
                split_of[i] = "test" if j < nt else "val" if j < nt + nv else "train"

    obj = lambda xs: np.array(list(xs) + [None], dtype=object)[:-1]
    report["clips_per_split"] = {}
    for split in ("train", "val", "test"):
        ids = [i for i in range(len(seqs)) if split_of[i] == split]
        built = [build(seqs[i][1]) for i in ids]
        common = dict(
            y=np.array([classes.index(seqs[i][0]) if seqs[i][0] in classes else -1
                        for i in ids], dtype=np.int64),
            class_names=np.array(classes),
            category=np.array([int(any(x in MEDICAL for x in seqs[i][1])) for i in ids],
                              dtype=np.int64),
            category_names=np.array(CATEGORY_NAMES),
            names=np.array([f"{seqs[i][0]}_k{len(seqs[i][1])}_" +
                            "_".join(f"A{x:03d}" for x in seqs[i][1]) for i in ids]),
            segments=obj([list(seqs[i][1]) for i in ids]),
            frame_labels=obj([b["frame_labels"] for b in built]),
            boundaries=obj([b["boundaries"] for b in built]),
            image_wh=np.tile([W, H], (len(ids), 1)).astype(np.float32))
        for src in ("real", "gen", "heur"):
            conf = "real_conf" if src == "real" else "gen_conf"
            np.savez_compressed(os.path.join(a.out, f"{split}_{src}.npz"),
                                X=obj([b[src] for b in built]), conf=obj([b[conf] for b in built]),
                                **common)
        report["clips_per_split"][split] = {c: int(sum(seqs[i][0] == c for i in ids))
                                            for c in classes}
        n_med = int(common["category"].sum())
        print(f"{split:5s}: {len(ids)} combos ({n_med} medical, {len(ids) - n_med} everyday)")
    report.update(classes=classes, total_combos=len(seqs), medical_actions=MEDICAL, split_mode=a.split_mode,
                  ddpm_samples=a.ddpm_samples,
                  mapping=a.gen_cache or a.run)
    json.dump(report, open(os.path.join(a.out, "combos_report.json"), "w"), indent=1)

    n_med = sum(1 for _, p in seqs if any(x in MEDICAL for x in p))
    print(f"\n{len(classes)} classes, {len(seqs)} combos ({n_med} medical, {len(seqs) - n_med} everyday)")
    for c in report["taxonomy_changes"]:
        print("  " + c)
    if a.ambiguous == "drop":
        print(f"  dropped {report['dropped_ambiguous_videos']} videos that belong to two classes")
    print(f"\n{'class':<44}{'train':>6}{'val':>5}{'test':>5}")
    for c in classes:
        r = report["clips_per_split"]
        print(f"{c:<44}{r['train'][c]:>6}{r['val'][c]:>5}{r['test'][c]:>5}")


if __name__ == "__main__":
    main()
