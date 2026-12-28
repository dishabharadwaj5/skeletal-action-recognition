"""Convert NTU RGB+D MediaPipe + OpenPose JSON exports into the pipeline's .npz files.

Expected inputs
---------------
MediaPipe : one JSON per clip, e.g. A001_mediapipe_keypoints.json
            {"video": ".../S002C001P003R001A001_rgb.avi", "num_frames": 81,
             "coordinates": ["x","y","z"],
             "frames": [{"frame": 0, "detected": true, "keypoints": [[x,y,z] * 33]}, ...]}
OpenPose  : one JSON per frame (BODY_25), e.g.
            S002C001P003R001A001_rgb_000000000000_keypoints.json
            {"people": [{"pose_keypoints_2d": [x,y,c] * 25, ...}, ...]}

What it does
------------
* pairs frame t of MediaPipe with frame t of OpenPose (offset 0 — checked: no
  better offset exists), keeping only frames present in both
* MediaPipe exports carry no visibility, so detected frames get visibility 1
  and undetected frames are dropped
* when OpenPose finds several people (NTU A050–A060 are two-person actions),
  the person closest to the MediaPipe skeleton is used; frames where even the
  closest person is far away (> --max-match torso lengths) are dropped
* splits by CLIP, not by frame, so test frames never come from a training clip

Outputs (in --out)
------------------
pairs_{train,val,test}.npz   diffusion / selector training + mapping evaluation
mp_clips_{train,val,test}.npz full MediaPipe clips + OpenPose GT, for the pipeline
clips_index.json             which clip went where, frame counts, drop reasons

    python prepare_ntu.py --mediapipe-dir "rawdata/mp/mediapipe json" \
        --openpose-dir rawdata/op --out data/ntu
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from skelmap.keypoints import MP_TO_OP, OP_MIDHIP, OP_NECK

NTU_ACTIONS = {
    1: "drink water", 2: "eat meal/snack", 3: "brushing teeth", 4: "brushing hair",
    5: "drop", 6: "pickup", 7: "throw", 8: "sitting down", 9: "standing up",
    10: "clapping", 11: "reading", 12: "writing", 13: "tear up paper", 14: "wear jacket",
    15: "take off jacket", 16: "wear a shoe", 17: "take off a shoe", 18: "wear on glasses",
    19: "take off glasses", 20: "put on a hat/cap", 21: "take off a hat/cap", 22: "cheer up",
    23: "hand waving", 24: "kicking something", 25: "reach into pocket", 26: "hopping",
    27: "jump up", 28: "make a phone call", 29: "playing with phone/tablet",
    30: "typing on a keyboard", 31: "pointing to something", 32: "taking a selfie",
    33: "check time (from watch)", 34: "rub two hands together", 35: "nod head/bow",
    36: "shake head", 37: "wipe face", 38: "salute", 39: "put the palms together",
    40: "cross hands in front", 41: "sneeze/cough", 42: "staggering", 43: "falling",
    44: "touch head (headache)", 45: "touch chest", 46: "touch back (backache)",
    47: "touch neck (neckache)", 48: "nausea or vomiting", 49: "use a fan / feeling warm",
    50: "punching/slapping other person", 51: "kicking other person",
    52: "pushing other person", 53: "pat on back of other person",
    54: "point finger at other person", 55: "hugging other person",
    56: "giving something to other person", 57: "touch other person's pocket",
    58: "handshaking", 59: "walking towards each other", 60: "walking apart from each other",
}
CLIP_RE = re.compile(r"(S\d{3}C\d{3}P\d{3}R\d{3}A\d{3})")


def heuristic_np(mp_xy):
    return np.stack([mp_xy[..., list(idx), :].mean(-2) for idx in MP_TO_OP], -2)


def load_mediapipe(path, W, H):
    d = json.load(open(path))
    m = CLIP_RE.search(d.get("video", "")) or CLIP_RE.search(os.path.basename(path))
    action = re.search(r"A(\d{3})", os.path.basename(path)).group(1)
    clip = m.group(1) if m else f"A{action}"
    T = len(d["frames"])
    mp = np.zeros((T, 33, 4), np.float32)
    detected = np.zeros(T, bool)
    for f in d["frames"]:
        t = f["frame"]
        if t >= T:
            continue
        if f.get("detected") and f.get("keypoints"):
            kp = np.asarray(f["keypoints"], np.float32)
            mp[t, :, :kp.shape[1]] = kp[:, :3]
            mp[t, :, 3] = kp[:, 3] if kp.shape[1] > 3 else 1.0   # no visibility exported
            detected[t] = True
    return clip, int(action), mp, detected


def load_openpose(files):
    """files sorted by frame index -> list (per frame) of [P,25,3] arrays."""
    frames = {}
    for f in files:
        idx = int(re.search(r"_(\d{12})_keypoints", f).group(1))
        ppl = json.load(open(f)).get("people", [])
        arr = [np.asarray(p["pose_keypoints_2d"], np.float32).reshape(25, 3) for p in ppl
               if len(p.get("pose_keypoints_2d", [])) == 75]
        frames[idx] = np.stack(arr) if arr else np.zeros((0, 25, 3), np.float32)
    n = max(frames) + 1 if frames else 0
    return [frames.get(i, np.zeros((0, 25, 3), np.float32)) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mediapipe-dir", default="rawdata/mediapipe_json")
    ap.add_argument("--openpose-dir", default="rawdata/openpose_json")
    ap.add_argument("--out", default="data/ntu")
    ap.add_argument("--image-wh", type=float, nargs=2, default=[1920, 1080],
                    help="NTU RGB videos are 1920x1080")
    ap.add_argument("--max-match", type=float, default=0.5,
                    help="drop frame if best OpenPose person is further than this (torso units)")
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W, H = a.image_wh
    os.makedirs(a.out, exist_ok=True)

    op_files = defaultdict(list)
    for f in glob.glob(os.path.join(a.openpose_dir, "**", "*_keypoints.json"), recursive=True):
        m = CLIP_RE.search(os.path.basename(f))
        if m:
            op_files[m.group(1)].append(f)

    clips, index = [], []
    for path in sorted(glob.glob(os.path.join(a.mediapipe_dir, "*.json"))):
        clip, action, mp, detected = load_mediapipe(path, W, H)
        key = clip if clip in op_files else next(
            (k for k in op_files if k.endswith(f"A{action:03d}")), None)
        info = {"clip": key or clip, "action": action, "action_name": NTU_ACTIONS.get(action, ""),
                "mediapipe_frames": len(mp)}
        if key is None:
            info["status"] = "no OpenPose frames found"; index.append(info); continue
        op_frames = load_openpose(sorted(op_files[key]))
        T = min(len(mp), len(op_frames))
        op = np.zeros((T, 25, 2), np.float32); conf = np.zeros((T, 25), np.float32)
        keep = np.zeros(T, bool); drops = defaultdict(int)
        mp_px = mp[:T, :, :2] * [W, H]
        heur = heuristic_np(mp_px)
        for t in range(T):
            if not detected[t]:
                drops["mediapipe_not_detected"] += 1; continue
            P = op_frames[t]
            if len(P) == 0:
                drops["openpose_no_person"] += 1; continue
            torso = np.linalg.norm(heur[t, OP_NECK] - heur[t, OP_MIDHIP]) + 1e-6
            vis = P[..., 2] > 0
            d = np.where(vis, np.linalg.norm(P[..., :2] - heur[t], axis=-1), np.nan)
            err = np.nanmean(d, axis=1) / torso
            err = np.where(vis.sum(1) >= 8, err, np.inf)
            best = int(np.nanargmin(err)) if np.isfinite(err).any() else -1
            if best < 0 or err[best] > a.max_match:
                drops["no_matching_person"] += 1; continue
            if P[best, OP_NECK, 2] <= 0 or P[best, OP_MIDHIP, 2] <= 0:
                drops["openpose_missing_torso"] += 1   # still usable for mapping
            op[t], conf[t], keep[t] = P[best, :, :2], P[best, :, 2], True
        info.update(openpose_frames=len(op_frames), paired_frames=int(keep.sum()),
                    dropped=dict(drops), status="ok")
        index.append(info)
        clips.append(dict(clip=key, action=action, mp=mp[:T], op=op, conf=conf, keep=keep))

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(clips))
    n_tr = int(round(a.split[0] * len(clips))); n_va = int(round(a.split[1] * len(clips)))
    parts = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
    clip_split = {}
    for split, ids in parts.items():
        sel = [clips[i] for i in ids]
        for c in sel:
            clip_split[c["clip"]] = split
        k = [c["keep"] for c in sel]
        pairs = dict(
            mp=np.concatenate([c["mp"][m] for c, m in zip(sel, k)]),
            op=np.concatenate([c["op"][m] for c, m in zip(sel, k)]),
            op_conf=np.concatenate([c["conf"][m] for c, m in zip(sel, k)]),
            clip=np.concatenate([[c["clip"]] * int(m.sum()) for c, m in zip(sel, k)]),
            frame=np.concatenate([np.nonzero(m)[0] for m in k]))
        pairs["image_wh"] = np.tile([W, H], (len(pairs["mp"]), 1)).astype(np.float32)
        np.savez_compressed(os.path.join(a.out, f"pairs_{split}.npz"), **pairs)
        # variable-length clips stored as object arrays
        np.savez_compressed(
            os.path.join(a.out, f"mp_clips_{split}.npz"),
            mp=np.array([c["mp"] for c in sel], dtype=object),
            X=np.array([c["op"] for c in sel], dtype=object),
            conf=np.array([c["conf"] * c["keep"][:, None] for c in sel], dtype=object),
            y=np.array([c["action"] - 1 for c in sel]),
            clip=np.array([c["clip"] for c in sel]),
            image_wh=np.tile([W, H], (len(sel), 1)).astype(np.float32),
            class_names=np.array([NTU_ACTIONS[i] for i in range(1, 61)]))
        print(f"{split:5s}: {len(sel):2d} clips, {len(pairs['mp']):5d} paired frames")
    for info in index:
        info["split"] = clip_split.get(info["clip"])
    json.dump(index, open(os.path.join(a.out, "clips_index.json"), "w"), indent=1)
    tot = defaultdict(int)
    for info in index:
        for k, v in info.get("dropped", {}).items():
            tot[k] += v
    print("dropped frames:", dict(tot))
    print("problems:", [i for i in index if i.get("status") != "ok"] or "none")


if __name__ == "__main__":
    main()
