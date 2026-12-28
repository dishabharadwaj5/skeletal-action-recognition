"""Cross-validated diffusion mapping: every NTU clip gets generated OpenPose from a
model that never saw that clip.

  1. split the 60 clips into K folds (by clip)
  2. for fold f: train the DDIM mapping model on the other folds' paired frames
     (15% of those clips held out for checkpoint selection)
  3. map every frame of fold f's clips with that model

DDIM only: on the held-out test clips the selection layer picked DDIM for 98.6% of
frames and the selected result equalled DDIM (0.0643 vs 0.0642 MPJPE), so the
DDPM branch and selector are skipped here to save ~2 hours of CPU time.

Output (--out):
  gen_cv.npz       per clip: generated OpenPose in pixels for EVERY MediaPipe frame
  cv_report.json   fold assignment + held-out mapping error per fold and overall
  fold{f}/         the trained model of each fold

    python cv_mapping.py --pairs-dir data/ntu --mediapipe-dir "rawdata/mp/mediapipe json" \
        --out runs/cv_mapping --folds 3
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import torch

from prepare_ntu import load_mediapipe
from run_pipeline import fill_missing
from skelmap.datasets import PairedPoseDataset
from skelmap.diffusion import load_mapping_model
from skelmap.keypoints import (from_frame, mp_to_openpose_heuristic, mp_to_pixels,
                               normalize_mediapipe)
from skelmap.selection import mpjpe, pck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", default="data/ntu")
    ap.add_argument("--mediapipe-dir", default="rawdata/mediapipe_json")
    ap.add_argument("--out", default="runs/cv_mapping")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--image-wh", type=float, nargs=2, default=[1920, 1080])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    parts = [np.load(os.path.join(a.pairs_dir, f"pairs_{s}.npz"), allow_pickle=True)
             for s in ("train", "val", "test")]
    allp = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].keys()}
    clips = sorted(set(allp["clip"].tolist()))
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(clips))
    fold_of = {clips[i]: int(j % a.folds) for j, i in enumerate(order)}
    report = {"folds": {}, "fold_of_clip": fold_of}

    mp_files = {}
    for path in glob.glob(os.path.join(a.mediapipe_dir, "*.json")):
        clip, action, mp, det = load_mediapipe(path, *a.image_wh)
        mp_files[clip] = (action, mp, det)

    gen = {}
    all_pred, all_heur, all_gt, all_mask = [], [], [], []
    for f in range(a.folds):
        fdir = os.path.join(a.out, f"fold{f}")
        os.makedirs(fdir, exist_ok=True)
        test_clips = [c for c in clips if fold_of[c] == f]
        rest = [c for c in clips if fold_of[c] != f]
        rest = list(rng.permutation(rest))
        nv = max(1, round(0.15 * len(rest)))
        val_clips, train_clips = rest[:nv], rest[nv:]
        for name, cs in (("train", train_clips), ("val", val_clips), ("test", test_clips)):
            m = np.isin(allp["clip"], cs)
            np.savez_compressed(os.path.join(fdir, f"pairs_{name}.npz"),
                                **{k: v[m] for k, v in allp.items()})
        ck = os.path.join(fdir, "ddim.pt")
        if not os.path.exists(ck):
            print(f"\n=== fold {f}: train {len(train_clips)} clips, val {len(val_clips)}, "
                  f"held out {len(test_clips)} ===", flush=True)
            subprocess.run([sys.executable, "train_diffusion.py",
                            "--train", os.path.join(fdir, "pairs_train.npz"),
                            "--val", os.path.join(fdir, "pairs_val.npz"),
                            "--out", fdir, "--which", "ddim", "--epochs", str(a.epochs),
                            "--batch-size", "128", "--d-model", "64", "--layers", "3",
                            "--lr", "1e-3", "--sample-every", "1000"], check=True)
        model, diff, _ = load_mapping_model(ck)

        # held-out paired-frame error for this fold
        te = PairedPoseDataset(os.path.join(fdir, "pairs_test.npz"))
        with torch.no_grad():
            pred = diff.ddim_sample(model, te.mp)
        heur = mp_to_openpose_heuristic(te.mp[..., :2])
        all_pred.append(pred); all_heur.append(heur); all_gt.append(te.op); all_mask.append(te.mask)
        report["folds"][f] = {"held_out_clips": test_clips, "frames": len(te),
                              "mpjpe_ddim": mpjpe(pred, te.op, te.mask).mean().item(),
                              "mpjpe_heuristic": mpjpe(heur, te.op, te.mask).mean().item()}
        print(f"fold {f}: held-out MPJPE ddim {report['folds'][f]['mpjpe_ddim']:.4f} "
              f"vs heuristic {report['folds'][f]['mpjpe_heuristic']:.4f}", flush=True)

        # map every MediaPipe frame of the held-out clips
        wh = torch.tensor(a.image_wh, dtype=torch.float32)
        for c in test_clips:
            action, mp, det = mp_files[c]
            mp_t, det_t = torch.as_tensor(mp), torch.as_tensor(det)
            mp_n, centre, scale = normalize_mediapipe(mp_to_pixels(mp_t[det_t], wh))
            with torch.no_grad():
                p = diff.ddim_sample(model, mp_n)
            full = torch.zeros(len(mp), 25, 2)
            full[det_t] = from_frame(p, centre, scale)
            gen[action] = fill_missing(full, det_t).numpy()

    P, Hh, G, M = (torch.cat(x) for x in (all_pred, all_heur, all_gt, all_mask))
    report["overall"] = {
        "frames": len(P),
        "ddim": {"mpjpe": mpjpe(P, G, M).mean().item(), "pck@0.1": pck(P, G, M, 0.1),
                 "pck@0.2": pck(P, G, M, 0.2)},
        "heuristic": {"mpjpe": mpjpe(Hh, G, M).mean().item(), "pck@0.1": pck(Hh, G, M, 0.1),
                      "pck@0.2": pck(Hh, G, M, 0.2)}}
    np.savez_compressed(os.path.join(a.out, "gen_cv.npz"),
                        **{f"A{k:03d}": v for k, v in sorted(gen.items())})
    json.dump(report, open(os.path.join(a.out, "cv_report.json"), "w"), indent=1)
    o = report["overall"]
    print(f"\nALL 60 clips held out once ({o['frames']} frames):")
    print(f"  heuristic  MPJPE {o['heuristic']['mpjpe']:.4f}  PCK@0.1 {o['heuristic']['pck@0.1']:.3f}")
    print(f"  diffusion  MPJPE {o['ddim']['mpjpe']:.4f}  PCK@0.1 {o['ddim']['pck@0.1']:.3f}")


if __name__ == "__main__":
    main()
