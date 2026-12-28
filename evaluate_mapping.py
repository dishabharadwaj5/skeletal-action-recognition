"""Frame-level evaluation of the Skeleton Representation Layer on held-out pairs.

Rows: heuristic baseline | DDPM | DDIM | selected (label-free) | oracle selection
Metrics: MPJPE (torso lengths), PCK@0.1 / PCK@0.2 torso, + per-joint MPJPE.

    python evaluate_mapping.py --test data/synthetic/pairs_test.npz --run runs/mapping
"""
import argparse
import json
import os

import torch

from skelmap.datasets import PairedPoseDataset
from skelmap.keypoints import OP_NAMES, mp_to_openpose_heuristic
from skelmap.mapping import DiffusionMapper
from skelmap.selection import mpjpe, pck
from skelmap.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--run", default="runs/mapping")
    ap.add_argument("--n", type=int, default=None, help="limit number of frames")
    ap.add_argument("--ddpm-samples", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    ds = PairedPoseDataset(a.test)
    n = a.n or len(ds)
    mp, op, mask = ds.mp[:n], ds.op[:n], ds.mask[:n]
    mapper = DiffusionMapper.load(a.run, get_device(a.device))
    c = mapper.candidates(mp, ddpm_samples=a.ddpm_samples)
    sel, choice, _ = mapper.selector.select(c["ddpm"], c["ddim"], mp)
    oracle, _, _ = mapper.selector.select(c["ddpm"], c["ddim"], mp, gt=op, gt_mask=mask)

    rows = {"heuristic": mp_to_openpose_heuristic(mp[..., :2]), "ddpm": c["ddpm"],
            "ddim": c["ddim"], "selected": sel, "oracle": oracle}
    report = {"frames": n, "ddim_chosen_rate": choice.float().mean().item(),
              "ddpm_uncertainty_mean": c["ddpm_uncertainty"].mean().item(), "methods": {}}
    print(f"\n{'method':<10} {'MPJPE':>8} {'PCK@0.1':>8} {'PCK@0.2':>8}")
    for name, pred in rows.items():
        r = {"mpjpe": mpjpe(pred, op, mask).mean().item(),
             "pck@0.1": pck(pred, op, mask, 0.1), "pck@0.2": pck(pred, op, mask, 0.2)}
        report["methods"][name] = r
        print(f"{name:<10} {r['mpjpe']:8.4f} {r['pck@0.1']:8.3f} {r['pck@0.2']:8.3f}")

    err = (sel - op).norm(dim=-1)
    m = mask.float()
    per_joint = ((err * m).sum(0) / m.sum(0).clamp_min(1)).tolist()
    report["per_joint_mpjpe_selected"] = dict(zip(OP_NAMES, per_joint))
    worst = sorted(zip(OP_NAMES, per_joint), key=lambda x: -x[1])[:5]
    print(f"\nDDIM chosen for {report['ddim_chosen_rate']:.1%} of frames")
    print("hardest joints:", ", ".join(f"{j} {e:.3f}" for j, e in worst))
    out = os.path.join(a.run, "eval_mapping.json")
    json.dump(report, open(out, "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
