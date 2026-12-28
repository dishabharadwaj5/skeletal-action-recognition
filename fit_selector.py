"""Fit the Loss / Selection Layer.

1. Fit the OpenPose priors (bone lengths, MediaPipe->OpenPose residual) on the
   training pairs — ground truth only, no model needed.
2. Run both diffusion models on validation pairs, then grid-search the energy
   weights so the label-free selection gets as close as possible to the oracle.

    python fit_selector.py --train data/synthetic/pairs_train.npz \
        --val data/synthetic/pairs_val.npz --run runs/mapping
"""
import argparse
import json
import os

import torch

from skelmap.datasets import PairedPoseDataset
from skelmap.mapping import DiffusionMapper
from skelmap.selection import SelectionLayer, mpjpe
from skelmap.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--run", default="runs/mapping")
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = get_device(a.device)

    tr = PairedPoseDataset(a.train)
    selector = SelectionLayer(SelectionLayer.fit_prior(tr.op, tr.mask, tr.mp))

    mapper = DiffusionMapper.load(a.run, device, require_selector=False)
    mapper.selector = selector
    va = PairedPoseDataset(a.val)
    mp, op, mask = va.mp[:a.n_val], va.op[:a.n_val], va.mask[:a.n_val]
    c = mapper.candidates(mp)
    e1, e2 = mpjpe(c["ddpm"], op, mask), mpjpe(c["ddim"], op, mask)
    k1 = selector.components(c["ddpm"], mp)
    k2 = selector.components(c["ddim"], mp)
    before = mpjpe(selector.select(c["ddpm"], c["ddim"], mp)[0], op, mask).mean().item()
    result = selector.calibrate(k1, k2, e1, e2)

    sel, choice, _ = selector.select(c["ddpm"], c["ddim"], mp)
    oracle = torch.minimum(e1, e2)
    report = {
        "val_frames": len(mp),
        "mpjpe_ddpm": e1.mean().item(), "mpjpe_ddim": e2.mean().item(),
        "mpjpe_selected_default_weights": before,
        "mpjpe_selected_calibrated": mpjpe(sel, op, mask).mean().item(),
        "mpjpe_oracle": oracle.mean().item(),
        "ddim_chosen_rate": choice.float().mean().item(),
        "agreement_with_oracle": (choice == (e2 < e1).long()).float().mean().item(),
        "weights": {k: result[k] for k in ("bone", "anchor", "symmetry", "temporal")},
    }
    torch.save(selector.state_dict(), os.path.join(a.run, "selector.pt"))
    with open(os.path.join(a.run, "selector_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
