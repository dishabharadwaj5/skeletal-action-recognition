"""Train the Skeletal Action Recognition model (ST-GCN, simple actions) on
OpenPose-domain clips. At test time it receives diffusion-mapped MediaPipe
skeletons — that cross-domain transfer is what the mapping is for.

    python train_simple.py --train data/synthetic/actions_train.npz \
        --val data/synthetic/actions_val.npz --out runs/simple
"""
import argparse
import json
import os
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader

from skelmap.config import STGCNConfig
from skelmap.datasets import ActionDataset
from skelmap.engine import run_epoch
from skelmap.recognition import STGCN
from skelmap.utils import ensure_dir, get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="runs/simple")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seq-len", type=int, default=STGCNConfig.seq_len)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    set_seed(a.seed); ensure_dir(a.out); device = get_device(a.device)

    cfg = STGCNConfig(seq_len=a.seq_len)
    tr = ActionDataset(a.train, cfg.seq_len, augment=True)
    va = ActionDataset(a.val, cfg.seq_len)
    model = STGCN(len(tr.class_names), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tl = DataLoader(tr, a.batch_size, shuffle=True, drop_last=True)
    vl = DataLoader(va, 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl))
    print(f"classes={tr.class_names} train={len(tr)} val={len(va)} device={device}")

    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        tl_, ta = run_epoch(model, tl, device, opt, sched)
        vl_, vacc = run_epoch(model, vl, device)
        hist.append(dict(epoch=ep, train_loss=tl_, train_acc=ta, val_loss=vl_, val_acc=vacc))
        print(f"ep {ep:3d}  train {tl_:.3f}/{ta:.3f}  val {vl_:.3f}/{vacc:.3f}")
        if vacc > best:
            best = vacc
            torch.save({"model": model.state_dict(), "config": asdict(cfg),
                        "class_names": tr.class_names, "val_acc": vacc, "epoch": ep},
                       os.path.join(a.out, "stgcn_simple.pt"))
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    print(f"best val acc {best:.3f}")


if __name__ == "__main__":
    main()
