"""Train the two mapping models (Diffusion Model 1 = DDPM, Diffusion Model 2 = DDIM).

Both are epsilon-prediction denoisers with the same architecture, trained
independently (different seeds, optionally different sizes) so that they make
different errors — that is what gives the selection layer something to choose.

    python train_diffusion.py --train data/synthetic/pairs_train.npz \
        --val data/synthetic/pairs_val.npz --out runs/mapping --which both
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader

from skelmap.config import DiffusionConfig, TrainConfig
from skelmap.datasets import PairedPoseDataset
from skelmap.diffusion import build_mapping_model
from skelmap.keypoints import mp_to_openpose_heuristic
from skelmap.selection import mpjpe
from skelmap.utils import EMA, AverageMeter, ensure_dir, get_device, set_seed


@torch.no_grad()
def sample_eval(model, diff, kind, val: PairedPoseDataset, device, n=512):
    mp, op, mask = val.mp[:n].to(device), val.op[:n].to(device), val.mask[:n].to(device)
    if kind == "ddpm":
        pred = diff.ddpm_sample(model, mp, torch.Generator().manual_seed(0))
    else:
        pred = diff.ddim_sample(model, mp)
    base = mp_to_openpose_heuristic(mp[..., :2])
    return mpjpe(pred, op, mask).mean().item(), mpjpe(base, op, mask).mean().item()


def fit_target_scale(ds: PairedPoseDataset) -> float:
    """Std of the OpenPose-minus-heuristic residual over detected joints, so the
    diffusion target has roughly unit variance (what the noise schedule assumes)."""
    res = ds.op - mp_to_openpose_heuristic(ds.mp[..., :2])
    m = ds.mask[..., None].expand_as(res)
    return float(res[m].std().clamp_min(1e-3))


def train_one(kind, args, dcfg, tcfg, train_ds, val_ds, device):
    set_seed(tcfg.seed)
    model, diff = build_mapping_model(dcfg)
    model, diff = model.to(device), diff.to(device)
    ema = EMA(model, tcfg.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    loader = DataLoader(train_ds, tcfg.batch_size, shuffle=True, drop_last=True,
                        num_workers=tcfg.num_workers)
    total = tcfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tcfg.lr, total_steps=total, pct_start=0.05)
    print(f"[{kind}] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"train={len(train_ds)} val={len(val_ds)} steps={total}")

    best, history = float("inf"), []
    path = os.path.join(args.out, f"{kind}.pt")
    for ep in range(1, tcfg.epochs + 1):
        model.train(); meter = AverageMeter(); t0 = time.time()
        for mp, op, mask in loader:
            mp, op, mask = mp.to(device), op.to(device), mask.to(device)
            loss = diff.training_loss(model, op, mp, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update(model)
            meter.update(loss.item(), len(mp))

        # validation noise-prediction loss with EMA weights
        vmeter = AverageMeter()
        with torch.no_grad():
            for mp, op, mask in DataLoader(val_ds, 1024):
                mp, op, mask = mp.to(device), op.to(device), mask.to(device)
                vmeter.update(diff.training_loss(ema.shadow, op, mp, mask).item(), len(mp))
        row = {"epoch": ep, "train_loss": meter.avg, "val_loss": vmeter.avg,
               "sec": round(time.time() - t0, 1)}
        if ep % args.sample_every == 0 or ep == tcfg.epochs:
            row["val_mpjpe"], row["heuristic_mpjpe"] = sample_eval(
                ema.shadow, diff, kind, val_ds, device)
        history.append(row)
        print(f"[{kind}] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in row.items()))
        if vmeter.avg < best:
            best = vmeter.avg
            torch.save({"kind": kind, "model": model.state_dict(), "ema": ema.shadow.state_dict(),
                        "diffusion_config": asdict(dcfg), "train_config": asdict(tcfg),
                        "epoch": ep, "val_loss": best}, path)
    with open(os.path.join(args.out, f"{kind}_history.json"), "w") as f:
        json.dump(history, f, indent=1)
    print(f"[{kind}] best val_loss={best:.4f} -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="runs/mapping")
    ap.add_argument("--which", choices=["ddpm", "ddim", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--timesteps", type=int, default=DiffusionConfig.num_timesteps)
    ap.add_argument("--d-model", type=int, default=DiffusionConfig.d_model)
    ap.add_argument("--layers", type=int, default=DiffusionConfig.n_layers)
    ap.add_argument("--target", choices=["residual", "absolute"], default="residual")
    ap.add_argument("--sample-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ensure_dir(args.out)
    device = get_device(args.device)
    train_ds, val_ds = PairedPoseDataset(args.train), PairedPoseDataset(args.val)
    print(f"device={device}  dropped invalid frames: train={train_ds.dropped} val={val_ds.dropped}")
    target_scale = fit_target_scale(train_ds) if args.target == "residual" else 1.0
    print(f"target={args.target} target_scale={target_scale:.4f}")
    kinds = ["ddpm", "ddim"] if args.which == "both" else [args.which]
    for i, kind in enumerate(kinds):
        dcfg = DiffusionConfig(num_timesteps=args.timesteps, d_model=args.d_model,
                               n_layers=args.layers, target_mode=args.target,
                               target_scale=target_scale)
        tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                           seed=args.seed + 1000 * (kind == "ddim"))
        train_one(kind, args, dcfg, tcfg, train_ds, val_ds, device)


if __name__ == "__main__":
    main()
