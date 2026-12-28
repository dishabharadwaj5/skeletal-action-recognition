"""Train and test the Complex Action Recognition model.

    --model graph        (default) ST-GCN per window -> action graph -> graph attention
    --model transformer  ST-GCN per window -> transformer   (comparison / ablation)

Window encoder:
  * with --simple : reuse a trained simple-action ST-GCN (frozen unless --finetune-backbone)
  * without       : the ST-GCN is trained from scratch, end to end. Its 60-way head is
                    tied to the NTU-60 actions, and when file names carry sub-actions
                    (e.g. medical_001_A043_A045_A048) an auxiliary loss teaches every
                    window to recognise its sub-action (--aux-weight, 0 disables).

    python train_complex.py --train data/complex/complex_train.npz \
        --val data/complex/complex_val.npz --test data/complex/complex_test.npz \
        --out runs/complex_graph --model graph
"""
import argparse
import json
import os
from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from skelmap.config import ComplexConfig, STGCNConfig
from skelmap.datasets import ActionDataset
from skelmap.engine import confusion_matrix
from skelmap.recognition import EDGE_TYPES, STGCN, build_complex, load_complex, load_simple
from skelmap.utils import AverageMeter, ensure_dir, get_device, set_seed

NTU60 = 60


def run_epoch(model, loader, device, aux_weight, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    loss_m, correct, n = AverageMeter(), 0, 0
    node_correct, node_n = 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            x, y = batch[0].to(device), batch[1].to(device)
            logits, win_logits = model(x, return_windows=True)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1 if train else 0.0)
            if len(batch) == 3:
                nl = batch[2].to(device)
                nW = win_logits.shape[1]
                nl = nl[:, :nW]
                m = nl >= 0
                if m.any():
                    if aux_weight > 0:
                        loss = loss + aux_weight * F.cross_entropy(win_logits[m], nl[m])
                    node_correct += (win_logits[m].argmax(-1) == nl[m]).sum().item()
                    node_n += int(m.sum())
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched is not None:
                    sched.step()
            loss_m.update(loss.item(), len(y))
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(y)
    return loss_m.avg, correct / max(n, 1), (node_correct / node_n if node_n else None)


@torch.no_grad()
def explain(model, ds, names, class_names, device, k):
    """Edges, attention and node importance for the first k test clips (graph model)."""
    out = []
    model.eval()
    for i in range(min(k, len(ds))):
        x = ds[i][0][None].to(device)
        logits, wl = model(x, return_windows=True)
        item = {"clip": names[i] if names is not None else i,
                "true": class_names[int(ds.y[i])],
                "pred": class_names[int(logits.argmax())],
                "window_subaction_pred": [f"A{j + 1:03d}" for j in wl[0].argmax(-1).tolist()]}
        if getattr(model, "last", None):
            E = model.last["edges"][0].cpu()
            att = model.last["attention"][-1][0].mean(0).cpu()       # last layer, mean heads
            item["node_importance"] = [round(v, 3) for v in model.last["node_importance"][0].tolist()]
            item["edges"] = [{"to": a, "from": b, "type": EDGE_TYPES[int(E[a, b])],
                              "attention": round(float(att[a, b]), 3)}
                             for a in range(E.shape[0]) for b in range(E.shape[1]) if E[a, b] > 0]
        out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--model", choices=["graph", "transformer"], default="graph")
    ap.add_argument("--simple", default=None, help="optional stgcn_simple.pt")
    ap.add_argument("--out", default="runs/complex_graph")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seq-len", type=int, default=ComplexConfig.seq_len)
    ap.add_argument("--window", type=int, default=ComplexConfig.window)
    ap.add_argument("--stride", type=int, default=ComplexConfig.stride)
    ap.add_argument("--layers", type=int, default=ComplexConfig.n_layers)
    ap.add_argument("--skip-hops", type=int, default=ComplexConfig.skip_hops)
    ap.add_argument("--knn", type=int, default=ComplexConfig.knn)
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--finetune-backbone", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--explain", type=int, default=5, help="test clips to dump graph explanations for")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    set_seed(a.seed); ensure_dir(a.out); device = get_device(a.device)

    if a.simple:
        backbone, sck = load_simple(a.simple, device)
        simple_cfg, simple_names = sck["config"], sck["class_names"]
        window, frozen = backbone.cfg.seq_len, not a.finetune_backbone
    else:
        scfg = STGCNConfig(seq_len=a.window)
        backbone = STGCN(NTU60, scfg).to(device)
        simple_cfg, simple_names = asdict(scfg), [f"A{i + 1:03d}" for i in range(NTU60)]
        window, frozen = a.window, False
    cfg = ComplexConfig(window=window, stride=a.stride, seq_len=a.seq_len, n_layers=a.layers,
                        freeze_backbone=frozen, model=a.model, skip_hops=a.skip_hops, knn=a.knn)
    assert cfg.seq_len >= cfg.window, "complex clips must be at least one window long"

    tr = ActionDataset(a.train, cfg.seq_len, augment=True)
    va = ActionDataset(a.val, cfg.seq_len)
    use_aux = not a.simple and len(simple_names) == NTU60
    if use_aux:
        frac = tr.set_window_labels(cfg.window, cfg.stride)
        va.set_window_labels(cfg.window, cfg.stride)
        print(f"sub-action labels available for {frac:.0%} of training clips")
    model = build_complex(backbone, len(simple_names), len(tr.class_names), cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)

    counts = torch.bincount(tr.y, minlength=len(tr.class_names)).float()
    if a.no_balance:
        tl = DataLoader(tr, a.batch_size, shuffle=True, drop_last=True)
    else:
        w = (1.0 / counts.clamp_min(1))[tr.y]
        tl = DataLoader(tr, a.batch_size, drop_last=True,
                        sampler=WeightedRandomSampler(w, num_samples=len(tr), replacement=True))
    vl = DataLoader(va, 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl))
    nW = (cfg.seq_len - cfg.window) // cfg.stride + 1
    print(f"model={a.model} classes={len(tr.class_names)} train={len(tr)} val={len(va)} "
          f"nodes/clip={nW} backbone={'pretrained' if a.simple else 'from scratch'}")
    print("train clips per class:", dict(zip(tr.class_names, counts.long().tolist())))

    best, hist, path = -1.0, [], os.path.join(a.out, "complex.pt")
    for ep in range(1, a.epochs + 1):
        tl_, ta, tn = run_epoch(model, tl, device, a.aux_weight, opt, sched)
        vl_, vacc, vn = run_epoch(model, vl, device, a.aux_weight)
        hist.append(dict(epoch=ep, train_loss=tl_, train_acc=ta, val_loss=vl_, val_acc=vacc,
                         val_subaction_acc=vn))
        sub = f"  val sub-action {vn:.3f}" if vn is not None else ""
        print(f"ep {ep:3d}  train {tl_:.3f}/{ta:.3f}  val {vl_:.3f}/{vacc:.3f}{sub}")
        if vacc > best:
            best = vacc
            torch.save({"model": model.state_dict(), "config": asdict(cfg),
                        "class_names": tr.class_names, "simple_config": simple_cfg,
                        "simple_class_names": simple_names, "val_acc": vacc,
                        "epoch": ep}, path)
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    print(f"best val acc {best:.3f}")

    if a.test:
        model, _ = load_complex(path, device)
        te = ActionDataset(a.test, cfg.seq_len)
        if use_aux:
            te.set_window_labels(cfg.window, cfg.stride)
        _, acc, sub_acc = run_epoch(model, DataLoader(te, 64), device, 0.0)
        preds = []
        with torch.no_grad():
            for i in range(0, len(te), 64):
                x = torch.stack([te[j][0] for j in range(i, min(i + 64, len(te)))]).to(device)
                preds.append(model(x).argmax(-1).cpu())
        pred = torch.cat(preds)
        cm = confusion_matrix(pred, te.y, len(tr.class_names))
        per_class = {n: round((cm[i, i] / cm[i].sum().clamp_min(1)).item(), 3)
                     for i, n in enumerate(tr.class_names) if cm[i].sum() > 0}
        names = list(map(str, __import__("numpy").load(a.test, allow_pickle=True).get("names", []))) or None
        report = {"model": a.model, "test_accuracy": acc, "test_subaction_accuracy": sub_acc,
                  "test_clips": len(te), "per_class_accuracy": per_class,
                  "confusion": cm.tolist(), "class_names": tr.class_names,
                  "explanations": explain(model, te, names, tr.class_names, device, a.explain)}
        json.dump(report, open(os.path.join(a.out, "test_report.json"), "w"), indent=1)
        print(f"\nTEST accuracy {acc:.3f} on {len(te)} clips"
              + (f"   window sub-action accuracy {sub_acc:.3f}" if sub_acc is not None else ""))
        for n, v in per_class.items():
            print(f"  {n:<36} {v:.3f}")


if __name__ == "__main__":
    main()
