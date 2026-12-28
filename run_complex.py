"""Complex action recognition experiments on the combo dataset (make_combos.py).

Skeleton sources (same combos, same order):
    real : real OpenPose        gen : diffusion-generated OpenPose
    heur : heuristic MediaPipe -> BODY_25 conversion (no learning)

Experiments (train source -> test sources):
    A  gen  -> gen               complex actions recognisable from generated keypoints?
    B  real -> real, gen, heur   can generated keypoints replace real OpenPose for a
                                 model trained on real OpenPose? (vs the heuristic)
    C  heur -> heur              baseline: same pipeline without the diffusion step
    *_transformer                same, transformer head instead of the action graph

Stage 1 (ST-GCN window encoder) is trained once per source on windows of the 60
single-action clips; stage 2 (graph / transformer head) is trained on cached node
features, 3 seeds per experiment (mean +- std reported).

If the data has a "category" field (make_combos.py), the head has a second output,
medical vs everyday, trained on all combos including the extra ones. Reported:
category accuracy, balanced accuracy, medical recall/precision, and accuracy on the
extra combos alone (orders that are not one of the complex classes).

    python run_complex.py --data data/combos_med --out runs/complex_med
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from skelmap.complex_graph import (HEADS, encode_windows, make_windows, normalize_windows,
                                   pad_batch, prepare_sequence, window_labels)
from skelmap.config import STGCNConfig
from skelmap.engine import confusion_matrix
from skelmap.recognition import EDGE_TYPES, STGCN
from skelmap.representation import augment_sequence, build_streams
from skelmap.utils import set_seed

EXPERIMENTS = {
    "A_gen_to_gen":             dict(enc="gen",  train="gen",  tests=["gen"], head="graph"),
    "B_real_to_all":            dict(enc="real", train="real", tests=["real", "gen", "heur"], head="graph"),
    "C_heur_to_heur":           dict(enc="heur", train="heur", tests=["heur"], head="graph"),
    "A_gen_to_gen_transformer": dict(enc="gen",  train="gen",  tests=["gen"], head="transformer"),
    "B_real_to_all_transformer": dict(enc="real", train="real", tests=["real", "gen", "heur"], head="transformer"),
}


def load(path):
    return np.load(path, allow_pickle=True)


# ---------------------------------------------------------------------------
# Stage 1: simple-action window encoder
# ---------------------------------------------------------------------------
def clip_windows(d, a, stride):
    W, Y = [], []
    for x, c, y in zip(d["X"], d["conf"], d["y"]):
        w, _ = make_windows(prepare_sequence(x, c, a.downsample), a.window, stride)
        if a.norm == "window":
            w = normalize_windows(w)
        W.append(w); Y.append(torch.full((len(w),), int(y)))
    return torch.cat(W), torch.cat(Y)


def train_encoder(src, a, device, log):
    path = os.path.join(a.out, "encoders", f"enc_{src}.pt")
    cfg = STGCNConfig(hidden=tuple(a.enc_width), seq_len=a.window, dropout=0.3)
    enc = STGCN(60, cfg).to(device)
    if os.path.exists(path):
        enc.load_state_dict(torch.load(path, map_location=device)["model"])
        return enc.eval()
    set_seed(a.seed)
    W, Y = clip_windows(load(os.path.join(a.data, f"clips_{src}.npz")), a, stride=2)
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 64
    steps = a.enc_epochs * ((len(W) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    t0 = time.time()
    for ep in range(1, a.enc_epochs + 1):
        enc.train()
        perm = torch.randperm(len(W))
        tot, cor = 0.0, 0
        for i in range(0, len(W), bs):
            idx = perm[i:i + bs]
            x = build_streams(torch.stack([augment_sequence(w) for w in W[idx]])).to(device)
            y = Y[idx].to(device)
            logits = enc(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx); cor += (logits.argmax(-1) == y).sum().item()
        if ep % 5 == 0 or ep == 1:
            log(f"  encoder[{src}] ep {ep:3d}  loss {tot / len(W):.3f}  acc {cor / len(W):.3f}  "
                f"({time.time() - t0:.0f}s)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": enc.state_dict(), "config": asdict(cfg), "source": src,
                "window": a.window, "downsample": a.downsample}, path)
    return enc.eval()


# ---------------------------------------------------------------------------
# Stage 2: node features for every combo
# ---------------------------------------------------------------------------
def combo_features(enc, enc_src, data_src, split, a, device, aug_copies=0):
    path = os.path.join(a.out, "features", f"{enc_src}_on_{data_src}_{split}_aug{aug_copies}.pt")
    if os.path.exists(path):
        return torch.load(path)
    d = load(os.path.join(a.data, f"{split}_{data_src}.npz"))
    feats, labels = [], []
    for x, c, fl in zip(d["X"], d["conf"], d["frame_labels"]):
        s = prepare_sequence(x, c, a.downsample)
        w, _ = make_windows(s, a.window, a.stride)
        if a.norm == "window":
            w = normalize_windows(w)
        feats.append(encode_windows(enc, w, device))
        labels.append(window_labels(fl, len(s), a.downsample, a.window, a.stride))
    aug = []
    for k in range(aug_copies):
        torch.manual_seed(a.seed + 1 + k)
        for x, c in zip(d["X"], d["conf"]):
            s = augment_sequence(prepare_sequence(x, c, a.downsample))
            w, _ = make_windows(s, a.window, a.stride)
            if a.norm == "window":
                w = normalize_windows(w)
            aug.append(encode_windows(enc, w, device))
    out = {"feats": feats, "node_labels": labels, "aug": aug,
           "y": torch.as_tensor(d["y"]).long(), "names": [str(n) for n in d["names"]],
           "class_names": [str(n) for n in d["class_names"]]}
    if "category" in d:
        out["category"] = torch.as_tensor(d["category"]).long()
        out["category_names"] = [str(n) for n in d["category_names"]]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(out, path)
    return out


def subaction_accuracy(F_):
    cor = tot = 0
    for f, l in zip(F_["feats"], F_["node_labels"]):
        p = f[:, -60:].argmax(-1)
        cor += (p == l).sum().item(); tot += len(l)
    return cor / max(tot, 1)


def predict(head, feats, device, bs=128):
    """-> (class logits [N, C], category logits [N, 2] or None)"""
    head.eval()
    cls, cat = [], []
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            X, v = pad_batch(feats[i:i + bs])
            out = head(X.to(device), v.to(device))
            if isinstance(out, tuple):
                cls.append(out[0].cpu()); cat.append(out[1].cpu())
            else:
                cls.append(out.cpu())
    return torch.cat(cls), (torch.cat(cat) if cat else None)


def category_metrics(pred, true, names):
    """pred/true: 0 = everyday, 1 = medical"""
    tp = int(((pred == 1) & (true == 1)).sum()); tn = int(((pred == 0) & (true == 0)).sum())
    fp = int(((pred == 1) & (true == 0)).sum()); fn = int(((pred == 0) & (true == 1)).sum())
    rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    extra = torch.tensor([n.startswith("_extra") for n in names])
    mixed = torch.tensor([n.startswith("_extra_mixed") for n in names])
    return {"accuracy": (tp + tn) / max(len(true), 1), "balanced_accuracy": (rec + spec) / 2,
            "medical_recall": rec, "medical_precision": tp / max(tp + fp, 1),
            "everyday_correct": spec,
            "accuracy_on_extra_combos": (pred[extra] == true[extra]).float().mean().item() if extra.any() else None,
            "accuracy_on_mixed_combos": (pred[mixed] == true[mixed]).float().mean().item() if mixed.any() else None,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def train_head(kind, tr, va, n_cls, a, seed, device):
    set_seed(seed)
    reps = 1 + len(tr["aug"]) // max(len(tr["feats"]), 1)
    feats = tr["feats"] + tr["aug"]
    ys = torch.cat([tr["y"]] * reps)
    use_cat = "category" in tr
    cs = torch.cat([tr["category"]] * reps) if use_cat else None
    head = HEADS[kind](feats[0].shape[1], n_cls, d=a.d_model, layers=a.layers,
                       skip_hops=a.skip_hops, knn=a.knn,
                       num_categories=2 if use_cat else 0).to(device)
    # medical is the minority (~25%): weight the two categories equally
    cat_w = None
    if use_cat:
        cnt = torch.bincount(tr["category"], minlength=2).float()
        cat_w = (cnt.sum() / (2 * cnt.clamp_min(1))).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)
    bs = 32
    steps = a.head_epochs * ((len(feats) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    best, best_state = -1, None
    vmask = va["y"] >= 0
    for ep in range(a.head_epochs):
        head.train()
        perm = torch.randperm(len(feats))
        for i in range(0, len(feats), bs):
            idx = perm[i:i + bs].tolist()
            X, v = pad_batch([feats[j] for j in idx])
            out = head(X.to(device), v.to(device))
            logits, cat_logits = out if isinstance(out, tuple) else (out, None)
            y = ys[idx].to(device)
            m = y >= 0                                     # extra combos have no complex class
            loss = (F.cross_entropy(logits[m], y[m], label_smoothing=0.1) if m.any()
                    else logits.sum() * 0)
            if cat_logits is not None:
                loss = loss + F.cross_entropy(cat_logits, cs[idx].to(device), weight=cat_w,
                                              label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
        cl, ca = predict(head, va["feats"], device)
        score = (cl.argmax(-1)[vmask] == va["y"][vmask]).float().mean().item()
        if ca is not None:                                 # model selection: both outputs
            score = (score + category_metrics(ca.argmax(-1), va["category"], va["names"])
                     ["balanced_accuracy"]) / 2
        if score >= best:
            best, best_state = score, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best


def explain(head, F_, idx, device):
    out = []
    cat_names = F_.get("category_names")
    for i in idx:
        X, v = pad_batch([F_["feats"][i]])
        with torch.no_grad():
            res = head(X.to(device), v.to(device))
        logits, cat = res if isinstance(res, tuple) else (res, None)
        p = logits.argmax(-1).item()
        E = head.last["edges"][0].cpu(); att = head.last["attention"][-1][0].mean(0).cpu()
        y = int(F_["y"][i])
        item = {"clip": F_["names"][i], "true": F_["class_names"][y] if y >= 0 else "(no complex class)",
                "pred": F_["class_names"][p],
                "window_subaction_pred": [f"A{j + 1:03d}" for j in F_["feats"][i][:, -60:].argmax(-1).tolist()],
                "window_subaction_true": [f"A{j + 1:03d}" for j in F_["node_labels"][i].tolist()],
                "node_importance": [round(x, 3) for x in head.last["node_importance"][0].tolist()],
                "edges": [{"to": r, "from": c, "type": EDGE_TYPES[int(E[r, c])],
                           "attention": round(float(att[r, c]), 3)}
                          for r in range(E.shape[0]) for c in range(E.shape[1]) if E[r, c] > 0]}
        if cat is not None:
            pc = cat.softmax(-1)[0]
            item["category_true"] = cat_names[int(F_["category"][i])]
            item["category_pred"] = cat_names[int(pc.argmax())]
            item["category_confidence"] = round(float(pc.max()), 3)
        out.append(item)
    return out


def fmt(m, s):
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/combos_med")
    ap.add_argument("--out", default="runs/complex_med")
    ap.add_argument("--experiments", nargs="*", default=["A_gen_to_gen", "B_real_to_all", "C_heur_to_heur"])
    ap.add_argument("--window", type=int, default=32, help="frames per node (after downsampling)")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--downsample", type=int, default=2, help="keep every n-th frame (30 -> 15 fps)")
    ap.add_argument("--norm", choices=["clip", "window"], default="clip",
                    help="clip: one centre/scale for the whole video (default; best for "
                         "complex actions); window: every window normalised on its own "
                         "(better per-window sub-action accuracy, worse complex accuracy)")
    ap.add_argument("--enc-width", type=int, nargs=5, default=[32, 32, 64, 64, 128])
    ap.add_argument("--enc-epochs", type=int, default=40)
    ap.add_argument("--head-epochs", type=int, default=120)
    ap.add_argument("--aug-copies", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--skip-hops", type=int, default=2)
    ap.add_argument("--knn", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cpu")
    logf = open(os.path.join(a.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    res_path = os.path.join(a.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    results["settings"] = vars(a)
    encoders = {}
    for name in a.experiments:
        src = EXPERIMENTS[name]["enc"]
        if src not in encoders:
            log(f"\n== stage 1: ST-GCN window encoder on {src} clips ==")
            encoders[src] = train_encoder(src, a, device, log)

    for name in a.experiments:
        cfg = EXPERIMENTS[name]
        enc = encoders[cfg["enc"]]
        log(f"\n== {name}: train on {cfg['train']}, test on {cfg['tests']} ({cfg['head']}) ==")
        tr = combo_features(enc, cfg["enc"], cfg["train"], "train", a, device, a.aug_copies)
        va = combo_features(enc, cfg["enc"], cfg["train"], "val", a, device)
        tests = {s: combo_features(enc, cfg["enc"], s, "test", a, device) for s in cfg["tests"]}
        classes = tr["class_names"]
        use_cat = "category" in tr
        r = {"train": cfg["train"], "head": cfg["head"], "encoder": cfg["enc"],
             "nodes_per_video": {"min": min(len(f) for f in tr["feats"]),
                                 "max": max(len(f) for f in tr["feats"])},
             "window_subaction_accuracy": {s: round(subaction_accuracy(t), 4) for s, t in tests.items()},
             "seeds": [], "test": {}, "category": {}}
        accs = {s: [] for s in cfg["tests"]}
        cats = {s: [] for s in cfg["tests"]}
        cms = {s: torch.zeros(len(classes), len(classes), dtype=torch.long) for s in cfg["tests"]}
        for k in range(a.seeds):
            head, vscore = train_head(cfg["head"], tr, va, len(classes), a, a.seed + k, device)
            row = {"seed": a.seed + k, "val_score": vscore}
            for s, t in tests.items():
                cl, ca = predict(head, t["feats"], device)
                m = t["y"] >= 0
                pred = cl.argmax(-1)
                acc = (pred[m] == t["y"][m]).float().mean().item()
                accs[s].append(acc); row[f"test_{s}"] = acc
                cms[s] += confusion_matrix(pred[m], t["y"][m], len(classes))
                if ca is not None:
                    cm_ = category_metrics(ca.argmax(-1), t["category"], t["names"])
                    cats[s].append(cm_); row[f"category_{s}"] = cm_
            r["seeds"].append(row)
            msg = "   seed %d  val %.3f  " % (a.seed + k, vscore) + \
                "  ".join(f"complex[{s}] {row['test_' + s]:.3f}" for s in cfg["tests"])
            if use_cat:
                msg += "  |  medical/everyday " + "  ".join(
                    f"[{s}] {row['category_' + s]['accuracy']:.3f}" for s in cfg["tests"])
            log(msg)
            if k == 0 and cfg["head"] == "graph":
                tg = "gen" if "gen" in tests else cfg["tests"][0]
                first = {}
                for i, (y, n) in enumerate(zip(tests[tg]["y"].tolist(), tests[tg]["names"])):
                    first.setdefault(y if y >= 0 else n.split("_k")[0], i)
                r["explanations"] = explain(head, tests[tg], list(first.values()), device)
                r["explanations_source"] = tg
                torch.save({"model": head.state_dict(), "kind": "graph", "classes": classes,
                            "category_names": tr.get("category_names"),
                            "num_categories": 2 if use_cat else 0,
                            "d_in": tr["feats"][0].shape[1], "settings": vars(a),
                            "encoder": cfg["enc"]},
                           os.path.join(a.out, f"{name}_head.pt"))
        for s in cfg["tests"]:
            cm = cms[s]
            r["test"][s] = {"mean": float(np.mean(accs[s])), "std": float(np.std(accs[s])),
                            "per_class": {c: round((cm[i, i] / cm[i].sum().clamp_min(1)).item(), 3)
                                          for i, c in enumerate(classes)},
                            "confusion_summed_over_seeds": cm.tolist()}
            if cats[s]:
                agg = {}
                for key in ("accuracy", "balanced_accuracy", "medical_recall", "medical_precision",
                            "everyday_correct", "accuracy_on_extra_combos", "accuracy_on_mixed_combos"):
                    v = [c[key] for c in cats[s] if c[key] is not None]
                    agg[key] = {"mean": float(np.mean(v)), "std": float(np.std(v))} if v else None
                agg["counts_summed_over_seeds"] = {x: sum(c[x] for c in cats[s]) for x in ("tp", "tn", "fp", "fn")}
                r["category"][s] = agg
        r["class_names"] = classes
        results[name] = r
        json.dump(results, open(res_path, "w"), indent=1)
        log("   => complex: " + "  ".join(f"{s} {fmt(r['test'][s]['mean'], r['test'][s]['std'])}"
                                         for s in cfg["tests"]))
        if use_cat:
            log("   => medical/everyday: " + "  ".join(
                f"{s} {fmt(r['category'][s]['accuracy']['mean'], r['category'][s]['accuracy']['std'])}"
                for s in cfg["tests"]))

    # summary tables
    srcs = ("real", "gen", "heur")
    n_cls = next((len(results[n]["class_names"]) for n in EXPERIMENTS if n in results), 0)
    log(f"\n================ COMPLEX ACTION ({n_cls} classes), test accuracy % ================")
    log(f"{'experiment':<28}{'head':<13}{'train':<6}" + "".join(f"{s:>16}" for s in srcs))
    for name in EXPERIMENTS:
        if name in results:
            r = results[name]
            log(f"{name:<28}{r['head']:<13}{r['train']:<6}" + "".join(
                f"{fmt(r['test'][s]['mean'], r['test'][s]['std']) if s in r['test'] else '—':>16}" for s in srcs))
    if any(results.get(n, {}).get("category") for n in EXPERIMENTS):
        log("\n================ MEDICAL vs EVERYDAY, test % ================")
        log(f"{'experiment':<22}{'tested on':<10}{'accuracy':>14}{'balanced':>14}{'medical recall':>16}"
            f"{'extra combos':>14}{'mixed combos':>14}")
        for name in EXPERIMENTS:
            r = results.get(name, {})
            for s, c in (r.get("category") or {}).items():
                g = lambda k: fmt(c[k]["mean"], c[k]["std"]) if c.get(k) else "—"
                log(f"{name:<22}{s:<10}{g('accuracy'):>14}{g('balanced_accuracy'):>14}"
                    f"{g('medical_recall'):>16}{g('accuracy_on_extra_combos'):>14}{g('accuracy_on_mixed_combos'):>14}")
    log("\nwindow sub-action accuracy of the stage-1 encoder on combo test windows:")
    for name in EXPERIMENTS:
        if name in results and "transformer" not in name:
            log(f"  {name:<28} " + "  ".join(f"{s}: {v:.3f}" for s, v in
                                              results[name]["window_subaction_accuracy"].items()))


if __name__ == "__main__":
    main()
