"""Cross-domain evaluation: recognisers trained on OpenPose, tested on MediaPipe.

For every MediaPipe clip we build the OpenPose-aligned input five ways and
report simple / complex action accuracy for each:

    openpose_gt  real OpenPose skeletons (upper bound, if X is in the file)
    heuristic    MediaPipe joints copied/averaged into BODY_25 (usual baseline)
    ddpm         Diffusion Model 1 only
    ddim         Diffusion Model 2 only
    selected     full layer: DDPM + DDIM + Loss/Selection (temporal)

    python evaluate_recognition.py --run runs/mapping \
        --simple runs/simple/stgcn_simple.pt --simple-test data/synthetic/mp_actions_test.npz \
        --complex runs/complex/complex.pt --complex-test data/synthetic/mp_complex_test.npz
"""
import argparse
import json
import os

import torch

from skelmap.datasets import MediaPipeClipSet, clips_to_streams
from skelmap.engine import confusion_matrix, predict
from skelmap.keypoints import from_frame, mp_to_openpose_heuristic
from skelmap.mapping import DiffusionMapper
from skelmap.recognition import load_complex, load_simple
from skelmap.utils import get_device


def map_clips(clips: MediaPipeClipSet, mapper: DiffusionMapper, ddpm_samples=None):
    """Returns {method: OpenPose pixels [N,T,25,2]}."""
    N, T = clips.mp.shape[:2]
    mp_norm, centre, scale = clips.flat_normalised()
    c = mapper.candidates(mp_norm, ddpm_samples=ddpm_samples)
    ddpm, ddim = c["ddpm"].view(N, T, 25, 2), c["ddim"].view(N, T, 25, 2)
    mpn = mp_norm.view(N, T, 33, -1)
    selected, choice = torch.empty_like(ddpm), torch.empty(N, T, dtype=torch.long)
    for i in range(N):                                   # temporal selection per clip
        prev = None
        for t in range(T):
            s, ch, _ = mapper.selector.select(ddpm[i, t:t + 1], ddim[i, t:t + 1],
                                              mpn[i, t:t + 1], prev=prev)
            selected[i, t], choice[i, t], prev = s[0], ch[0], s
    heur = mp_to_openpose_heuristic(mp_norm[..., :2]).view(N, T, 25, 2)
    back = lambda x: from_frame(x.reshape(N * T, 25, 2), centre, scale).view(N, T, 25, 2)
    out = {"heuristic": back(heur), "ddpm": back(ddpm), "ddim": back(ddim),
           "selected": back(selected)}
    return out, choice.float().mean().item()


def evaluate(model, clips, mapped, seq_len, device, names):
    res = {}
    inputs = dict(mapped)
    if clips.op is not None:
        inputs = {"openpose_gt": clips.op, **inputs}
    for method, op_px in inputs.items():
        conf = clips.op_conf if method == "openpose_gt" else None
        x = clips_to_streams(op_px, seq_len, conf)
        pred = predict(model, x, device).argmax(-1)
        acc = (pred == clips.y).float().mean().item()
        res[method] = {"accuracy": acc,
                       "confusion": confusion_matrix(pred, clips.y, len(names)).tolist()}
        print(f"  {method:<12} acc={acc:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/mapping")
    ap.add_argument("--simple", required=True)
    ap.add_argument("--simple-test", required=True)
    ap.add_argument("--complex", default=None)
    ap.add_argument("--complex-test", default=None)
    ap.add_argument("--ddpm-samples", type=int, default=None)
    ap.add_argument("--out", default="runs/eval_recognition.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = get_device(a.device)
    mapper = DiffusionMapper.load(a.run, device)
    report = {}

    simple, sck = load_simple(a.simple, device)
    clips = MediaPipeClipSet(a.simple_test)
    mapped, rate = map_clips(clips, mapper, a.ddpm_samples)
    print(f"\nSIMPLE actions ({len(clips.y)} clips, DDIM chosen {rate:.1%} of frames)")
    report["simple"] = evaluate(simple, clips, mapped, sck["config"]["seq_len"], device,
                                sck["class_names"])
    report["simple"]["class_names"] = sck["class_names"]

    if a.complex and a.complex_test:
        cmodel, cck = load_complex(a.complex, device)
        clips = MediaPipeClipSet(a.complex_test)
        mapped, rate = map_clips(clips, mapper, a.ddpm_samples)
        print(f"\nCOMPLEX actions ({len(clips.y)} clips, DDIM chosen {rate:.1%} of frames)")
        report["complex"] = evaluate(cmodel, clips, mapped, cck["config"]["seq_len"], device,
                                     cck["class_names"])
        report["complex"]["class_names"] = cck["class_names"]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
