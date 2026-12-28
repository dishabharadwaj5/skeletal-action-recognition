"""End-to-end inference from the diffusion mapping onwards, for one clip.

Input (--input), any of:
  * your MediaPipe export JSON  {"frames": [{"frame", "detected", "keypoints": [[x,y,z]*33]}]}
  * .npy  [T,33,3 or 4]   (x,y in [0,1], z, [visibility])
  * .npz  with key "mp"   (and optionally "image_wh")

Output (--out prefix):
  <out>.json              selection stats (+ simple / complex actions if models given)
  <out>_openpose.npz      mapped BODY_25 skeletons in pixels + both candidates
  <out>_openpose_json/    (with --openpose-json) one OpenPose-format JSON per frame,
                          drop-in compatible with tools that read OpenPose output

    python run_pipeline.py --input "A023_mediapipe_keypoints.json" --image-wh 1920 1080 \
        --run runs/ntu_mapping --out results/A023 --openpose-json
    # once recognisers are trained, add:
    #   --simple runs/simple/stgcn_simple.pt --complex runs/complex/complex.pt
"""
import argparse
import json
import os

import numpy as np
import torch

from skelmap.keypoints import normalize_sequence
from skelmap.mapping import DiffusionMapper
from skelmap.recognition import load_complex, load_simple
from skelmap.representation import build_streams, resample_time
from skelmap.utils import get_device


def load_input(path, image_wh):
    """Returns mp [T,33,4], detected [T] bool, image_wh tensor or None."""
    if path.endswith(".json"):
        d = json.load(open(path))
        T = len(d["frames"])
        mp = np.zeros((T, 33, 4), np.float32)
        det = np.zeros(T, bool)
        for f in d["frames"]:
            if f.get("detected") and f.get("keypoints") and f["frame"] < T:
                kp = np.asarray(f["keypoints"], np.float32)
                mp[f["frame"], :, :3] = kp[:, :3]
                mp[f["frame"], :, 3] = kp[:, 3] if kp.shape[1] > 3 else 1.0
                det[f["frame"]] = True
    else:
        if path.endswith(".npz"):
            d = np.load(path, allow_pickle=True)
            mp = d["mp"]
            if image_wh is None and "image_wh" in d:
                image_wh = d["image_wh"].reshape(-1)[:2].tolist()
        else:
            mp = np.load(path, allow_pickle=True)
        if mp.dtype == object or mp.ndim == 4:      # a dataset file: take the first clip
            mp = mp[0]
        mp = np.asarray(mp, np.float32)
        if mp.shape[-1] == 3:
            mp = np.concatenate([mp, np.ones(mp.shape[:-1] + (1,), np.float32)], -1)
        det = np.abs(mp[..., :2]).sum((-1, -2)) > 0
    wh = None if image_wh is None else torch.tensor(image_wh, dtype=torch.float32)
    return torch.as_tensor(mp), torch.as_tensor(det), wh


def fill_missing(x: torch.Tensor, det: torch.Tensor) -> torch.Tensor:
    """Copy the nearest detected frame into undetected frames."""
    idx = torch.nonzero(det).squeeze(1)
    if len(idx) == len(det):
        return x
    nearest = idx[(torch.arange(len(det))[:, None] - idx[None]).abs().argmin(1)]
    return x[nearest]


def write_openpose_json(op_px, conf, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for t, (pose, c) in enumerate(zip(op_px.tolist(), conf.tolist())):
        flat = [v for (x, y), cc in zip(pose, c) for v in (round(x, 3), round(y, 3), cc)]
        doc = {"version": 1.3, "people": [{"person_id": [-1], "pose_keypoints_2d": flat,
               "face_keypoints_2d": [], "hand_left_keypoints_2d": [],
               "hand_right_keypoints_2d": [], "pose_keypoints_3d": [], "face_keypoints_3d": [],
               "hand_left_keypoints_3d": [], "hand_right_keypoints_3d": []}]}
        json.dump(doc, open(os.path.join(folder, f"{stem}_{t:012d}_keypoints.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--image-wh", type=float, nargs=2, default=None,
                    help="video width height in pixels (NTU RGB: 1920 1080)")
    ap.add_argument("--run", default="runs/ntu_mapping")
    ap.add_argument("--simple", default=None)
    ap.add_argument("--complex", default=None)
    ap.add_argument("--ddpm-samples", type=int, default=None)
    ap.add_argument("--openpose-json", action="store_true")
    ap.add_argument("--out", default="results/clip")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = get_device(a.device)

    mp, det, wh = load_input(a.input, a.image_wh)
    T = mp.shape[0]
    if det.sum() == 0:
        raise SystemExit("MediaPipe detected no person in any frame")

    # 1) Diffusion mapping (DDPM + DDIM)  2) Loss/Selection  — detected frames only
    mapper = DiffusionMapper.load(a.run, device)
    res = mapper.map_sequence(mp[det], wh, temporal=True, ddpm_samples=a.ddpm_samples)
    op_full = torch.zeros(T, 25, 2)
    op_full[det] = res["openpose_px"]
    op_px = fill_missing(op_full, det)
    conf = det.float()[:, None].expand(T, 25)          # 1 = mapped, 0 = filled-in frame

    out = {"frames": T, "mapped_frames": int(det.sum()),
           "ddim_chosen_rate": round(res["choice"].float().mean().item(), 4),
           "ddpm_uncertainty_mean": round(res["ddpm_uncertainty"].mean().item(), 5)}

    # 3) OpenPose-aligned representation
    seq = normalize_sequence(op_px)

    # 4) Simple actions on sliding windows
    if a.simple:
        simple, sck = load_simple(a.simple, device)
        win = sck["config"]["seq_len"]
        starts = list(range(0, max(T - win, 0) + 1, max(win // 2, 1))) or [0]
        out["simple_actions"] = []
        for s in starts:
            with torch.no_grad():
                p = simple(build_streams(resample_time(seq[s:s + win], win))[None]
                           .to(device)).softmax(-1)[0].cpu()
            k = int(p.argmax())
            out["simple_actions"].append({"start": s, "end": min(s + win, T),
                                          "action": sck["class_names"][k],
                                          "confidence": round(float(p[k]), 4)})

    # 5) Complex action over the whole clip
    if a.complex:
        cmodel, cck = load_complex(a.complex, device)
        with torch.no_grad():
            logits, wl = cmodel(build_streams(resample_time(seq, cck["config"]["seq_len"]))[None]
                                .to(device), return_windows=True)
        p = logits.softmax(-1)[0].cpu()
        k = int(p.argmax())
        out["complex_action"] = {"action": cck["class_names"][k], "confidence": round(float(p[k]), 4)}
        out["complex_window_tokens"] = [cck["simple_class_names"][i] for i in wl[0].argmax(-1).tolist()]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out + "_openpose.npz", op=op_px.numpy(), detected=det.numpy(),
                        ddpm=res["ddpm"].numpy(), ddim=res["ddim"].numpy(),
                        choice=res["choice"].numpy())
    if a.openpose_json:
        write_openpose_json(op_px, conf, a.out + "_openpose_json", os.path.basename(a.out))
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
