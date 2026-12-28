"""Generate synthetic data in the exact .npz formats the real pipeline expects.

    python make_synthetic_data.py --out data/synthetic
"""
import argparse
import os

import numpy as np

from skelmap.synthetic import make_complex, make_pairs, make_simple


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--pairs", type=int, default=30000)
    ap.add_argument("--simple", type=int, default=1200)
    ap.add_argument("--complex", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    def save(name, d):
        np.savez_compressed(os.path.join(a.out, name), **d)
        print(f"wrote {name:24s}", {k: v.shape for k, v in d.items() if k != "class_names"})

    for split, frac in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        save(f"pairs_{split}.npz", make_pairs(int(a.pairs * frac), rng))
        s = make_simple(int(a.simple * frac), rng)
        c = make_complex(int(a.complex * frac), rng)
        # OpenPose-domain files (recognisers are trained on these)
        save(f"actions_{split}.npz", {k: s[k] for k in ("X", "conf", "y", "class_names")})
        save(f"complex_{split}.npz", {k: c[k] for k in ("X", "conf", "y", "class_names")})
        # MediaPipe-domain files (with OpenPose GT kept for comparison)
        save(f"mp_actions_{split}.npz", s)
        save(f"mp_complex_{split}.npz", c)


if __name__ == "__main__":
    main()
