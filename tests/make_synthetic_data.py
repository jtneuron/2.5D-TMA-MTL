import argparse

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", type=int, default=40)
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--her2-missing", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.RandomState(0)
    pats = []
    for i in range(a.patients):
        pats.append({
            "patient_id": "P%03d" % i,
            "layers": [torch.randn(int(rng.randint(16, 48)), a.dim) for _ in range(a.layers)],
            "labels": {"pdl1": int(rng.rand() < 0.3), "claudin": int(rng.rand() < 0.2), "lauren": int(rng.randint(3)),
                       "her2": -1 if i < a.her2_missing else int(rng.rand() < 0.5),
                       "os_time": float(rng.uniform(1, 100)), "os_event": int(rng.rand() < 0.3)}})
    torch.save(pats, a.out)
    print("wrote", len(pats), "patients to", a.out)


if __name__ == "__main__":
    main()
