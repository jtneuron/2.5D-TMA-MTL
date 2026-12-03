import argparse
import json
import os

import numpy as np
import yaml

from tma_mtl.stats import paired_bootstrap_test


def load(run):
    z = np.load(os.path.join(run, "pooled_test_predictions.npz"), allow_pickle=True)
    return {k.replace("__", "/"): z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1546)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    res = paired_bootstrap_test(cfg["tasks"], load(a.ours), load(a.baseline), a.B, a.seed)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
