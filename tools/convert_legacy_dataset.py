import argparse
import re

import torch

KEYS = {"CPS_label": "pdl1", "Clauding_label": "claudin", "lauren_label": "lauren", "her2_label": "her2",
        "survival_time": "os_time", "survival_status": "os_event"}


def depth_index(name):
    nums = re.findall(r"\d+", str(name))
    return int(nums[-1]) if nums else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--sort-layers", action="store_true")
    a = ap.parse_args()
    src = torch.load(a.src, map_location="cpu", weights_only=False)
    out = []
    for s in src:
        layers = list(s["tumor_features"])
        if a.sort_layers:
            layers = sorted(layers, key=lambda x: depth_index(x[0]))
        labels = {}
        for k, v in KEYS.items():
            if k not in s:
                continue
            v_ = s[k].item() if torch.is_tensor(s[k]) else s[k]
            if v == "os_time":
                labels[v] = float(v_)
            elif v_ is None or v_ != v_ or int(v_) < 0:
                labels[v] = -1
            else:
                labels[v] = int(v_)
        out.append({"patient_id": str(s["patient_id"]), "layers": [x[1] for x in layers], "labels": labels})
    torch.save(out, a.dst)
    print("wrote %d patients to %s" % (len(out), a.dst))


if __name__ == "__main__":
    main()
