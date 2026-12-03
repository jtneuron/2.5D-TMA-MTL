import argparse
import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

from tma_mtl.augment import augment_layers
from tma_mtl.data import PatientDataset, collate_one, load_patients, to_device
from tma_mtl.losses import survival_bin_edges, survival_risk, total_loss
from tma_mtl.metrics import fit_thresholds, lauren_decode, selection_score, task_metrics
from tma_mtl.models import TMAMultiTaskNet
from tma_mtl.stats import bootstrap_ci


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg, feature_dim):
    m = cfg["model"]
    return TMAMultiTaskNet(feature_dim=feature_dim, task_out_dims=[t["out"] for t in cfg["tasks"]], mil=m["mil"],
                           num_layers_v=cfg["num_layers_v"], slide_dim=m["slide_dim"], dke_dim=m["dke_dim"],
                           n_stages=m["n_stages"], num_experts=m["num_experts"], top_k=m["top_k"],
                           task_embed_dim=m["task_embed_dim"], tau=m["tau"], ssp_heads=m["ssp_heads"],
                           gumbel_tau=m["gumbel_tau"], eval_routing=m["eval_routing"])


@torch.no_grad()
def predict(model, patients, cfg, device):
    model.eval()
    loader = DataLoader(PatientDataset(patients, cfg["num_layers_v"]), batch_size=1, shuffle=False,
                        collate_fn=collate_one)
    out = {"ids": []}
    for pid, layers, labels in loader:
        res = model([x.to(device) for x in layers])
        out["ids"].append(pid)
        for t, spec in enumerate(cfg["tasks"]):
            name, lg = spec["name"], res["logits"][t]
            if spec["kind"] == "survival":
                out.setdefault(name + "/risk", []).append(float(survival_risk(lg).item()))
                out.setdefault(name + "/time", []).append(float(labels[spec["time"]].item()))
                out.setdefault(name + "/event", []).append(int(labels[spec["event"]].item()))
                continue
            if spec["kind"] == "lauren":
                p = torch.sigmoid(lg)[0].cpu().numpy()
            else:
                p = float(F.softmax(lg, dim=1)[0, 1].item())
            out.setdefault(name + "/p", []).append(p)
            out.setdefault(name + "/y", []).append(int(labels[spec["label"]].item()))
    return {k: np.asarray(v) for k, v in out.items()}


def evaluate(cfg, pred, thr):
    return {spec["name"]: task_metrics(spec, pred, thr.get(spec["name"])) for spec in cfg["tasks"]}


def hard_predictions(cfg, pred, thr):
    for spec in cfg["tasks"]:
        name = spec["name"]
        if spec["kind"] == "binary":
            pred[name + "/pred"] = (pred[name + "/p"] >= thr[name]).astype(int)
        elif spec["kind"] == "lauren":
            pred[name + "/pred"] = lauren_decode(pred[name + "/p"], thr[name])
    return pred


def run_fold(cfg, fold, train_p, val_p, test_p, feature_dim, device, out_dir):
    tr = cfg["train"]
    surv = [s for s in cfg["tasks"] if s["kind"] == "survival"]
    times = [p["labels"][surv[0]["time"]] for p in train_p] if surv else [1.0]
    edges = survival_bin_edges(np.asarray(times), cfg["loss"]["survival_bins"])

    model = build_model(cfg, feature_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"], eta_min=tr["cosine_eta_min"])
    loader = DataLoader(PatientDataset(train_p, cfg["num_layers_v"]), batch_size=1, shuffle=True,
                        collate_fn=collate_one)
    aug = tr.get("augment") or {}
    best, best_state, log = float("-inf"), None, []
    for epoch in range(tr["epochs"]):
        model.train()
        run = 0.0
        for _, layers, labels in loader:
            layers = [x.to(device) for x in layers]
            if aug:
                layers = augment_layers(layers, aug.get("noise", 0), tuple(aug["scale"]) if aug.get("scale") else None,
                                        aug.get("drop", 0), aug.get("shuffle", False), aug.get("mixup_alpha", 0))
            out = model(layers)
            terms = total_loss(out, to_device(labels, device), cfg["tasks"], edges,
                               cfg["loss"]["lambda_aux"], cfg["loss"]["lambda_div"])
            opt.zero_grad()
            terms["total"].backward()
            opt.step()
            run += float(terms["total"].item())
        sched.step()
        val_metrics = evaluate(cfg, predict(model, val_p, cfg, device), {})
        score = selection_score(cfg["tasks"], val_metrics)
        log.append({"epoch": epoch, "train_loss": run / max(len(loader), 1), "val_selection_score": score})
        print("fold %d epoch %2d  loss %.4f  val score %.4f" % (fold, epoch, log[-1]["train_loss"], score), flush=True)
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    preds = {k: predict(model, p, cfg, device) for k, p in (("train", train_p), ("val", val_p), ("test", test_p))}
    thr = fit_thresholds(cfg["tasks"], preds["train"])
    preds["test"] = hard_predictions(cfg, preds["test"], thr)
    result = {"fold": fold, "best_val_selection_score": best, "thresholds": thr, "epochs": log,
              "test": evaluate(cfg, preds["test"], thr)}
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"model": best_state, "edges": edges, "thresholds": thr, "config": cfg}, os.path.join(out_dir, "best.pt"))
    for k, v in preds.items():
        np.savez(os.path.join(out_dir, "predictions_%s.npz" % k), **{kk.replace("/", "__"): vv for kk, vv in v.items()})
    json.dump(result, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1, default=float)
    return result, preds["test"]


def summarize(cfg, results, pooled_pred, out):
    summ = {"per_fold": {}, "pooled": {}}
    for spec in cfg["tasks"]:
        name = spec["name"]
        for key in results[0]["test"][name]:
            vals = np.array([r["test"][name][key] for r in results], dtype=float)
            summ["per_fold"]["%s/%s" % (name, key)] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1))
                                                       if len(vals) > 1 else 0.0}
    if pooled_pred is not None:
        summ["pooled"] = bootstrap_ci(cfg["tasks"], pooled_pred, n_boot=cfg["report"]["bootstrap"], seed=cfg["train"]["seed"])
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data")
    ap.add_argument("--mil")
    ap.add_argument("--fold", type=int, help="run only this fold (1-5)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.data:
        cfg["data"] = args.data
    if args.mil:
        cfg["model"]["mil"] = args.mil
    tr = cfg["train"]
    set_seed(tr["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    patients = [p for p in load_patients(cfg["data"]) if len(p["layers"]) == cfg["num_layers_v"]]
    if not patients:
        raise SystemExit("no patient in %s has num_layers_v = %d layers; check the data file or the configuration"
                         % (cfg["data"], cfg["num_layers_v"]))
    feature_dim = cfg.get("feature_dim") or int(patients[0]["layers"][0].shape[-1])
    print("patients: %d | feature dim %d | MIL %s" % (len(patients), feature_dim, cfg["model"]["mil"]))
    a, b, c = tr["split"]
    val_frac = b / float(a + b)

    results, pooled = [], []
    kf = KFold(n_splits=tr["folds"], shuffle=True, random_state=tr["seed"])
    for k, (dev_idx, test_idx) in enumerate(kf.split(patients), start=1):
        if args.fold and k != args.fold:
            continue
        rng = np.random.RandomState(tr["seed"] + k)
        dev_idx = rng.permutation(dev_idx)
        n_val = int(round(val_frac * len(dev_idx)))
        val_p = [patients[i] for i in dev_idx[:n_val]]
        train_p = [patients[i] for i in dev_idx[n_val:]]
        test_p = [patients[i] for i in test_idx]
        print("fold %d: train %d | val %d | test %d" % (k, len(train_p), len(val_p), len(test_p)))
        set_seed(tr["seed"] + k)
        res, test_pred = run_fold(cfg, k, train_p, val_p, test_p, feature_dim, device,
                                  os.path.join(args.out, "fold_%d" % k))
        results.append(res)
        pooled.append(test_pred)
    if not results:
        return
    pooled_pred = None
    if len(pooled) == tr["folds"]:
        pooled_pred = {key: np.concatenate([p[key] for p in pooled]) for key in pooled[0]}
        np.savez(os.path.join(args.out, "pooled_test_predictions.npz"),
                 **{k.replace("/", "__"): v for k, v in pooled_pred.items()})
    summ = summarize(cfg, results, pooled_pred if cfg["report"]["pooled"] else None, args.out)
    print(json.dumps(summ["pooled"] if cfg["report"]["pooled"] else summ["per_fold"], indent=1))


if __name__ == "__main__":
    main()
