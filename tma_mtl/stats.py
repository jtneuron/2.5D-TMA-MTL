from typing import Dict, List

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from .metrics import LAUREN_COMPONENTS, c_index, safe_auc


def pooled_metrics(tasks: List[dict], pred: Dict[str, np.ndarray], idx=None) -> Dict[str, float]:
    sel = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    m = {}
    for spec in tasks:
        n, kind = spec["name"], spec["kind"]
        if kind == "survival":
            m[n + "/c_index"] = c_index(sel(pred[n + "/risk"]), sel(pred[n + "/time"]), sel(pred[n + "/event"]))
            continue
        y, p = sel(pred[n + "/y"]).astype(int), sel(pred[n + "/p"])
        keep = y >= 0
        y, p, cls = y[keep], p[keep], sel(pred[n + "/pred"])[keep]
        if kind == "lauren":
            Y = LAUREN_COMPONENTS[y]
            m[n + "/auc"] = float(np.nanmean([safe_auc(Y[:, k], p[:, k]) for k in range(2)]))
            labels = [0, 1, 2]
        else:
            m[n + "/auc"] = safe_auc(y, p)
            labels = [0, 1]
        ok = len(np.unique(y)) > 1
        m[n + "/bacc"] = float(balanced_accuracy_score(y, cls)) if ok else float("nan")
        m[n + "/macro_f1"] = float(f1_score(y, cls, labels=labels, average="macro", zero_division=0))
    return m


def bootstrap_ci(tasks, pred, n_boot: int = 1000, seed: int = 0) -> Dict[str, Dict[str, float]]:
    point = pooled_metrics(tasks, pred)
    rng = np.random.RandomState(seed)
    n = len(pred["ids"])
    boots = [pooled_metrics(tasks, pred, rng.randint(0, n, n)) for _ in range(n_boot)]
    out = {}
    for k, v in point.items():
        vals = np.array([b[k] for b in boots], dtype=float)
        vals = vals[np.isfinite(vals)]
        lo, hi = (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) >= 10 else (np.nan, np.nan)
        out[k] = {"estimate": v, "ci_lo": float(lo), "ci_hi": float(hi)}
    return out


def paired_bootstrap_test(tasks, pred_a, pred_b, n_boot: int = 10000, seed: int = 1546) -> Dict[str, Dict[str, float]]:
    ids_b = {pid: i for i, pid in enumerate(pred_b["ids"])}
    order = np.array([ids_b[pid] for pid in pred_a["ids"]])
    pred_b = {k: (v[order] if len(v) == len(order) else v) for k, v in pred_b.items()}
    rng = np.random.RandomState(seed)
    n = len(pred_a["ids"])
    ma, mb = pooled_metrics(tasks, pred_a), pooled_metrics(tasks, pred_b)
    deltas = {k: [] for k in ma}
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        a, b = pooled_metrics(tasks, pred_a, idx), pooled_metrics(tasks, pred_b, idx)
        for k in ma:
            deltas[k].append(b[k] - a[k])
    out = {}
    for k, d in deltas.items():
        d = np.asarray(d, dtype=float)
        d = d[np.isfinite(d)]
        B = len(d)
        if B < 10:
            out[k] = {"diff": ma[k] - mb[k], "p": float("nan"), "B": B}
            continue
        r = min(int(np.sum(d <= 0)), int(np.sum(d >= 0)))
        out[k] = {"diff": ma[k] - mb[k], "p": float(min(1.0, 2.0 * (r + 1) / (B + 1))), "B": B}
    return out


def risk_groups(test_risk, train_risk) -> np.ndarray:
    return np.asarray(test_risk) > np.median(np.asarray(train_risk))


def km_statistics(time, event, high) -> Dict[str, float]:
    import pandas as pd
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test

    time, event, high = np.asarray(time, float), np.asarray(event, int), np.asarray(high, bool)
    cph = CoxPHFitter().fit(pd.DataFrame({"time": time, "event": event, "high": high.astype(int)}), "time", "event")
    lo, hi = np.exp(cph.confidence_intervals_.loc["high"].values)
    p = logrank_test(time[high], time[~high], event[high], event[~high]).p_value
    return {"hr": float(np.exp(cph.params_["high"])), "hr_lo": float(lo), "hr_hi": float(hi), "logrank_p": float(p)}
