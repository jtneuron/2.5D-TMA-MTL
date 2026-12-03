from typing import Dict, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve


def safe_auc(y, p) -> float:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    keep = y >= 0
    y, p = y[keep], p[keep]
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def youden_threshold(y_train, p_train) -> float:
    y, p = np.asarray(y_train).astype(int), np.asarray(p_train, dtype=float)
    keep = y >= 0
    y, p = y[keep], p[keep]
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    t = float(thr[int(np.argmax(tpr - fpr))])
    if not np.isfinite(t):
        t = float(p.max())
    return float(np.clip(t, 1e-6, 1 - 1e-6))


def binary_metrics(y, p, thr: float) -> Dict[str, float]:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    keep = y >= 0
    y, p = y[keep], p[keep]
    if thr is None:
        return {"auc": safe_auc(y, p), "n": float(len(y))}
    pred = (p >= thr).astype(int)
    return {"auc": safe_auc(y, p),
            "bacc": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else float("nan"),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "n": float(len(y))}


LAUREN_COMPONENTS = np.array([[1, 0], [0, 1], [1, 1]])


def lauren_decode(P, thr) -> np.ndarray:
    P, thr = np.asarray(P, dtype=float).reshape(-1, 2), np.asarray(thr, dtype=float).reshape(2)
    b = (P >= thr[None]).astype(int)
    cls = np.full(len(P), -1)
    cls[(b[:, 0] == 1) & (b[:, 1] == 0)] = 0
    cls[(b[:, 0] == 0) & (b[:, 1] == 1)] = 1
    cls[(b[:, 0] == 1) & (b[:, 1] == 1)] = 2
    bad = cls < 0
    if bad.any():
        cls[bad] = np.argmax(P[bad] / np.maximum(thr[None], 1e-6), axis=1)
    return cls


def lauren_metrics(y3, P, thr) -> Dict[str, float]:
    y3 = np.asarray(y3).astype(int)
    Y = LAUREN_COMPONENTS[y3]
    P = np.asarray(P, dtype=float).reshape(-1, 2)
    auc = float(np.nanmean([safe_auc(Y[:, k], P[:, k]) for k in range(2)]))
    if thr is None:
        return {"auc": auc, "n": float(len(y3))}
    cls = lauren_decode(P, thr)
    return {"auc": auc,
            "bacc": float(balanced_accuracy_score(y3, cls)),
            "macro_f1": float(f1_score(y3, cls, labels=[0, 1, 2], average="macro", zero_division=0)),
            "n": float(len(y3))}


def lauren_thresholds(y3_train, P_train):
    Y = LAUREN_COMPONENTS[np.asarray(y3_train).astype(int)]
    P = np.asarray(P_train, dtype=float).reshape(-1, 2)
    return [youden_threshold(Y[:, k], P[:, k]) for k in range(2)]


def c_index(risk, time, event) -> float:
    risk, time, event = np.asarray(risk, float), np.asarray(time, float), np.asarray(event).astype(bool)
    num = den = 0.0
    for i in np.where(event)[0]:
        later = time > time[i]
        den += later.sum()
        diff = risk[i] - risk[later]
        num += (diff > 1e-8).sum() + 0.5 * (np.abs(diff) <= 1e-8).sum()
    return float(num / den) if den > 0 else float("nan")


def task_metrics(spec: dict, pred: Dict[str, np.ndarray], thr: Optional[object]) -> Dict[str, float]:
    name, kind = spec["name"], spec["kind"]
    if kind == "binary":
        return binary_metrics(pred[name + "/y"], pred[name + "/p"], thr)
    if kind == "lauren":
        return lauren_metrics(pred[name + "/y"], pred[name + "/p"], thr)
    if kind == "survival":
        return {"c_index": c_index(pred[name + "/risk"], pred[name + "/time"], pred[name + "/event"]),
                "n": float(len(pred[name + "/risk"]))}
    raise ValueError(kind)


def fit_thresholds(tasks, train_pred) -> Dict[str, object]:
    thr = {}
    for spec in tasks:
        if spec["kind"] == "binary":
            thr[spec["name"]] = youden_threshold(train_pred[spec["name"] + "/y"], train_pred[spec["name"] + "/p"])
        elif spec["kind"] == "lauren":
            thr[spec["name"]] = lauren_thresholds(train_pred[spec["name"] + "/y"], train_pred[spec["name"] + "/p"])
    return thr


def selection_score(tasks, metrics: Dict[str, Dict[str, float]]) -> float:
    vals = []
    for spec in tasks:
        m = metrics[spec["name"]]
        vals.append(m["c_index"] if spec["kind"] == "survival" else m["auc"])
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("-inf")
